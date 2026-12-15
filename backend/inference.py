from __future__ import annotations

import ast
import logging
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from .config import MODELS_DIR, settings

logger = logging.getLogger("robotracki.inference")

try:
	import onnxruntime as ort
except Exception:
	ort = None

try:
	import torch
	from ultralytics import YOLO
except Exception:
	torch = None
	YOLO = None


_AUTO_CLASSES = object()
DetectionBox = Tuple[float, float, float, float, float]  # x1, y1, x2, y2, conf


def resolve_target_class_ids(names) -> tuple[int, ...]:
	"""
	Resolve target robot class IDs from model `names` metadata (dict, list, or string).
	Single-class models (e.g. {0: 'item'}) always resolve to their single class ID;
	multi-class models match names containing 'robot' (falling back to (0,)).
	"""
	if isinstance(names, str):
		try:
			names = ast.literal_eval(names)
		except Exception:
			names = None

	entries: list[tuple[int, str]] = []
	if isinstance(names, dict):
		for k, v in names.items():
			try:
				entries.append((int(k), str(v)))
			except Exception:
				continue
	elif isinstance(names, (list, tuple)):
		entries = [(idx, str(v)) for idx, v in enumerate(names)]

	if not entries:
		return (0,)
	if len(entries) == 1:
		return (entries[0][0],)

	robot_ids = tuple(sorted(idx for idx, label in entries if "robot" in label.lower()))
	return robot_ids if robot_ids else (0,)


def list_available_models(models_dir: Path | None = None) -> List[dict]:
	"""List deployable model files (.engine, .pt, .onnx) in `models/`."""
	target_dir = models_dir or MODELS_DIR
	if not target_dir.is_dir():
		return []

	rank = {".engine": 0, ".pt": 1, ".onnx": 2}
	items: List[dict] = []
	for p in sorted(target_dir.iterdir(), key=lambda x: (rank.get(x.suffix.lower(), 9), x.name.lower())):
		if not p.is_file() or p.suffix.lower() not in rank:
			continue
		try:
			size_mb = round(p.stat().st_size / (1024 * 1024), 1)
		except OSError:
			size_mb = 0.0
		items.append(
			{
				"name": p.name,
				"format": p.suffix.lower().lstrip("."),
				"sizeMb": size_mb,
			}
		)
	return items


class OnnxRunner:
	"""
	ONNX YOLO runner supporting `onnxruntime` (CUDA/DirectML/CoreML/CPU) and OpenCV `cv2.dnn`
	fallback (Python 3.15+ zero-PyTorch runtime). Handles both YOLOv8/v11 [1, 4+nc, N] and
	end-to-end [1, N, 6] output layouts, as well as static batch=1 or dynamic batch shapes.
	"""

	def __init__(self, model_path: str, target_class_ids: Optional[Sequence[int]] = _AUTO_CLASSES):
		self.model_path = model_path
		self.backend = "opencv_dnn"
		self.device = "cpu"
		self.session = None
		self.net = None
		self.input_name = "images"
		self.imgsz_h = settings.yolo_imgsz
		self.imgsz_w = settings.yolo_imgsz
		self.input_dtype = np.float32
		self.dynamic_batch = False
		self.target_class_ids: Optional[tuple[int, ...]] = (
			(0,)
			if target_class_ids is _AUTO_CLASSES
			else (tuple(int(c) for c in target_class_ids) if target_class_ids is not None else None)
		)

		if ort is not None:
			available = ort.get_available_providers()
			preferred = [
				p
				for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
				if p in available
			] or ["CPUExecutionProvider"]
			opts = ort.SessionOptions()
			opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
			self.session = ort.InferenceSession(model_path, sess_options=opts, providers=preferred)
			active_providers = self.session.get_providers()
			primary_prov = active_providers[0] if active_providers else "CPUExecutionProvider"
			self.backend = "onnxruntime"
			if "CUDA" in primary_prov:
				self.device = "cuda"
			elif "Dml" in primary_prov:
				self.device = "directml"
			elif "CoreML" in primary_prov:
				self.device = "coreml"
			else:
				self.device = "cpu"

			inp = self.session.get_inputs()[0]
			self.input_name = inp.name
			shape = inp.shape
			if len(shape) >= 1 and not isinstance(shape[0], int):
				self.dynamic_batch = True
			elif len(shape) >= 1 and isinstance(shape[0], int) and shape[0] != 1:
				self.dynamic_batch = True
			self.imgsz_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else settings.yolo_imgsz
			self.imgsz_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else settings.yolo_imgsz
			self.input_dtype = np.float16 if "float16" in str(inp.type).lower() else np.float32
			if target_class_ids is _AUTO_CLASSES:
				try:
					meta = self.session.get_modelmeta().custom_metadata_map or {}
					self.target_class_ids = resolve_target_class_ids(meta.get("names"))
				except Exception as exc:
					logger.warning("Could not parse ONNX class metadata: %s", exc)
					self.target_class_ids = (0,)
		else:
			self.net = cv2.dnn.readNetFromONNX(model_path)
			try:
				major = int(cv2.__version__.split(".", 1)[0])
			except Exception:
				major = 4
			if major < 5:
				try:
					self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
					self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
				except Exception as exc:
					logger.debug("cv2.dnn backend hint skipped: %s", exc)

	def _letterbox(self, image: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
		ih, iw = image.shape[:2]
		scale = min(self.imgsz_w / float(max(1, iw)), self.imgsz_h / float(max(1, ih)))
		nw = max(1, int(round(iw * scale)))
		nh = max(1, int(round(ih * scale)))
		resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw != iw or nh != ih) else image
		dw = (self.imgsz_w - nw) * 0.5
		dh = (self.imgsz_h - nh) * 0.5
		top = max(0, int(round(dh - 0.1)))
		bottom = max(0, int(round(dh + 0.1)))
		left = max(0, int(round(dw - 0.1)))
		right = max(0, int(round(dw + 0.1)))
		padded = cv2.copyMakeBorder(
			resized,
			top,
			bottom,
			left,
			right,
			cv2.BORDER_CONSTANT,
			value=(114, 114, 114),
		)
		if padded.shape[0] != self.imgsz_h or padded.shape[1] != self.imgsz_w:
			padded = cv2.resize(padded, (self.imgsz_w, self.imgsz_h), interpolation=cv2.INTER_LINEAR)
		rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
		tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=self.input_dtype) / 255.0
		return tensor[np.newaxis, ...], scale, float(left), float(top)

	def parse_raw_output(
		self,
		raw: np.ndarray,
		iw: int,
		ih: int,
		scale: float,
		pad_x: float,
		pad_y: float,
		conf_thresh: float,
	) -> List[DetectionBox]:
		"""Parse raw YOLO output tensors for both [1, N, 6] (end2end) and [1, 4+nc, N]."""
		if raw is None:
			return []
		raw = np.asarray(raw)
		if raw.ndim == 3:
			raw = raw[0]
		if raw.ndim != 2 or raw.shape[0] == 0:
			return []

		# End-to-end NMS-free format: [N, 6] or [N, 7] -> (x1, y1, x2, y2, conf, cls)
		if raw.shape[1] in (6, 7) and raw.shape[0] <= 1000:
			results: List[DetectionBox] = []
			for row in raw:
				conf = float(row[4])
				if conf < conf_thresh or float(row[2]) <= float(row[0]) or float(row[3]) <= float(row[1]):
					continue
				cls_id = int(round(float(row[5])))
				if self.target_class_ids is not None and cls_id not in self.target_class_ids:
					continue
				x1 = max(0.0, min(float(iw), (float(row[0]) - pad_x) / scale))
				y1 = max(0.0, min(float(ih), (float(row[1]) - pad_y) / scale))
				x2 = max(x1 + 1.0, min(float(iw), (float(row[2]) - pad_x) / scale))
				y2 = max(y1 + 1.0, min(float(ih), (float(row[3]) - pad_y) / scale))
				results.append((x1, y1, x2, y2, conf))
			results.sort(key=lambda b: b[4], reverse=True)
			return results

		# Standard YOLOv8/v11/v26 [4+nc, N] -> [N, 4+nc]
		preds = raw.T if (raw.shape[0] < raw.shape[1] and raw.shape[0] <= 128) else raw
		if preds.ndim != 2 or preds.shape[1] < 5:
			return []

		cls_scores = preds[:, 4:]
		if cls_scores.shape[1] == 1:
			confs = cls_scores[:, 0]
			cls_ids = np.zeros(len(preds), dtype=np.int64)
		else:
			cls_ids = np.argmax(cls_scores, axis=1)
			confs = cls_scores[np.arange(len(preds)), cls_ids]

		keep_mask = confs >= conf_thresh
		if self.target_class_ids is not None:
			keep_mask = keep_mask & np.isin(cls_ids, self.target_class_ids)
		if not np.any(keep_mask):
			return []

		filtered = preds[keep_mask]
		f_confs = confs[keep_mask]
		cx = (filtered[:, 0] - pad_x) / scale
		cy = (filtered[:, 1] - pad_y) / scale
		bw = filtered[:, 2] / scale
		bh = filtered[:, 3] / scale

		nms_boxes = []
		nms_scores = []
		xyxy_list: List[DetectionBox] = []
		for i in range(len(filtered)):
			x1 = max(0.0, min(float(iw), float(cx[i] - bw[i] * 0.5)))
			y1 = max(0.0, min(float(ih), float(cy[i] - bh[i] * 0.5)))
			x2 = max(x1 + 1.0, min(float(iw), float(cx[i] + bw[i] * 0.5)))
			y2 = max(y1 + 1.0, min(float(ih), float(cy[i] + bh[i] * 0.5)))
			nms_boxes.append([int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))])
			nms_scores.append(float(f_confs[i]))
			xyxy_list.append((x1, y1, x2, y2, float(f_confs[i])))

		idxs = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, float(conf_thresh), 0.45)
		if idxs is None or len(idxs) == 0:
			return []
		flat_idxs = np.asarray(idxs).reshape(-1).tolist()
		results = [xyxy_list[int(i)] for i in flat_idxs]
		results.sort(key=lambda b: b[4], reverse=True)
		return results

	def predict(self, image: np.ndarray, conf_thresh: float) -> List[DetectionBox]:
		if image is None or image.size == 0:
			return []
		ih, iw = image.shape[:2]
		blob, scale, pad_x, pad_y = self._letterbox(image)
		if self.session is not None:
			outputs = self.session.run(None, {self.input_name: blob})
			if not outputs:
				return []
			raw = np.asarray(outputs[0])
		elif self.net is not None:
			self.net.setInput(blob)
			raw = np.asarray(self.net.forward())
		else:
			return []
		return self.parse_raw_output(raw, iw, ih, scale, pad_x, pad_y, conf_thresh=conf_thresh)


class InferenceEngine:
	"""
	Single shared thread-safe ML inference engine for both tables.
	Priority cascade for `model_name="auto"`:
	  1. TensorRT FP16 (.engine)
	  2. PyTorch CUDA FP16 (.pt)
	  3. ONNX Runtime (CUDA / DirectML / CoreML / CPU)
	  4. OpenCV DNN ONNX (zero-PyTorch Python 3.15+ fallback)
	  5. PyTorch CPU (.pt) if no ONNX weights exist
	"""

	def __init__(self, models_dir: Path | None = None, initial_model: str = "auto"):
		self._models_dir = models_dir or MODELS_DIR
		self._lock = threading.RLock()

		self._yolo_model = None
		self._yolo_device = "cpu"
		self._yolo_half = False
		self._onnx_runner: Optional[OnnxRunner] = None

		self.backend = "motion-only"
		self.device = "cpu"
		self.model_name = "none"
		self.batch_mode = "sequential"
		self.last_inference_ms = 0.0
		self.last_error: Optional[str] = None

		self.load_model(initial_model)

	@property
	def has_ml_model(self) -> bool:
		return self._yolo_model is not None or self._onnx_runner is not None

	def _find_by_ext(self, ext: str) -> List[Path]:
		if not self._models_dir.is_dir():
			return []
		files = [p for p in self._models_dir.iterdir() if p.is_file() and p.suffix.lower() == ext]
		# Prefer best.* first
		files.sort(key=lambda p: (0 if p.stem == "best" else 1, p.name.lower()))
		return files

	def _try_load_ultralytics(self, path: Path, use_cuda: bool, backend_label: str) -> bool:
		if YOLO is None or torch is None:
			return False
		try:
			model = YOLO(str(path), task="detect")
			self._yolo_model = model
			self._onnx_runner = None
			self._yolo_device = "cuda:0" if use_cuda else "cpu"
			self._yolo_half = bool(use_cuda)
			self.backend = backend_label
			self.device = torch.cuda.get_device_name(0) if use_cuda else "cpu"
			self.model_name = path.name
			self.batch_mode = "batched" if use_cuda else "sequential"
			self.last_error = None
			logger.info("Loaded %s model %s on %s (%s)", backend_label, path.name, self.device, self.batch_mode)
			return True
		except Exception as exc:
			self.last_error = f"Failed loading {path.name}: {exc}"
			logger.warning("Failed loading %s via Ultralytics: %s", path, exc)
			return False

	def _try_load_onnx(self, path: Path) -> bool:
		try:
			runner = OnnxRunner(str(path))
			self._onnx_runner = runner
			self._yolo_model = None
			self.backend = runner.backend
			self.device = runner.device
			self.model_name = path.name
			self.batch_mode = "batched" if runner.dynamic_batch else "static-1"
			self.last_error = None
			logger.info("Loaded ONNX model %s via %s (%s, %s)", path.name, self.backend, self.device, self.batch_mode)
			return True
		except Exception as exc:
			self.last_error = f"Failed loading {path.name}: {exc}"
			logger.warning("Failed loading ONNX %s: %s", path, exc)
			return False

	def load_model(self, model_spec: str = "auto") -> dict:
		"""Load or switch active model cleanly without recreating the pipeline."""
		spec = (model_spec or "auto").strip()
		use_cuda = bool(torch is not None and torch.cuda.is_available())
		ort_has_cuda = bool(ort is not None and "CUDAExecutionProvider" in ort.get_available_providers())

		with self._lock:
			if spec.lower() != "auto":
				cand = Path(spec)
				if not cand.is_absolute():
					cand = (self._models_dir / spec).resolve()
				if not cand.is_file():
					raise FileNotFoundError(f"Model file not found: {spec}")
				ext = cand.suffix.lower()
				if ext == ".engine":
					if not use_cuda or not self._try_load_ultralytics(cand, True, "tensorrt"):
						raise RuntimeError(self.last_error or "TensorRT engine unavailable on this host")
					return self.info()
				if ext == ".pt":
					label = "pytorch-cuda-fp16" if use_cuda else "pytorch-cpu"
					if not self._try_load_ultralytics(cand, use_cuda, label):
						raise RuntimeError(self.last_error or "PyTorch/Ultralytics unavailable on this host")
					return self.info()
				if ext == ".onnx":
					if not self._try_load_onnx(cand):
						raise RuntimeError(self.last_error or "ONNX runtime unavailable")
					return self.info()
				raise ValueError(f"Unsupported model extension: {ext}")

			# Auto priority cascade
			if use_cuda and YOLO is not None:
				for eng in self._find_by_ext(".engine"):
					if self._try_load_ultralytics(eng, True, "tensorrt"):
						return self.info()

			if use_cuda and not ort_has_cuda and YOLO is not None:
				for pt in self._find_by_ext(".pt"):
					if self._try_load_ultralytics(pt, True, "pytorch-cuda-fp16"):
						return self.info()

			for onnx_file in self._find_by_ext(".onnx"):
				if self._try_load_onnx(onnx_file):
					return self.info()

			if YOLO is not None and torch is not None:
				for pt in self._find_by_ext(".pt"):
					label = "pytorch-cuda-fp16" if use_cuda else "pytorch-cpu"
					if self._try_load_ultralytics(pt, use_cuda, label):
						return self.info()

			self._yolo_model = None
			self._onnx_runner = None
			self.backend = "motion-only"
			self.device = "cpu"
			self.model_name = "none"
			self.batch_mode = "sequential"
			logger.warning("No ML model loaded from %s; falling back to polygon-masked motion detection.", self._models_dir)
			return self.info()

	def info(self) -> dict:
		with self._lock:
			return {
				"backend": self.backend,
				"device": self.device,
				"model_name": self.model_name,
				"batch_mode": self.batch_mode,
				"last_inference_ms": round(self.last_inference_ms, 2),
				"error": self.last_error,
			}

	def predict_batch(self, images: Sequence[np.ndarray], conf_thresh: float = 0.55) -> List[List[DetectionBox]]:
		"""
		Run inference over 1 or more images using a single shared model instance.
		Automatically handles both batched PyTorch/TRT and static batch=1 ONNX/DNN.
		"""
		if not images:
			return []
		t0 = time.perf_counter()
		with self._lock:
			yolo_model = self._yolo_model
			onnx_runner = self._onnx_runner
			yolo_device = self._yolo_device
			yolo_half = self._yolo_half

			if yolo_model is None and onnx_runner is None:
				return [[] for _ in images]

			try:
				if onnx_runner is not None:
					results = [onnx_runner.predict(img, conf_thresh=conf_thresh) for img in images]
				else:
					is_end2end = bool(getattr(getattr(yolo_model, "model", None), "end2end", False))
					target_cls_ids = resolve_target_class_ids(getattr(yolo_model, "names", None))
					kwargs: Dict[str, object] = {
						"source": list(images),
						"device": yolo_device,
						"conf": float(conf_thresh),
						"imgsz": settings.yolo_imgsz,
						"half": yolo_half,
						"verbose": False,
					}
					if is_end2end:
						kwargs["nms"] = False

					with torch.inference_mode():
						preds = yolo_model.predict(**kwargs)

					results = []
					for idx in range(len(images)):
						if not preds or idx >= len(preds) or preds[idx].boxes is None or len(preds[idx].boxes) == 0:
							results.append([])
							continue
						boxes = preds[idx].boxes
						xyxy = boxes.xyxy.detach().cpu().numpy()
						confs = boxes.conf.detach().cpu().numpy()
						cls_arr = boxes.cls.detach().cpu().numpy() if boxes.cls is not None else np.zeros(len(confs))
						cands: List[DetectionBox] = [
							(
								float(xyxy[int(i)][0]),
								float(xyxy[int(i)][1]),
								float(xyxy[int(i)][2]),
								float(xyxy[int(i)][3]),
								float(confs[int(i)]),
							)
							for i in np.argsort(-confs)
							if int(round(float(cls_arr[int(i)]))) in target_cls_ids
						]
						results.append(cands)
			except Exception as exc:
				self.last_error = str(exc)
				logger.error("Inference error on %s: %s", self.model_name, exc, exc_info=True)
				return [[] for _ in images]
			finally:
				self.last_inference_ms = (time.perf_counter() - t0) * 1000.0

		return results
