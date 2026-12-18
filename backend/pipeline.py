from __future__ import annotations

import logging
import threading
import time
from typing import Dict, Optional, Tuple, Union
import cv2
import numpy as np

from .config import WORKSPACE_ROOT, settings
from .detector import AutoEnhancer, PolygonHybridDetector
from .geometry import TableMaskCache, compute_bounding_crop
from .inference import InferenceEngine
from .models_schema import (
	Point2D,
	PolygonZone,
	TableControlMode,
	TableZoneConfig,
	TelemetrySnapshot,
	TrackingSettings,
	default_single_cam_zones,
)
from .stream import AsyncFrameBroadcaster
from .tracker import CameraState, MultiCandidateTrackAssociator, PredictiveCameraTracker, TrackResult
from .video_source import VideoSource, describe_source, enable_high_res_timer

logger = logging.getLogger("robotracki.pipeline")


_STANDBY_CACHE: Dict[str, bytes] = {}


def _get_standby_jpeg(subtitle: str = "Select a video or camera in Studio") -> bytes:
	cached = _STANDBY_CACHE.get(subtitle)
	if cached is not None:
		return cached
	canvas = np.full((360, 640, 3), (18, 24, 38), dtype=np.uint8)
	cv2.rectangle(canvas, (16, 16), (624, 344), (51, 65, 85), 2)
	cv2.putText(canvas, "NO VIDEO SOURCE ACTIVE", (155, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 158, 11), 2, cv2.LINE_AA)
	cv2.putText(canvas, subtitle, (145, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (148, 163, 184), 1, cv2.LINE_AA)
	ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
	data = buf.tobytes() if ok else b""
	_STANDBY_CACHE[subtitle] = data
	return data


def encode_raw_frame_jpeg(frame: np.ndarray, max_width: int = 960, quality: int = 82) -> bytes:
	if frame is None or frame.size == 0:
		return b""
	h, w = frame.shape[:2]
	if w > max_width:
		scale = max_width / float(w)
		vis = cv2.resize(frame, (max_width, max(64, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
	else:
		vis = frame
	ok, jpeg = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
	return jpeg.tobytes() if ok else b""


def _get_safe_window(cx: float, cy: float, frame_w: int, frame_h: int, view_w: int, view_h: int) -> Tuple[int, int]:
	left = max(0, int(round(cx - view_w * 0.5)))
	top = max(0, int(round(cy - view_h * 0.5)))
	if left + view_w > frame_w:
		left = max(0, frame_w - view_w)
	if top + view_h > frame_h:
		top = max(0, frame_h - view_h)
	return left, top


def _compute_analysis_size(table_w: int, table_h: int, frame_w: int, frame_h: int) -> Tuple[int, int]:
	max_w = settings.analysis_width
	max_h = settings.analysis_height
	if max_w > 0 and max_h > 0 and frame_w > 0 and frame_h > 0:
		scale = min(1.0, max_w / float(frame_w), max_h / float(frame_h))
	else:
		scale = 1.0
	if scale >= 1.0:
		return table_w, table_h
	return max(32, min(table_w, int(round(table_w * scale)))), max(32, min(table_h, int(round(table_h * scale))))


def _draw_polygon_overlay(
	img: np.ndarray,
	zone: PolygonZone,
	crop_box: Tuple[int, int, int, int],
	frame_w: int,
	frame_h: int,
	out_w: int,
	out_h: int,
	color_bgr: Tuple[int, int, int],
) -> None:
	cx1, cy1, cx2, cy2 = crop_box
	sx = out_w / float(max(1, cx2 - cx1))
	sy = out_h / float(max(1, cy2 - cy1))

	outer = np.array(
		[[int(round((p.x * frame_w - cx1) * sx)), int(round((p.y * frame_h - cy1) * sy))] for p in zone.points],
		dtype=np.int32,
	)
	if len(outer) >= 3:
		cv2.polylines(img, [outer], True, color_bgr, 2, cv2.LINE_AA)

	for excl in zone.exclusions:
		if len(excl.points) < 3:
			continue
		pts = np.array(
			[[int(round((p.x * frame_w - cx1) * sx)), int(round((p.y * frame_h - cy1) * sy))] for p in excl.points],
			dtype=np.int32,
		)
		overlay = img.copy()
		cv2.fillPoly(overlay, [pts], (0, 145, 255))
		cv2.addWeighted(overlay, 0.25, img, 0.75, 0.0, img)
		cv2.polylines(img, [pts], True, (0, 175, 255), 2, cv2.LINE_AA)


def _render_table_views(
	table_img: np.ndarray,
	cam_state: CameraState,
	track: Optional[TrackResult],
	need_control_view: bool,
	enhancer: Optional[AutoEnhancer],
	zone: PolygonZone,
	crop_box: Tuple[int, int, int, int],
	frame_w: int,
	frame_h: int,
	table_color_bgr: Tuple[int, int, int],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
	"""
	Render clean natural rectangular broadcast crop (`wall_img`) and optional diagnostic
	control monitor (`ctrl_img`) with polygon/exclusion overlays and tracking vectors.
	"""
	t_h, t_w = table_img.shape[:2]
	win_w = max(64, min(t_w, int(round(cam_state.win_w))))
	win_h = max(64, min(t_h, int(round(cam_state.win_h))))

	if win_w >= t_w - 2 and win_h >= t_h - 2:
		cropped = table_img
	else:
		wx, wy = _get_safe_window(cam_state.cam_x, cam_state.cam_y, t_w, t_h, win_w, win_h)
		cropped = table_img[wy : wy + win_h, wx : wx + win_w]

	target_h = min(t_h, settings.max_output_height)
	target_w = max(64, int(round(target_h * (win_w / float(max(1, win_h))))))
	if target_w > settings.max_output_width:
		target_w = settings.max_output_width
		target_h = min(settings.max_output_height, max(64, int(round(target_w * (win_h / float(max(1, win_w)))))))

	if cropped.shape[1] != target_w or cropped.shape[0] != target_h:
		wall_img = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
	else:
		wall_img = cropped.copy()

	if enhancer is not None:
		wall_img = enhancer.apply(wall_img)

	if not need_control_view:
		return wall_img, None

	ctrl_h = min(t_h, 540)
	ctrl_w = max(64, int(round(ctrl_h * (t_w / float(max(1, t_h))))))
	ctrl_img = (
		cv2.resize(table_img, (ctrl_w, ctrl_h), interpolation=cv2.INTER_LINEAR)
		if (t_w != ctrl_w or t_h != ctrl_h)
		else table_img.copy()
	)
	if enhancer is not None:
		ctrl_img = enhancer.apply(ctrl_img)

	_draw_polygon_overlay(ctrl_img, zone, crop_box, frame_w, frame_h, ctrl_w, ctrl_h, table_color_bgr)

	sx = ctrl_w / float(max(1, t_w))
	sy = ctrl_h / float(max(1, t_h))

	if track is not None:
		bx, by, bw, bh = track.bbox
		rx1 = max(2, int(round(bx * sx)))
		ry1 = max(2, int(round(by * sy)))
		rx2 = min(ctrl_w - 3, int(round((bx + bw) * sx)))
		ry2 = min(ctrl_h - 3, int(round((by + bh) * sy)))
		cv2.rectangle(ctrl_img, (rx1 - 1, ry1 - 1), (rx2 + 1, ry2 + 1), (10, 15, 10), 4)
		cv2.rectangle(ctrl_img, (rx1, ry1), (rx2, ry2), (0, 240, 85), 2)
		conf_label = f"{track.source.upper()} {track.conf:.2f}"
		cv2.rectangle(ctrl_img, (rx1, max(0, ry1 - 18)), (min(ctrl_w - 2, rx1 + 92), ry1), (15, 23, 42), -1)
		cv2.putText(ctrl_img, conf_label, (rx1 + 4, max(12, ry1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 240, 85), 1, cv2.LINE_AA)

	if cam_state.mode in ("tracking", "holding", "focus"):
		px = max(4, min(ctrl_w - 5, int(round(cam_state.pred_x * sx))))
		py = max(4, min(ctrl_h - 5, int(round(cam_state.pred_y * sy))))
		color_map = {
			"tracking": (255, 210, 0),
			"holding": (0, 185, 255),
			"focus": (255, 120, 220),
		}
		marker_color = color_map[cam_state.mode]
		if track is not None and cam_state.mode != "focus":
			bx, by, bw, bh = track.bbox
			rcx = max(4, min(ctrl_w - 5, int(round((bx + bw * 0.5) * sx))))
			rcy = max(4, min(ctrl_h - 5, int(round((by + bh * 0.5) * sy))))
			if abs(px - rcx) + abs(py - rcy) >= 6:
				cv2.arrowedLine(ctrl_img, (rcx, rcy), (px, py), (255, 210, 0), 2, tipLength=0.35)
		cv2.drawMarker(ctrl_img, (px, py), marker_color, markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)

	mode_tag = cam_state.mode.upper()
	cv2.rectangle(ctrl_img, (8, 8), (118, 28), (15, 23, 42), -1)
	cv2.putText(ctrl_img, mode_tag, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (226, 232, 240), 1, cv2.LINE_AA)

	return wall_img, ctrl_img


class _TableRuntime:
	"""Encapsulates per-table detector, track associator, enhancer, and predictive camera tracker."""

	def __init__(self, side: str, tracking_settings: TrackingSettings, mode_cfg: TableControlMode):
		self.side = side
		self.detector = PolygonHybridDetector()
		self.associator = MultiCandidateTrackAssociator(confirm_frames=2)
		self.enhancer = AutoEnhancer(enabled=tracking_settings.auto_enhance)
		self.tracker = PredictiveCameraTracker(
			hold_sec=tracking_settings.hold_sec,
			lead_sec=tracking_settings.lead_sec,
			zoom_w_ratio=tracking_settings.zoom_level,
			adaptive_zoom=tracking_settings.adaptive_zoom,
			smoothness=tracking_settings.smoothness,
		)
		self.tracker.set_control_mode(mode_cfg)
		self.latest_track: Optional[TrackResult] = None
		self.last_det_time: float = 0.0
		self.det_seq: int = 0
		self.status: str = "idle"
		self.last_conf: Optional[float] = None
		self.mode_name: str = mode_cfg.mode


class VisionPipeline:
	"""
	Single-process, multithreaded GPU-shared vision pipeline:
	- Supports single-camera (split-table) and dual-camera (dedicated Red/Blue) topologies.
	- Shares one InferenceEngine across both tables (batched when dynamic CUDA/TRT, sequential on static batch=1 ONNX).
	- Runs 60 FPS render/JPEG encoding decoupled from capture and inference.
	- Serves on-demand 15 FPS raw calibration streams only when viewers are connected.
	"""

	def __init__(
		self,
		red_broadcaster: AsyncFrameBroadcaster,
		blue_broadcaster: AsyncFrameBroadcaster,
		red_ctrl_broadcaster: AsyncFrameBroadcaster,
		blue_ctrl_broadcaster: AsyncFrameBroadcaster,
		raw_primary_broadcaster: AsyncFrameBroadcaster,
		raw_secondary_broadcaster: Optional[AsyncFrameBroadcaster] = None,
		initial_zones: Optional[TableZoneConfig] = None,
		initial_settings: Optional[TrackingSettings] = None,
		initial_modes: Optional[Dict[str, TableControlMode]] = None,
		topology: str = "single",
		primary_source: Union[int, str] = 0,
		secondary_source: Optional[Union[int, str]] = None,
	):
		self.red_broadcaster = red_broadcaster
		self.blue_broadcaster = blue_broadcaster
		self.red_ctrl_broadcaster = red_ctrl_broadcaster
		self.blue_ctrl_broadcaster = blue_ctrl_broadcaster
		self.raw_primary_broadcaster = raw_primary_broadcaster
		self.raw_secondary_broadcaster = raw_secondary_broadcaster

		self._lock = threading.RLock()
		self._source_op_lock = threading.Lock()
		self._started_at = time.monotonic()
		self._running = False

		self._topology = topology if topology in ("single", "dual") else "single"
		self._primary_source_spec: Union[int, str] = primary_source
		self._secondary_source_spec: Optional[Union[int, str]] = secondary_source
		self._primary_src: Optional[VideoSource] = None
		self._secondary_src: Optional[VideoSource] = None

		self._primary_frame: Optional[np.ndarray] = None
		self._primary_seq: int = 0
		self._primary_res: Optional[Tuple[int, int]] = None
		self._primary_err: Optional[str] = None

		self._secondary_frame: Optional[np.ndarray] = None
		self._secondary_seq: int = 0
		self._secondary_res: Optional[Tuple[int, int]] = None
		self._secondary_err: Optional[str] = None

		self._zones: TableZoneConfig = initial_zones or default_single_cam_zones()
		self._settings: TrackingSettings = initial_settings or TrackingSettings(
			conf_threshold=settings.yolo_conf,
			detection_fps=settings.detection_fps,
			active_model=settings.active_model,
		)
		modes = initial_modes or {"red": TableControlMode(), "blue": TableControlMode()}

		self.mask_cache = TableMaskCache()
		self.engine = InferenceEngine(initial_model=self._settings.active_model)
		self._tables: Dict[str, _TableRuntime] = {
			"red": _TableRuntime("red", self._settings, modes.get("red", TableControlMode())),
			"blue": _TableRuntime("blue", self._settings, modes.get("blue", TableControlMode())),
		}

		self._recorder_raw_hook = None
		self._recorder_red_hook = None
		self._recorder_blue_hook = None

		self._render_fps: float = 0.0
		self._source_gen: int = 0
		self._threads: list[threading.Thread] = []

	def set_recorder_hooks(self, on_raw=None, on_red=None, on_blue=None) -> None:
		self._recorder_raw_hook = on_raw
		self._recorder_red_hook = on_red
		self._recorder_blue_hook = on_blue

	def _on_primary_frame(self, frame: np.ndarray, frame_id: int) -> None:
		if not self._running:
			return
		if self._recorder_raw_hook is not None:
			try:
				self._recorder_raw_hook(frame)
			except Exception as exc:
				logger.debug("Raw recorder hook error: %s", exc)
		h, w = frame.shape[:2]
		if w > settings.stream_width or h > settings.stream_height:
			scale = min(settings.stream_width / float(w), settings.stream_height / float(h))
			w, h = int(w * scale), int(h * scale)
			frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

		with self._lock:
			self._primary_frame = frame
			self._primary_seq = frame_id
			self._primary_res = (w, h)
			self._primary_err = None

	def _on_secondary_frame(self, frame: np.ndarray, frame_id: int) -> None:
		if not self._running:
			return
		h, w = frame.shape[:2]
		if w > settings.stream_width or h > settings.stream_height:
			scale = min(settings.stream_width / float(w), settings.stream_height / float(h))
			w, h = int(w * scale), int(h * scale)
			frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

		with self._lock:
			self._secondary_frame = frame
			self._secondary_seq = frame_id
			self._secondary_res = (w, h)
			self._secondary_err = None

	def start(self) -> None:
		with self._lock:
			if self._running:
				return
			enable_high_res_timer()
			cv2.setNumThreads(2)
			self._running = True
			self._started_at = time.monotonic()
			gen = self._source_gen

		threading.Thread(target=self._init_sources, args=(gen,), name="PipelineSourceInit", daemon=True).start()
		self._threads = [
			threading.Thread(target=self._inference_loop, name="VisionInferenceThread", daemon=True),
			threading.Thread(target=self._render_loop, name="VisionRenderThread", daemon=True),
			threading.Thread(target=self._raw_preview_loop, name="VisionRawPreviewThread", daemon=True),
		]
		for t in self._threads:
			t.start()

	def stop(self) -> None:
		with self._lock:
			self._running = False
			self._source_gen += 1
			p_src = self._primary_src
			s_src = self._secondary_src
			self._primary_src = None
			self._secondary_src = None

		for b in (
			self.red_broadcaster,
			self.blue_broadcaster,
			self.red_ctrl_broadcaster,
			self.blue_ctrl_broadcaster,
			self.raw_primary_broadcaster,
			self.raw_secondary_broadcaster,
		):
			if b is not None:
				b.stop()

		for src in (p_src, s_src):
			if src is not None:
				src.release()

		for t in self._threads:
			if t.is_alive():
				t.join(timeout=1.0)
		self._threads = []

	def _init_sources(self, gen: int) -> None:
		attempts = 0
		while self._running:
			with self._lock:
				if gen != self._source_gen:
					return
				p_target = self._primary_source_spec
				s_target = self._secondary_source_spec if self._topology == "dual" else None

			try:
				p_obj = VideoSource(p_target, on_frame=self._on_primary_frame, allow_fallback=True)
				s_obj = None
				if s_target is not None:
					s_obj = VideoSource(s_target, on_frame=self._on_secondary_frame, allow_fallback=False)
				with self._lock:
					if gen != self._source_gen or not self._running:
						p_obj.release()
						if s_obj is not None:
							s_obj.release()
						return
					self._primary_src = p_obj
					self._primary_source_spec = p_obj.source
					self._primary_err = None
					self._secondary_src = s_obj
					if s_obj is not None:
						self._secondary_source_spec = s_obj.source
						self._secondary_err = None
				return
			except Exception as exc:
				with self._lock:
					if gen != self._source_gen:
						return
					self._primary_err = str(exc)
				if attempts == 0 or attempts % 12 == 0:
					logger.warning("Waiting for video source (%s): %s", p_target, exc)
				attempts += 1
				time.sleep(min(5.0, 1.0 + attempts * 0.5))

	def switch_sources(
		self,
		topology: str,
		primary_source: Union[int, str],
		secondary_source: Optional[Union[int, str]] = None,
	) -> dict:
		topo = topology if topology in ("single", "dual") else "single"
		with self._source_op_lock:
			with self._lock:
				self._source_gen += 1
				old_p = self._primary_src
				old_s = self._secondary_src
				self._primary_src = None
				self._secondary_src = None
				self._primary_frame = None
				self._secondary_frame = None
				self._primary_seq = 0
				self._secondary_seq = 0
				self._primary_err = None
				self._secondary_err = None

			for src in (old_p, old_s):
				if src is not None:
					src.release()

			try:
				new_p = VideoSource(primary_source, on_frame=self._on_primary_frame, allow_fallback=False)
				new_s = None
				if topo == "dual" and secondary_source is not None and secondary_source != "":
					new_s = VideoSource(secondary_source, on_frame=self._on_secondary_frame, allow_fallback=False)
			except Exception as exc:
				with self._lock:
					self._primary_err = str(exc)
				raise RuntimeError(str(exc)) from exc

			with self._lock:
				self._topology = topo
				self._primary_src = new_p
				self._primary_source_spec = new_p.source
				self._secondary_src = new_s
				self._secondary_source_spec = new_s.source if new_s is not None else secondary_source
				self._reset_tables_locked()

			return self.get_source_status()

	def _reset_tables_locked(self) -> None:
		for rt in self._tables.values():
			rt.detector.reset()
			rt.associator.reset()
			rt.tracker.reset()
			rt.latest_track = None
			rt.last_det_time = 0.0
			rt.last_conf = None
			rt.status = "idle"

	def set_zones(self, zones: TableZoneConfig) -> TableZoneConfig:
		with self._lock:
			self._zones = zones
			self.mask_cache.clear()
			self._reset_tables_locked()
		return zones

	def set_tracking_settings(self, cfg: TrackingSettings) -> dict:
		model_info = None
		with self._lock:
			prev_model = self._settings.active_model
			self._settings = cfg
			for rt in self._tables.values():
				rt.enhancer.set_enabled(cfg.auto_enhance)
				rt.tracker.apply_settings(cfg)

		if cfg.active_model != prev_model:
			model_info = self.engine.load_model(cfg.active_model)
		return model_info or self.engine.info()

	def set_table_mode(self, side: str, mode_cfg: TableControlMode) -> None:
		with self._lock:
			rt = self._tables.get(side)
			if rt is not None:
				rt.tracker.set_control_mode(mode_cfg)
				rt.mode_name = mode_cfg.mode

	def reset_tracking(self, side: Optional[str] = None) -> None:
		with self._lock:
			if side in ("red", "blue"):
				rt = self._tables[side]
				rt.detector.reset()
				rt.associator.reset()
				rt.tracker.reset()
				rt.latest_track = None
				rt.last_det_time = 0.0
				rt.last_conf = None
				rt.status = "idle"
			else:
				self._reset_tables_locked()

	def get_latest_frame(self, channel: str = "primary") -> Optional[np.ndarray]:
		with self._lock:
			if channel == "secondary":
				return self._secondary_frame.copy() if self._secondary_frame is not None else None
			return self._primary_frame.copy() if self._primary_frame is not None else None

	def get_source_status(self) -> dict:
		with self._lock:
			p_desc = describe_source(self._primary_source_spec, WORKSPACE_ROOT)
			p_desc["connected"] = self._primary_frame is not None
			p_desc["resolution"] = list(self._primary_res) if self._primary_res else None
			p_desc["error"] = self._primary_err

			s_desc = describe_source(self._secondary_source_spec, WORKSPACE_ROOT)
			s_desc["connected"] = self._secondary_frame is not None
			s_desc["resolution"] = list(self._secondary_res) if self._secondary_res else None
			s_desc["error"] = self._secondary_err

			return {
				"topology": self._topology,
				"primary": p_desc,
				"secondary": s_desc,
				"activeSpecs": [self._primary_src.source if self._primary_src else None, self._secondary_src.source if self._secondary_src else None],
				"activeResolutions": {
					str(self._primary_src.source): list(self._primary_res) if self._primary_res else None
					for _ in [0] if self._primary_src is not None
				},
			}

	def _get_table_source_frame_locked(self, side: str) -> Tuple[Optional[np.ndarray], int, PolygonZone]:
		zone = self._zones.red if side == "red" else self._zones.blue
		if side == "blue" and self._topology == "dual" and self._secondary_frame is not None:
			return self._secondary_frame, self._secondary_seq, zone
		return self._primary_frame, self._primary_seq, zone

	def _inference_loop(self) -> None:
		last_seq_red = -1
		last_seq_blue = -1
		while self._running:
			t0 = time.perf_counter()
			with self._lock:
				det_fps = max(1, self._settings.detection_fps)
				conf_thresh = float(self._settings.conf_threshold)
				r_frame, r_seq, r_zone = self._get_table_source_frame_locked("red")
				b_frame, b_seq, b_zone = self._get_table_source_frame_locked("blue")
				r_mode = self._tables["red"].mode_name
				b_mode = self._tables["blue"].mode_name

			det_interval = 1.0 / float(det_fps)
			inputs = []
			meta = []

			for side, frame, seq, zone, last_seq, t_mode in (
				("red", r_frame, r_seq, r_zone, last_seq_red, r_mode),
				("blue", b_frame, b_seq, b_zone, last_seq_blue, b_mode),
			):
				if frame is None or seq <= 0 or seq == last_seq or t_mode != "auto":
					continue
				fh, fw = frame.shape[:2]
				crop_box = compute_bounding_crop(zone, fw, fh)
				cx1, cy1, cx2, cy2 = crop_box
				table_slice = frame[cy1:cy2, cx1:cx2]
				th, tw = table_slice.shape[:2]
				aw, ah = _compute_analysis_size(tw, th, fw, fh)
				analysis_img = (
					cv2.resize(table_slice, (aw, ah), interpolation=cv2.INTER_AREA)
					if (aw, ah) != (tw, th)
					else table_slice.copy()
				)
				eff_mask, eroded_mask = self.mask_cache.get_masks(zone, crop_box, fw, fh, aw, ah)
				inputs.append(analysis_img)
				meta.append((side, seq, tw, th, aw, ah, analysis_img, eff_mask, eroded_mask))

			if not inputs:
				time.sleep(0.006)
				continue

			batch_preds = self.engine.predict_batch(inputs, conf_thresh=conf_thresh)
			now = time.perf_counter()

			for idx, (side, seq, tw, th, aw, ah, analysis_img, eff_mask, eroded_mask) in enumerate(meta):
				if side == "red":
					last_seq_red = seq
				else:
					last_seq_blue = seq

				ml_boxes = batch_preds[idx] if idx < len(batch_preds) else []
				with self._lock:
					rt = self._tables[side]
					cands = rt.detector.detect_candidates(
						analysis_img,
						ml_boxes=ml_boxes,
						effective_mask=eff_mask,
						eroded_mask=eroded_mask,
					)
					track_a = rt.associator.update(cands, aw, ah)
					if track_a is not None:
						sx = tw / float(max(1, aw))
						sy = th / float(max(1, ah))
						bx = max(0, min(tw - 1, int(round(track_a.bbox[0] * sx))))
						by = max(0, min(th - 1, int(round(track_a.bbox[1] * sy))))
						bw = max(8, min(tw - bx, int(round(track_a.bbox[2] * sx))))
						bh = max(8, min(th - by, int(round(track_a.bbox[3] * sy))))
						scaled = TrackResult(bbox=(bx, by, bw, bh), conf=track_a.conf, source=track_a.source)
						rt.latest_track = scaled
						rt.last_det_time = now
						rt.det_seq += 1
						rt.last_conf = round(track_a.conf, 3)
					else:
						det_hold = max(1.2, det_interval * 1.5)
						if rt.latest_track is not None and (now - rt.last_det_time) > det_hold:
							rt.latest_track = None
							rt.last_conf = None

			elapsed = time.perf_counter() - t0
			if elapsed < det_interval:
				time.sleep(det_interval - elapsed)

	def _render_loop(self) -> None:
		frame_interval = 1.0 / float(settings.target_fps)
		encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), settings.jpeg_quality]
		prev_t = time.perf_counter()
		last_state: Dict[str, tuple] = {"red": (-1, -1, None, ""), "blue": (-1, -1, None, "")}
		last_enh_seq = {"red": -1, "blue": -1}
		last_det_seq = {"red": -1, "blue": -1}
		last_standby_t = {"red": 0.0, "blue": 0.0}
		fps_t0 = prev_t
		fps_count = 0

		while self._running:
			t0 = time.perf_counter()
			dt = max(0.001, min(0.1, t0 - prev_t))
			prev_t = t0

			for side, wall_b, ctrl_b, rec_hook, color_bgr in (
				("red", self.red_broadcaster, self.red_ctrl_broadcaster, self._recorder_red_hook, (36, 28, 237)),
				("blue", self.blue_broadcaster, self.blue_ctrl_broadcaster, self._recorder_blue_hook, (215, 118, 0)),
			):
				with self._lock:
					frame, seq, zone = self._get_table_source_frame_locked(side)
					if frame is None or seq <= 0:
						if (wall_b.viewer_count > 0 or ctrl_b.viewer_count > 0) and (t0 - last_standby_t[side]) >= 1.5:
							last_standby_t[side] = t0
							standby = _get_standby_jpeg()
							if standby:
								if wall_b.viewer_count > 0:
									wall_b.publish(standby)
								if ctrl_b.viewer_count > 0:
									ctrl_b.publish(standby)
						continue
					rt = self._tables[side]
					fh, fw = frame.shape[:2]
					crop_box = compute_bounding_crop(zone, fw, fh)
					cx1, cy1, cx2, cy2 = crop_box
					table_view = frame[cy1:cy2, cx1:cx2]
					th, tw = table_view.shape[:2]

					if seq != last_enh_seq[side] and (seq % 3 == 1 or last_enh_seq[side] == -1):
						last_enh_seq[side] = seq
						eff_mask, _ = self.mask_cache.get_masks(zone, crop_box, fw, fh, tw, th)
						rt.enhancer.update_from_sample(table_view, mask=eff_mask)

					track = rt.latest_track
					if rt.det_seq != last_det_seq[side] and track is not None:
						last_det_seq[side] = rt.det_seq
						bx, by, bw, bh = track.bbox
						rt.tracker.observe(bx + bw * 0.5, by + bh * 0.5, tw, th, t0, bbox_wh=(bw, bh))

					cam_state = rt.tracker.step(tw, th, dt, t0)
					rt.status = cam_state.mode
					rt.mode_name = rt.tracker.control_mode
					enhancer = rt.enhancer

				need_ctrl = ctrl_b.viewer_count > 0
				prev_tuple = last_state[side]
				cur_tuple = (seq, ctrl_b.viewer_count, track.bbox if track else None, cam_state.mode)
				if prev_tuple == cur_tuple and not cam_state.is_animating:
					continue
				last_state[side] = cur_tuple

				wall_img, ctrl_img = _render_table_views(
					table_view,
					cam_state,
					track,
					need_ctrl,
					enhancer,
					zone,
					crop_box,
					fw,
					fh,
					color_bgr,
				)

				if rec_hook is not None:
					try:
						rec_hook(wall_img)
					except Exception as exc:
						logger.debug("Table %s recorder hook error: %s", side, exc)

				if wall_b.viewer_count > 0:
					ok_w, buf_w = cv2.imencode(".jpg", wall_img, encode_params)
					if ok_w:
						wall_b.publish(buf_w.tobytes())

				if need_ctrl and ctrl_img is not None:
					ok_c, buf_c = cv2.imencode(".jpg", ctrl_img, encode_params)
					if ok_c:
						ctrl_b.publish(buf_c.tobytes())

			fps_count += 1
			if (t0 - fps_t0) >= 1.0:
				self._render_fps = round(fps_count / (t0 - fps_t0), 1)
				fps_count = 0
				fps_t0 = t0

			elapsed = time.perf_counter() - t0
			if elapsed < frame_interval:
				time.sleep(frame_interval - elapsed)

	def _raw_preview_loop(self) -> None:
		last_p_seq = -1
		last_s_seq = -1
		last_standby_p = 0.0
		last_standby_s = 0.0
		while self._running:
			any_viewers = self.raw_primary_broadcaster.viewer_count > 0 or (
				self.raw_secondary_broadcaster is not None and self.raw_secondary_broadcaster.viewer_count > 0
			)
			if not any_viewers:
				time.sleep(0.1)
				continue

			now = time.perf_counter()
			p_frame = None
			s_frame = None
			p_missing = False
			s_missing = False
			with self._lock:
				if self.raw_primary_broadcaster.viewer_count > 0:
					if self._primary_frame is not None and self._primary_seq != last_p_seq:
						last_p_seq = self._primary_seq
						p_frame = self._primary_frame.copy()
					elif self._primary_frame is None and (now - last_standby_p) >= 1.5:
						last_standby_p = now
						p_missing = True
				if self.raw_secondary_broadcaster is not None and self.raw_secondary_broadcaster.viewer_count > 0:
					if self._secondary_frame is not None and self._secondary_seq != last_s_seq:
						last_s_seq = self._secondary_seq
						s_frame = self._secondary_frame.copy()
					elif self._secondary_frame is None and (now - last_standby_s) >= 1.5:
						last_standby_s = now
						s_missing = True

			if p_frame is not None:
				jpg = encode_raw_frame_jpeg(p_frame, max_width=960)
				if jpg:
					self.raw_primary_broadcaster.publish(jpg)
			elif p_missing:
				standby = _get_standby_jpeg()
				if standby:
					self.raw_primary_broadcaster.publish(standby)

			if s_frame is not None and self.raw_secondary_broadcaster is not None:
				jpg = encode_raw_frame_jpeg(s_frame, max_width=960)
				if jpg:
					self.raw_secondary_broadcaster.publish(jpg)
			elif s_missing and self.raw_secondary_broadcaster is not None:
				standby = _get_standby_jpeg()
				if standby:
					self.raw_secondary_broadcaster.publish(standby)

			time.sleep(0.066)

	def get_telemetry(self) -> TelemetrySnapshot:
		eng = self.engine.info()
		with self._lock:
			cap_fps = self._primary_src.measured_fps if self._primary_src is not None else 0.0
			red_rt = self._tables["red"]
			blue_rt = self._tables["blue"]
			return TelemetrySnapshot(
				backend=eng["backend"],
				device=eng["device"],
				model_name=eng["model_name"],
				batch_mode=eng["batch_mode"],
				capture_fps=round(float(cap_fps), 1),
				inference_ms=eng["last_inference_ms"],
				render_fps=self._render_fps,
				topology=self._topology,
				red_status=red_rt.status,
				blue_status=blue_rt.status,
				red_conf=red_rt.last_conf,
				blue_conf=blue_rt.last_conf,
				red_mode=red_rt.mode_name,
				blue_mode=blue_rt.mode_name,
				viewers={
					"red": self.red_broadcaster.viewer_count,
					"blue": self.blue_broadcaster.viewer_count,
					"red_ctrl": self.red_ctrl_broadcaster.viewer_count,
					"blue_ctrl": self.blue_ctrl_broadcaster.viewer_count,
					"raw": self.raw_primary_broadcaster.viewer_count,
				},
				uptime_sec=round(time.monotonic() - self._started_at, 1),
			)
