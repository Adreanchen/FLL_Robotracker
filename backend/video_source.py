from __future__ import annotations

import ctypes
import glob
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Dict, Iterable, List, Optional, Tuple, Union
import cv2
import numpy as np

from .config import WORKSPACE_ROOT, settings

logger = logging.getLogger("robotracki.video_source")

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def enable_high_res_timer() -> None:
	if sys.platform.startswith("win"):
		try:
			ctypes.windll.winmm.timeBeginPeriod(1)
		except Exception:
			pass


def _try_open_camera(index: Union[int, str]):
	if sys.platform.startswith("win") and isinstance(index, int):
		cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
		if cap.isOpened():
			cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
			cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
			cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.stream_width)
			cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.stream_height)
			cap.set(cv2.CAP_PROP_FPS, settings.target_fps)
			try:
				cap.set(cv2.CAP_PROP_AUTO_WB, 1)
				cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
			except Exception:
				pass
			ret, frame = cap.read()
			if ret and frame is not None:
				return cap, frame
			cap.release()
	elif sys.platform.startswith("linux"):
		cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
		if cap.isOpened():
			cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
			cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
			cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.stream_width)
			cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.stream_height)
			cap.set(cv2.CAP_PROP_FPS, settings.target_fps)
			ret, frame = cap.read()
			if ret and frame is not None:
				return cap, frame
			cap.release()

	cap = cv2.VideoCapture(index)
	if cap.isOpened():
		cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
		cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.stream_width)
		cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.stream_height)
		cap.set(cv2.CAP_PROP_FPS, settings.target_fps)
		ret, frame = cap.read()
		if ret and frame is not None:
			return cap, frame
		cap.release()

	return None, None


def _probe_single_camera(target: Union[int, str]) -> Optional[Tuple[int, int]]:
	cap = None
	try:
		if sys.platform.startswith("win") and isinstance(target, int):
			cap = cv2.VideoCapture(target, cv2.CAP_DSHOW)
		elif sys.platform.startswith("linux"):
			cap = cv2.VideoCapture(target, cv2.CAP_V4L2)
		else:
			cap = cv2.VideoCapture(target)
		if not cap or not cap.isOpened():
			return None
		ret, frame = cap.read()
		if ret and frame is not None:
			return int(frame.shape[1]), int(frame.shape[0])
	except Exception:
		pass
	finally:
		if cap is not None:
			try:
				cap.release()
			except Exception:
				pass
	return None


def probe_cameras(
	active_sources: Iterable[Union[int, str, None]] = (),
	active_resolutions: Optional[Dict[str, Optional[List[int]]]] = None,
	max_index: int = 5,
) -> List[dict]:
	"""
	Discover connected USB/V4L2 cameras for hot-plug selection.
	Never re-opens any source in `active_sources` so live streams are never disrupted.
	"""
	cameras: List[dict] = []
	seen_ids = set()
	res_map = active_resolutions or {}

	for src in active_sources:
		if src is None:
			continue
		if isinstance(src, int):
			sid = str(src)
			res = res_map.get(sid)
			cameras.append(
				{
					"id": sid,
					"index": src,
					"label": f"Camera {src}",
					"resolution": f"{res[0]}x{res[1]}" if res else None,
					"active": True,
				}
			)
			seen_ids.add(sid)
		elif isinstance(src, str) and src.startswith("/dev/video"):
			res = res_map.get(src)
			cameras.append(
				{
					"id": src,
					"index": None,
					"label": f"Camera ({os.path.basename(src)})",
					"resolution": f"{res[0]}x{res[1]}" if res else None,
					"active": True,
				}
			)
			seen_ids.add(src)

	if sys.platform.startswith("linux"):
		for dev in sorted(glob.glob("/dev/video*")):
			if dev in seen_ids:
				continue
			res = _probe_single_camera(dev)
			if res is not None:
				cameras.append(
					{
						"id": dev,
						"index": None,
						"label": f"Camera ({os.path.basename(dev)})",
						"resolution": f"{res[0]}x{res[1]}",
						"active": False,
					}
				)
				seen_ids.add(dev)

	consecutive_misses = 0
	for idx in range(max_index + 1):
		sid = str(idx)
		if sid in seen_ids:
			consecutive_misses = 0
			continue
		res = _probe_single_camera(idx)
		if res is not None:
			consecutive_misses = 0
			cameras.append(
				{
					"id": sid,
					"index": idx,
					"label": f"Camera {idx}",
					"resolution": f"{res[0]}x{res[1]}",
					"active": False,
				}
			)
			seen_ids.add(sid)
		else:
			consecutive_misses += 1
			if consecutive_misses >= 2 and idx >= 2:
				break

	cameras.sort(key=lambda c: (0 if c["active"] else 1, c["id"]))
	return cameras


def list_video_files(workspace_root: Union[str, Path] = WORKSPACE_ROOT) -> List[dict]:
	"""Return playable video files from `<workspace>/videos/` and `<workspace>/recordings/`."""
	root = Path(workspace_root).resolve()
	items: List[dict] = []
	seen = set()

	for directory in (root / "videos", root / "recordings", root):
		if not directory.is_dir():
			continue
		try:
			entries = sorted(directory.iterdir(), key=lambda p: p.name.lower())
		except OSError:
			continue
		for entry in entries:
			if not entry.is_file() or entry.suffix.lower() not in VIDEO_EXTENSIONS:
				continue
			rel = entry.relative_to(root).as_posix()
			if rel in seen:
				continue
			seen.add(rel)
			try:
				size_mb = round(entry.stat().st_size / (1024 * 1024), 1)
			except OSError:
				size_mb = 0.0
			items.append(
				{
					"id": rel,
					"label": entry.name,
					"path": rel,
					"sizeMb": size_mb,
				}
			)
	return items


def resolve_requested_source(raw_source: str, workspace_root: Union[str, Path] = WORKSPACE_ROOT) -> Union[int, str]:
	val = (raw_source or "").strip()
	if not val:
		raise ValueError("Please specify a camera index, video file, or stream URL.")

	if val.isdigit():
		idx = int(val)
		if idx < 0 or idx > 32:
			raise ValueError("Camera index must be between 0 and 32.")
		return idx

	lower = val.lower()
	if lower.startswith(("/dev/video", "rtsp://", "rtmp://", "http://", "https://")):
		return val

	root = Path(workspace_root).resolve()
	cand = Path(val)
	cand = (root / cand).resolve() if not cand.is_absolute() else cand.resolve()

	if not cand.is_file():
		raise ValueError(f"Video file not found: {val}")
	if cand.suffix.lower() not in VIDEO_EXTENSIONS:
		raise ValueError(f"Unsupported video file type: {cand.suffix}")
	return str(cand)


def normalize_source_id(source, workspace_root: Union[str, Path] = WORKSPACE_ROOT) -> str:
	if source is None:
		return ""
	if isinstance(source, int):
		return str(source)
	raw = str(source)
	try:
		root = Path(workspace_root).resolve()
		return Path(raw).resolve().relative_to(root).as_posix()
	except Exception:
		return raw


def describe_source(source, workspace_root: Union[str, Path] = WORKSPACE_ROOT) -> dict:
	if source is None or source == "":
		return {"id": "", "type": "none", "label": "None"}
	norm_id = normalize_source_id(source, workspace_root)
	if isinstance(source, int):
		return {"id": norm_id, "type": "camera", "label": f"Camera {source}"}
	lower = str(source).lower()
	if lower.startswith("/dev/video"):
		return {"id": norm_id, "type": "camera", "label": f"Camera ({os.path.basename(norm_id)})"}
	if lower.startswith(("rtsp://", "rtmp://", "http://", "https://")):
		return {"id": norm_id, "type": "stream", "label": norm_id}
	return {"id": norm_id, "type": "video", "label": os.path.basename(norm_id)}


def _is_live_stream_source(source) -> bool:
	if isinstance(source, int):
		return True
	if isinstance(source, str):
		lower = source.lower()
		return lower.startswith(("/dev/video", "rtsp://", "rtmp://", "http://", "https://"))
	return False


def _resolve_file_fps(cap) -> float:
	try:
		fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
	except Exception:
		fps = 0.0
	if not math.isfinite(fps) or fps < 1.0 or fps > 120.0:
		return 30.0
	return fps


class VideoSource:
	"""
	Low-latency camera / RTSP / looping video file reader publishing immutable
	frame references via `on_frame(frame, frame_id)`.
	"""

	def __init__(self, source: Union[int, str], on_frame=None, allow_fallback: bool = True):
		enable_high_res_timer()
		self.source: Union[int, str] = source
		self.on_frame = on_frame
		self.cap = None
		first_frame: Optional[np.ndarray] = None

		if isinstance(source, int):
			self.cap, first_frame = _try_open_camera(source)
			if self.cap is None and allow_fallback:
				alt = 0 if source != 0 else 1
				self.cap, first_frame = _try_open_camera(alt)
				if self.cap is not None:
					self.source = alt
		elif isinstance(source, str) and source.startswith("/dev/video"):
			self.cap, first_frame = _try_open_camera(source)
		else:
			cap = cv2.VideoCapture(source)
			if cap.isOpened():
				ret, frame = cap.read()
				if ret and frame is not None:
					self.cap = cap
					first_frame = frame
				else:
					cap.release()

		if self.cap is None or first_frame is None:
			raise RuntimeError(f"Could not open video source: {source}")

		self.is_file = not _is_live_stream_source(self.source)
		self.fps = _resolve_file_fps(self.cap) if self.is_file else float(settings.target_fps)
		self.resolution = (int(first_frame.shape[1]), int(first_frame.shape[0]))
		self._latest_frame = first_frame
		self._frame_id = 1
		self._running = True
		self._lock = threading.Lock()
		self.measured_fps: float = self.fps

		if self.on_frame is not None:
			try:
				self.on_frame(first_frame, 1)
			except Exception as exc:
				logger.warning("Initial frame callback failed for %s: %s", self.source, exc)

		self._thread = threading.Thread(target=self._capture_loop, name=f"VideoSource-{self.source}", daemon=True)
		self._thread.start()

	def _capture_loop(self) -> None:
		is_file = self.is_file
		frame_interval = 1.0 / max(1.0, self.fps)
		next_frame_t = time.perf_counter() + frame_interval
		fps_t0 = time.perf_counter()
		fps_frames = 0

		while self._running:
			if is_file:
				now = time.perf_counter()
				wait_s = next_frame_t - now
				if wait_s > 0.0:
					time.sleep(wait_s)
				elif wait_s < -0.25:
					next_frame_t = time.perf_counter()
				next_frame_t += frame_interval

			try:
				ret, frame = self.cap.read()
			except Exception as exc:
				if not self._running:
					break
				logger.debug("Capture read error on %s: %s", self.source, exc)
				time.sleep(0.01)
				continue

			if not ret or frame is None:
				if is_file:
					self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
					next_frame_t = time.perf_counter()
					continue
				time.sleep(0.005)
				continue

			fps_frames += 1
			now_fps = time.perf_counter()
			dt_fps = now_fps - fps_t0
			if dt_fps >= 1.0:
				self.measured_fps = round(fps_frames / dt_fps, 1)
				fps_frames = 0
				fps_t0 = now_fps

			with self._lock:
				self._latest_frame = frame
				self._frame_id += 1
				fid = self._frame_id

			if self.on_frame is not None:
				try:
					self.on_frame(frame, fid)
				except Exception as exc:
					logger.warning("Frame callback error on %s: %s", self.source, exc)

	def read(self) -> Optional[np.ndarray]:
		with self._lock:
			return self._latest_frame

	def read_with_id(self) -> Tuple[int, Optional[np.ndarray]]:
		with self._lock:
			return self._frame_id, self._latest_frame

	def release(self) -> None:
		self._running = False
		if hasattr(self, "_thread") and self._thread is not None and self._thread.is_alive():
			self._thread.join(timeout=0.5)
		if self.cap is not None and self.cap.isOpened():
			try:
				self.cap.release()
			except Exception:
				pass
