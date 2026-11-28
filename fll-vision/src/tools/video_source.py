import ctypes
import glob
import os
import sys
import threading
import time
from typing import List, Optional
import cv2

from src.app.config import STREAM_HEIGHT, STREAM_WIDTH, TARGET_FPS


def enable_high_res_timer():
	if sys.platform.startswith("win"):
		try:
			ctypes.windll.winmm.timeBeginPeriod(1)
		except Exception:
			pass


def _try_open_camera(index):
	if sys.platform.startswith("win") and isinstance(index, int):
		# Prefer DirectShow + MJPG so USB 2.0 cameras deliver 30-60 FPS instead of 10 FPS YUY2
		cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
		if cap.isOpened():
			cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
			cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
			cap.set(cv2.CAP_PROP_FRAME_WIDTH, STREAM_WIDTH)
			cap.set(cv2.CAP_PROP_FRAME_HEIGHT, STREAM_HEIGHT)
			cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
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
		# Prefer V4L2 + MJPG on Linux / DGX Spark for high-FPS 1080p USB capture
		cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
		if cap.isOpened():
			cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
			cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
			cap.set(cv2.CAP_PROP_FRAME_WIDTH, STREAM_WIDTH)
			cap.set(cv2.CAP_PROP_FRAME_HEIGHT, STREAM_HEIGHT)
			cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
			ret, frame = cap.read()
			if ret and frame is not None:
				return cap, frame
			cap.release()

	# Fallback to default backend (MSMF / V4L2) without forcing FOURCC
	cap = cv2.VideoCapture(index)
	if cap.isOpened():
		cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
		cap.set(cv2.CAP_PROP_FRAME_WIDTH, STREAM_WIDTH)
		cap.set(cv2.CAP_PROP_FRAME_HEIGHT, STREAM_HEIGHT)
		cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
		ret, frame = cap.read()
		if ret and frame is not None:
			return cap, frame
		cap.release()

	return None, None


def _probe_single_camera(target) -> Optional[tuple[int, int]]:
	"""Quickly checks if a camera index or /dev/video path produces a valid frame."""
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


def probe_cameras(active_source=None, active_resolution=None, max_index: int = 5) -> List[dict]:
	"""
	Detects connected cameras for hot-plug selection.
	Skips re-opening `active_source` if it is already open so the live stream is never interrupted.
	"""
	cameras: List[dict] = []
	seen_ids = set()

	active_int = active_source if isinstance(active_source, int) else None
	active_str = active_source if isinstance(active_source, str) and active_source.startswith("/dev/video") else None

	if active_int is not None:
		res_str = f"{active_resolution[0]}x{active_resolution[1]}" if active_resolution else None
		cameras.append(
			{
				"id": str(active_int),
				"index": active_int,
				"label": f"Camera {active_int}",
				"resolution": res_str,
				"active": True,
			}
		)
		seen_ids.add(str(active_int))
	elif active_str is not None:
		res_str = f"{active_resolution[0]}x{active_resolution[1]}" if active_resolution else None
		cameras.append(
			{
				"id": active_str,
				"index": None,
				"label": active_str,
				"resolution": res_str,
				"active": True,
			}
		)
		seen_ids.add(active_str)

	if sys.platform.startswith("linux"):
		dev_paths = sorted(glob.glob("/dev/video*"))
		for dev in dev_paths:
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
		if str(idx) in seen_ids:
			consecutive_misses = 0
			continue
		res = _probe_single_camera(idx)
		if res is not None:
			consecutive_misses = 0
			cameras.append(
				{
					"id": str(idx),
					"index": idx,
					"label": f"Camera {idx}",
					"resolution": f"{res[0]}x{res[1]}",
					"active": False,
				}
			)
			seen_ids.add(str(idx))
		else:
			consecutive_misses += 1
			if consecutive_misses >= 2 and idx >= 2:
				break

	cameras.sort(key=lambda c: (0 if c["active"] else 1, c["id"]))
	return cameras


def _is_live_stream_source(source) -> bool:
	if isinstance(source, int):
		return True
	if isinstance(source, str):
		lower = source.lower()
		return lower.startswith(("/dev/video", "rtsp://", "rtmp://", "http://", "https://"))
	return False


class VideoSource:
	def __init__(self, source, on_frame=None, allow_fallback: bool = True):
		enable_high_res_timer()
		self.source = source
		self.on_frame = on_frame
		self.cap = None
		first_frame = None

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
			raise RuntimeError(f"Source Error: {source}")

		self.resolution = (int(first_frame.shape[1]), int(first_frame.shape[0]))
		self._latest_frame = first_frame
		self._frame_id = 1
		self._running = True
		self._lock = threading.Lock()

		if self.on_frame is not None:
			try:
				self.on_frame(first_frame, 1)
			except Exception:
				pass

		self._thread = threading.Thread(target=self._capture_loop, daemon=True)
		self._thread.start()

	def _capture_loop(self):
		is_file = not _is_live_stream_source(self.source)
		frame_interval = 1.0 / TARGET_FPS
		while self._running:
			t0 = time.perf_counter()
			try:
				ret, frame = self.cap.read()
			except Exception:
				if not self._running:
					break
				time.sleep(0.01)
				continue
			if not ret or frame is None:
				if is_file:
					self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
					continue
				time.sleep(0.004)
				continue

			with self._lock:
				self._latest_frame = frame
				self._frame_id += 1
				fid = self._frame_id

			if self.on_frame is not None:
				try:
					self.on_frame(frame, fid)
				except Exception:
					pass

			if is_file:
				elapsed = time.perf_counter() - t0
				if elapsed < frame_interval:
					time.sleep(frame_interval - elapsed)

	def read(self):
		with self._lock:
			return self._latest_frame

	def read_with_id(self):
		with self._lock:
			return self._frame_id, self._latest_frame

	def release(self):
		self._running = False
		if hasattr(self, "_thread") and self._thread is not None and self._thread.is_alive():
			self._thread.join(timeout=0.4)
		if self.cap is not None and self.cap.isOpened():
			try:
				self.cap.release()
			except Exception:
				pass
