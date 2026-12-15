from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import queue
import re
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from .config import RECORDINGS_DIR

logger = logging.getLogger("robotracki.recorder")

DEFAULT_QUEUE_MAXSIZE = 120
DEFAULT_FALLBACK_FPS = 25.0
MIN_FPS = 5.0
MAX_FPS = 60.0
INITIAL_BUFFER_MAX_FRAMES = 10
INITIAL_BUFFER_MAX_SEC = 0.45
VALID_CHANNELS = ("raw", "red", "blue")


def _clamp_fps(fps: float) -> float:
	return max(MIN_FPS, min(MAX_FPS, float(fps)))


def _estimate_fps(timestamps: List[float], fallback: float = DEFAULT_FALLBACK_FPS) -> float:
	if len(timestamps) < 2:
		return fallback
	dt = timestamps[-1] - timestamps[0]
	if dt <= 1e-4:
		return fallback
	return round(_clamp_fps((len(timestamps) - 1) / dt), 2)


def _slugify(text: str, max_len: int = 48) -> str:
	cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (text or "").strip())
	cleaned = re.sub(r"_+", "_", cleaned).strip("_")
	return cleaned[:max_len]


class _ChannelRecorder:
	"""Single-channel non-blocking MP4 recorder."""

	def __init__(self, channel: str, output_dir: Path, max_queue_size: int = DEFAULT_QUEUE_MAXSIZE):
		self.channel = channel
		self._output_dir = output_dir
		self._max_queue_size = max(1, int(max_queue_size))

		self._lock = threading.Lock()
		self._recording = False
		self._queue: Optional[queue.Queue] = None
		self._stop_event: Optional[threading.Event] = None
		self._thread: Optional[threading.Thread] = None

		self._file_path: Optional[Path] = None
		self._frames_written = 0
		self._dropped_frames = 0
		self._started_at: Optional[float] = None
		self._stopped_at: Optional[float] = None
		self._fps: Optional[float] = None
		self._resolution: Optional[List[int]] = None
		self._error: Optional[str] = None

	def _next_path(self, stamp: str, label_slug: str) -> Path:
		prefix = f"{stamp}_{label_slug}_{self.channel}" if label_slug else f"{stamp}_{self.channel}"
		cand = self._output_dir / f"{prefix}.mp4"
		if not cand.exists():
			return cand
		idx = 1
		while True:
			cand = self._output_dir / f"{prefix}_{idx}.mp4"
			if not cand.exists():
				return cand
			idx += 1

	def start(self, stamp: str, label_slug: str) -> None:
		with self._lock:
			if self._recording:
				return
			self._output_dir.mkdir(parents=True, exist_ok=True)
			out_path = self._next_path(stamp, label_slug)
			q: queue.Queue = queue.Queue(maxsize=self._max_queue_size)
			stop_ev = threading.Event()

			self._queue = q
			self._stop_event = stop_ev
			self._file_path = out_path
			self._frames_written = 0
			self._dropped_frames = 0
			self._started_at = time.monotonic()
			self._stopped_at = None
			self._fps = None
			self._resolution = None
			self._error = None
			self._recording = True

			t = threading.Thread(
				target=self._writer_loop,
				args=(out_path, q, stop_ev),
				name=f"Recorder-{self.channel}",
				daemon=True,
			)
			self._thread = t
			t.start()

	def on_frame(self, frame: np.ndarray) -> None:
		if not self._recording:
			return
		q = self._queue
		if q is None or frame is None:
			return
		try:
			q.put_nowait((time.monotonic(), frame.copy()))
		except queue.Full:
			with self._lock:
				self._dropped_frames += 1

	def stop(self) -> None:
		with self._lock:
			if not self._recording:
				t = self._thread
			else:
				self._recording = False
				self._stopped_at = time.monotonic()
				stop_ev = self._stop_event
				q = self._queue
				t = self._thread
				if stop_ev is not None:
					stop_ev.set()
				if q is not None:
					try:
						q.put_nowait(None)
					except queue.Full:
						pass

		if t is not None and t.is_alive():
			t.join(timeout=10.0)

		with self._lock:
			if self._thread is t:
				self._thread = None
				self._queue = None
				self._stop_event = None

	def status(self) -> dict:
		with self._lock:
			if self._started_at is None:
				duration = 0.0
			elif self._recording or self._stopped_at is None:
				duration = max(0.0, time.monotonic() - self._started_at)
			else:
				duration = max(0.0, self._stopped_at - self._started_at)
			return {
				"channel": self.channel,
				"recording": bool(self._recording),
				"file": self._file_path.name if self._file_path is not None else None,
				"frames_written": int(self._frames_written),
				"dropped_frames": int(self._dropped_frames),
				"duration_seconds": round(duration, 2),
				"fps": self._fps,
				"resolution": list(self._resolution) if self._resolution is not None else None,
				"error": self._error,
			}

	@staticmethod
	def _normalize(frame: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
		if frame.ndim == 2:
			frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
		ew, eh = size
		h, w = frame.shape[:2]
		if w != ew or h != eh:
			frame = cv2.resize(frame, (ew, eh), interpolation=cv2.INTER_AREA)
		return frame

	def _writer_loop(self, output_path: Path, q: queue.Queue, stop_ev: threading.Event) -> None:
		buffered: List[Tuple[float, np.ndarray]] = []
		writer: Optional[cv2.VideoWriter] = None

		try:
			while True:
				if len(buffered) >= INITIAL_BUFFER_MAX_FRAMES:
					break
				if len(buffered) >= 2 and (time.monotonic() - buffered[0][0]) >= INITIAL_BUFFER_MAX_SEC:
					break
				if stop_ev.is_set() and q.empty():
					break
				try:
					item = q.get(timeout=0.05)
				except queue.Empty:
					continue
				if item is None:
					if stop_ev.is_set() and q.empty():
						break
					continue
				buffered.append(item)

			if not buffered:
				with self._lock:
					if self._file_path == output_path:
						self._file_path = None
				return

			fps = _estimate_fps([ts for ts, _ in buffered])
			first = buffered[0][1]
			h, w = first.shape[:2]
			expected_size = (w, h)

			fourcc = cv2.VideoWriter_fourcc(*"mp4v")
			writer = cv2.VideoWriter(str(output_path), fourcc, fps, expected_size)
			if not writer.isOpened():
				with self._lock:
					self._error = f"Failed to open VideoWriter for {output_path.name}"
					self._recording = False
				return

			with self._lock:
				self._fps = fps
				self._resolution = [w, h]

			for _, frame in buffered:
				writer.write(self._normalize(frame, expected_size))
				with self._lock:
					self._frames_written += 1
			buffered.clear()

			while True:
				if stop_ev.is_set() and q.empty():
					break
				try:
					item = q.get(timeout=0.05)
				except queue.Empty:
					continue
				if item is None:
					if stop_ev.is_set() and q.empty():
						break
					continue
				_, frame = item
				writer.write(self._normalize(frame, expected_size))
				with self._lock:
					self._frames_written += 1
		except Exception as exc:
			logger.error("Recorder %s error: %s", self.channel, exc, exc_info=True)
			with self._lock:
				self._error = str(exc)
				self._recording = False
		finally:
			if writer is not None:
				writer.release()


class MultiStreamRecorder:
	"""Coordinates synchronized multi-channel recording (`raw`, `red`, `blue`) into `recordings/`."""

	def __init__(self, recordings_dir: Path | None = None, max_queue_size: int = DEFAULT_QUEUE_MAXSIZE):
		self.recordings_dir = Path(recordings_dir or RECORDINGS_DIR).resolve()
		self._op_lock = threading.Lock()
		self._channels: Dict[str, _ChannelRecorder] = {
			ch: _ChannelRecorder(ch, self.recordings_dir, max_queue_size=max_queue_size)
			for ch in VALID_CHANNELS
		}
		self._active_label: str = ""
		self._match_synced: bool = False

	def start(
		self,
		channels: Sequence[str] = ("raw",),
		label: str = "",
		match_synced: bool = False,
	) -> dict:
		selected = [ch for ch in channels if ch in VALID_CHANNELS]
		if not selected:
			selected = ["raw"]
		stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		slug = _slugify(label)

		with self._op_lock:
			self._active_label = label.strip()
			self._match_synced = bool(match_synced)
			for ch in selected:
				self._channels[ch].start(stamp, slug)
			return self.status()

	def stop(self) -> dict:
		with self._op_lock:
			for rec in self._channels.values():
				rec.stop()
			self._match_synced = False
			return self.status()

	def on_raw_frame(self, frame: np.ndarray) -> None:
		self._channels["raw"].on_frame(frame)

	def on_red_frame(self, frame: np.ndarray) -> None:
		self._channels["red"].on_frame(frame)

	def on_blue_frame(self, frame: np.ndarray) -> None:
		self._channels["blue"].on_frame(frame)

	def is_recording(self) -> bool:
		return any(rec.status()["recording"] for rec in self._channels.values())

	def is_match_synced(self) -> bool:
		return self._match_synced and self.is_recording()

	def status(self) -> dict:
		ch_status = {ch: rec.status() for ch, rec in self._channels.items()}
		active = [ch for ch, st in ch_status.items() if st["recording"]]
		frames = sum(st["frames_written"] for st in ch_status.values())
		dropped = sum(st["dropped_frames"] for st in ch_status.values())
		duration = max((st["duration_seconds"] for st in ch_status.values()), default=0.0)
		return {
			"recording": len(active) > 0,
			"matchSynced": self._match_synced if len(active) > 0 else False,
			"label": self._active_label,
			"activeChannels": active,
			"framesWritten": frames,
			"droppedFrames": dropped,
			"durationSeconds": round(duration, 2),
			"channels": ch_status,
		}

	def list_recordings(self) -> List[dict]:
		if not self.recordings_dir.is_dir():
			return []
		items: List[dict] = []
		for p in sorted(self.recordings_dir.iterdir(), key=lambda f: f.stat().st_mtime, reverse=True):
			if not p.is_file() or p.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv"):
				continue
			st = p.stat()
			items.append(
				{
					"filename": p.name,
					"sizeMb": round(st.st_size / (1024 * 1024), 2),
					"modifiedAt": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
				}
			)
		return items

	def get_recording_path(self, filename: str) -> Path:
		if not filename or "/" in filename or "\\" in filename or ".." in filename:
			raise ValueError("Invalid recording filename")
		resolved = (self.recordings_dir / filename).resolve()
		if resolved.parent != self.recordings_dir or not resolved.is_file():
			raise FileNotFoundError(f"Recording not found: {filename}")
		return resolved

	def delete_recording(self, filename: str) -> None:
		path = self.get_recording_path(filename)
		# Refuse deleting a file currently open by an active channel writer
		for rec in self._channels.values():
			st = rec.status()
			if st["recording"] and st["file"] == path.name:
				raise RuntimeError("Cannot delete a file while recording is active")
		path.unlink()
