from __future__ import annotations

import asyncio
import threading
from typing import Callable, Optional, Set, Tuple
from fastapi.responses import StreamingResponse


class AsyncFrameBroadcaster:
	"""
	Event-driven MJPEG frame broadcaster with zero busy-polling.
	Sync producer threads call `publish(jpeg_bytes)`, waking all subscribed
	async stream generators immediately via `loop.call_soon_threadsafe(event.set)`.
	"""

	def __init__(self, name: str = "stream", on_viewer_change: Optional[Callable[[int], None]] = None):
		self.name = name
		self._on_viewer_change = on_viewer_change
		self._lock = threading.Lock()
		self._latest_jpeg: Optional[bytes] = None
		self._frame_id: int = 0
		self._running: bool = True
		self._viewers: int = 0
		self._subscribers: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()

	@property
	def viewer_count(self) -> int:
		with self._lock:
			return self._viewers

	@property
	def running(self) -> bool:
		with self._lock:
			return self._running

	def publish(self, jpeg_bytes: bytes) -> None:
		if not jpeg_bytes:
			return
		with self._lock:
			self._latest_jpeg = jpeg_bytes
			self._frame_id += 1
			subs = list(self._subscribers)

		for loop, ev in subs:
			if not loop.is_closed():
				try:
					loop.call_soon_threadsafe(ev.set)
				except RuntimeError:
					pass

	def get_latest(self) -> Tuple[int, Optional[bytes]]:
		with self._lock:
			return self._frame_id, self._latest_jpeg

	def subscribe(self) -> Tuple[asyncio.AbstractEventLoop, asyncio.Event]:
		loop = asyncio.get_running_loop()
		ev = asyncio.Event()
		with self._lock:
			self._subscribers.add((loop, ev))
			self._viewers += 1
			if self._latest_jpeg is not None:
				ev.set()
		if self._on_viewer_change is not None:
			self._on_viewer_change(1)
		return loop, ev

	def unsubscribe(self, sub: Tuple[asyncio.AbstractEventLoop, asyncio.Event]) -> None:
		with self._lock:
			self._subscribers.discard(sub)
			self._viewers = max(0, self._viewers - 1)
		if self._on_viewer_change is not None:
			self._on_viewer_change(-1)

	def start(self) -> None:
		with self._lock:
			self._running = True

	def stop(self) -> None:
		with self._lock:
			self._running = False
			subs = list(self._subscribers)
		for loop, ev in subs:
			if not loop.is_closed():
				try:
					loop.call_soon_threadsafe(ev.set)
				except RuntimeError:
					pass


def mjpeg_stream(broadcaster: AsyncFrameBroadcaster) -> StreamingResponse:
	broadcaster.start()

	async def gen():
		sub = broadcaster.subscribe()
		_, ev = sub
		last_sent_id = -1
		try:
			while broadcaster.running:
				fid, jpeg_bytes = broadcaster.get_latest()
				if jpeg_bytes is not None and fid != last_sent_id:
					last_sent_id = fid
					yield (
						b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
						+ jpeg_bytes
						+ b"\r\n"
					)
				ev.clear()
				# Re-check immediately after clearing so no frame published between get_latest & clear is missed
				fid_after, _ = broadcaster.get_latest()
				if fid_after != last_sent_id:
					continue
				try:
					await asyncio.wait_for(ev.wait(), timeout=2.0)
				except asyncio.TimeoutError:
					continue
		finally:
			broadcaster.unsubscribe(sub)

	return StreamingResponse(
		gen(),
		media_type="multipart/x-mixed-replace; boundary=frame",
		headers={
			"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
			"Pragma": "no-cache",
			"Connection": "keep-alive",
			"X-Accel-Buffering": "no",
		},
	)
