from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple
import numpy as np

from .detector import DetectionCandidate
from .models_schema import TableControlMode, TrackingSettings


@dataclass
class TrackResult:
	bbox: Tuple[int, int, int, int]  # x, y, w, h in crop coordinates
	conf: float
	source: str  # "ml" | "motion"


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
	ax1, ay1, ax2, ay2 = a
	bx1, by1, bx2, by2 = b
	ix1 = max(ax1, bx1)
	iy1 = max(ay1, by1)
	ix2 = min(ax2, bx2)
	iy2 = min(ay2, by2)
	if ix2 <= ix1 or iy2 <= iy1:
		return 0.0
	inter = (ix2 - ix1) * (iy2 - iy1)
	area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
	area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
	return inter / max(1.0, area_a + area_b - inter)


class MultiCandidateTrackAssociator:
	"""
	Associates multi-candidate detections to the active robot track using IoU + normalized
	distance gating. Prevents single-frame false-positive snaps by requiring `confirm_frames`
	consecutive observations when locking onto a new or distant target.
	"""

	def __init__(self, confirm_frames: int = 2, max_gate_ratio: float = 0.28):
		self.confirm_frames = max(1, int(confirm_frames))
		self.max_gate_ratio = float(max_gate_ratio)

		self._confirmed_box: Optional[Tuple[float, float, float, float]] = None  # cx, cy, w, h
		self._pending_box: Optional[Tuple[float, float, float, float]] = None  # x1, y1, x2, y2
		self._pending_streak: int = 0
		self._miss_streak: int = 0

	def reset(self) -> None:
		self._confirmed_box = None
		self._pending_box = None
		self._pending_streak = 0
		self._miss_streak = 0

	def update(
		self,
		candidates: Sequence[DetectionCandidate],
		frame_w: int,
		frame_h: int,
	) -> Optional[TrackResult]:
		fw = max(1, int(frame_w))
		fh = max(1, int(frame_h))
		diag = max(1.0, math.hypot(fw, fh))
		max_gate = diag * self.max_gate_ratio

		if not candidates:
			self._miss_streak += 1
			self._pending_streak = 0
			self._pending_box = None
			if self._miss_streak >= 3:
				self._confirmed_box = None
			return None

		self._miss_streak = 0

		# Cold start: require confirm_frames before establishing a brand-new track (unless confirm_frames == 1)
		if self._confirmed_box is None:
			top = candidates[0]
			top_xyxy = (top.x1, top.y1, top.x2, top.y2)
			if self.confirm_frames == 1:
				self._confirmed_box = (top.cx, top.cy, top.w, top.h)
				return self._emit(top.conf, top.source, fw, fh)

			if self._pending_box is not None:
				pcx = (self._pending_box[0] + self._pending_box[2]) * 0.5
				pcy = (self._pending_box[1] + self._pending_box[3]) * 0.5
				dist = math.hypot(top.cx - pcx, top.cy - pcy)
				iou = _bbox_iou(top_xyxy, self._pending_box)
				if iou > 0.10 or dist <= max_gate * 0.7:
					self._pending_streak += 1
				else:
					self._pending_streak = 1
			else:
				self._pending_streak = 1

			self._pending_box = top_xyxy
			if self._pending_streak >= self.confirm_frames:
				self._confirmed_box = (top.cx, top.cy, top.w, top.h)
				self._pending_box = None
				self._pending_streak = 0
				return self._emit(top.conf, top.source, fw, fh)
			return None

		# Active track exists: score candidates by IoU + distance + ML confidence
		scx, scy, sw, sh = self._confirmed_box
		cur_xyxy = (scx - sw * 0.5, scy - sh * 0.5, scx + sw * 0.5, scy + sh * 0.5)

		best_near: Optional[DetectionCandidate] = None
		best_near_score = -1.0
		for cand in candidates:
			c_xyxy = (cand.x1, cand.y1, cand.x2, cand.y2)
			iou = _bbox_iou(cur_xyxy, c_xyxy)
			dist = math.hypot(cand.cx - scx, cand.cy - scy)
			if iou >= 0.08 or dist <= max_gate:
				dist_bonus = max(0.0, 1.0 - dist / max(1.0, max_gate))
				assoc_score = cand.conf + iou * 0.65 + dist_bonus * 0.45
				if assoc_score > best_near_score:
					best_near_score = assoc_score
					best_near = cand

		if best_near is not None:
			self._pending_box = None
			self._pending_streak = 0
			jump = math.hypot(best_near.cx - scx, best_near.cy - scy)
			if jump > 2.0:
				scx += (best_near.cx - scx) * 0.72
				scy += (best_near.cy - scy) * 0.72
			sw += (best_near.w - sw) * 0.38
			sh += (best_near.h - sh) * 0.38
			self._confirmed_box = (scx, scy, sw, sh)
			return self._emit(best_near.conf, best_near.source, fw, fh)

		# No candidate near current track -> tentative confirmation for distant target
		top = candidates[0]
		top_xyxy = (top.x1, top.y1, top.x2, top.y2)
		if self._pending_box is not None:
			pcx = (self._pending_box[0] + self._pending_box[2]) * 0.5
			pcy = (self._pending_box[1] + self._pending_box[3]) * 0.5
			dist = math.hypot(top.cx - pcx, top.cy - pcy)
			iou = _bbox_iou(top_xyxy, self._pending_box)
			if iou > 0.10 or dist <= max_gate * 0.7:
				self._pending_streak += 1
			else:
				self._pending_streak = 1
		else:
			self._pending_streak = 1

		self._pending_box = top_xyxy
		if self._pending_streak >= self.confirm_frames:
			self._confirmed_box = (top.cx, top.cy, top.w, top.h)
			self._pending_box = None
			self._pending_streak = 0
			return self._emit(top.conf, top.source, fw, fh)

		return None

	def _emit(self, conf: float, source: str, fw: int, fh: int) -> TrackResult:
		assert self._confirmed_box is not None
		scx, scy, sw, sh = self._confirmed_box
		bx = max(0, min(fw - 8, int(round(scx - sw * 0.5))))
		by = max(0, min(fh - 8, int(round(scy - sh * 0.5))))
		bw = max(8, min(fw - bx, int(round(sw))))
		bh = max(8, min(fh - by, int(round(sh))))
		return TrackResult(bbox=(bx, by, bw, bh), conf=conf, source=source)


@dataclass
class CameraState:
	cam_x: float
	cam_y: float
	win_w: float
	win_h: float
	pred_x: float
	pred_y: float
	vx: float
	vy: float
	mode: str  # "idle" | "tracking" | "holding" | "full" | "focus"
	is_animating: bool


class PredictiveCameraTracker:
	"""
	2D constant-velocity Kalman filter + bounded velocity look-ahead + adaptive zoom
	with hysteresis + live operator mode control ("auto" | "full" | "focus").
	"""

	def __init__(
		self,
		hold_sec: float = 15.0,
		lead_sec: float = 0.28,
		max_lead_ratio: float = 0.18,
		min_speed_ratio: float = 0.05,
		vel_damp_rate: float = 6.0,
		zoom_w_ratio: float = 0.64,
		zoom_aspect: float = 1.08,
		zoom_h_max_ratio: float = 0.68,
		adaptive_zoom: bool = True,
		smoothness: float = 1.0,
		preserve_frame_aspect: bool = False,
	):
		self.hold_sec = float(hold_sec)
		self.lead_sec = float(lead_sec)
		self.max_lead_ratio = float(max_lead_ratio)
		self.min_speed_ratio = float(min_speed_ratio)
		self.vel_damp_rate = float(vel_damp_rate)
		self.zoom_w_ratio = float(zoom_w_ratio)
		self.zoom_aspect = float(zoom_aspect)
		self.zoom_h_max_ratio = float(zoom_h_max_ratio)
		self.adaptive_zoom = bool(adaptive_zoom)
		self.smoothness = float(smoothness)
		self.preserve_frame_aspect = bool(preserve_frame_aspect)

		self.control_mode: str = "auto"  # "auto" | "full" | "focus"
		self.focus_norm: Tuple[float, float] = (0.5, 0.5)

		self._x: Optional[np.ndarray] = None
		self._P: Optional[np.ndarray] = None

		self._last_det_time: Optional[float] = None
		self._last_bbox_wh: Optional[Tuple[float, float]] = None
		self._adaptive_scale_latched: float = 1.0

		self._anchor_tx: Optional[float] = None
		self._anchor_ty: Optional[float] = None
		self._smooth_tx: Optional[float] = None
		self._smooth_ty: Optional[float] = None
		self._cam_x: Optional[float] = None
		self._cam_y: Optional[float] = None
		self._cur_win_w: Optional[float] = None
		self._cur_win_h: Optional[float] = None
		self._frame_w: int = 0
		self._frame_h: int = 0

	def apply_settings(self, cfg: TrackingSettings) -> None:
		"""Apply live tuning settings without resetting the Kalman filter."""
		self.hold_sec = float(cfg.hold_sec)
		self.lead_sec = float(cfg.lead_sec)
		self.zoom_w_ratio = float(cfg.zoom_level)
		self.adaptive_zoom = bool(cfg.adaptive_zoom)
		self.smoothness = max(0.2, min(3.0, float(cfg.smoothness)))

	def set_control_mode(self, mode_cfg: TableControlMode) -> None:
		self.control_mode = mode_cfg.mode
		if mode_cfg.focus_point is not None:
			self.focus_norm = (float(mode_cfg.focus_point.x), float(mode_cfg.focus_point.y))

	def reset(self, frame_w: Optional[int] = None, frame_h: Optional[int] = None) -> None:
		self._x = None
		self._P = None
		self._last_det_time = None
		self._last_bbox_wh = None
		self._adaptive_scale_latched = 1.0
		if frame_w is not None and frame_h is not None and frame_w > 0 and frame_h > 0:
			self._frame_w = int(frame_w)
			self._frame_h = int(frame_h)
			cx = frame_w * 0.5
			cy = frame_h * 0.5
			self._anchor_tx = cx
			self._anchor_ty = cy
			self._smooth_tx = cx
			self._smooth_ty = cy
			self._cam_x = cx
			self._cam_y = cy
			self._cur_win_w = float(frame_w)
			self._cur_win_h = float(frame_h)
		else:
			self._anchor_tx = None
			self._anchor_ty = None
			self._smooth_tx = None
			self._smooth_ty = None
			self._cam_x = None
			self._cam_y = None
			self._cur_win_w = None
			self._cur_win_h = None

	def _ensure_initialized(self, frame_w: int, frame_h: int) -> None:
		if self._cam_x is None or self._cur_win_w is None or self._frame_w != frame_w or self._frame_h != frame_h:
			if self._cam_x is None or self._frame_w == 0 or self._frame_h == 0:
				self.reset(frame_w, frame_h)
			else:
				sx = frame_w / float(max(1, self._frame_w))
				sy = frame_h / float(max(1, self._frame_h))
				self._frame_w = frame_w
				self._frame_h = frame_h
				self._cam_x *= sx
				self._cam_y *= sy
				self._smooth_tx *= sx
				self._smooth_ty *= sy
				self._anchor_tx *= sx
				self._anchor_ty *= sy
				self._cur_win_w *= sx
				self._cur_win_h *= sy
				if self._x is not None:
					self._x[0] *= sx
					self._x[1] *= sy
					self._x[2] *= sx
					self._x[3] *= sy

	def _compute_target_zoom(self, frame_w: int, frame_h: int) -> Tuple[float, float]:
		effective_ratio = self.zoom_w_ratio
		if self.adaptive_zoom and self._last_bbox_wh is not None:
			bw, bh = self._last_bbox_wh
			# Ideal frame width around robot is ~2.6x robot width, clamped smoothly around base zoom_w_ratio
			desired_ratio = max(0.32, min(0.92, max(bw * 2.6 / float(max(1, frame_w)), bh * 2.3 / float(max(1, frame_h)))))
			desired_scale = desired_ratio / max(0.25, self.zoom_w_ratio)
			desired_scale = max(0.75, min(1.35, desired_scale))
			# Hysteresis band +-6% prevents zoom breathing
			if abs(desired_scale - self._adaptive_scale_latched) > 0.06:
				self._adaptive_scale_latched += (desired_scale - self._adaptive_scale_latched) * 0.45
			effective_ratio = max(0.28, min(0.98, self.zoom_w_ratio * self._adaptive_scale_latched))

		target_win_w = float(max(64.0, min(float(frame_w), frame_w * effective_ratio)))
		if self.preserve_frame_aspect:
			aspect = frame_h / float(max(1, frame_w))
			target_win_h = float(max(64.0, min(float(frame_h), target_win_w * aspect)))
		else:
			desired_h = min(frame_h * max(self.zoom_h_max_ratio, effective_ratio), target_win_w * self.zoom_aspect)
			target_win_h = float(max(64.0, min(float(frame_h), desired_h)))
		return target_win_w, target_win_h

	def _kalman_predict(self, dt: float, frame_w: int, frame_h: int, damp_velocity: bool) -> None:
		if self._x is None or self._P is None:
			return
		d = math.exp(-self.vel_damp_rate * dt) if damp_velocity else 1.0
		F = np.array(
			[
				[1.0, 0.0, dt, 0.0],
				[0.0, 1.0, 0.0, dt],
				[0.0, 0.0, d, 0.0],
				[0.0, 0.0, 0.0, d],
			],
			dtype=np.float64,
		)
		sigma_a = max(40.0, 1.15 * max(frame_w, frame_h))
		q = sigma_a * sigma_a
		dt2 = dt * dt
		dt3 = dt2 * dt * 0.5
		dt4 = dt2 * dt2 * 0.25
		Q = q * np.array(
			[
				[dt4, 0.0, dt3, 0.0],
				[0.0, dt4, 0.0, dt3],
				[dt3, 0.0, dt2, 0.0],
				[0.0, dt3, 0.0, dt2],
			],
			dtype=np.float64,
		)
		self._x = F @ self._x
		self._x[0] = float(max(0.0, min(float(frame_w), self._x[0])))
		self._x[1] = float(max(0.0, min(float(frame_h), self._x[1])))
		self._P = F @ self._P @ F.T + Q

	def observe(
		self,
		cx: float,
		cy: float,
		frame_w: int,
		frame_h: int,
		now: float,
		bbox_wh: Optional[Tuple[float, float]] = None,
	) -> None:
		"""Feed a new robot center (and optional bbox size) into the Kalman filter."""
		self._ensure_initialized(frame_w, frame_h)
		if bbox_wh is not None:
			self._last_bbox_wh = (float(bbox_wh[0]), float(bbox_wh[1]))

		raw_tx = float(max(0.0, min(float(frame_w), cx)))
		raw_ty = float(max(0.0, min(float(frame_h), cy)))

		deadzone_px = max(4.0, min(frame_w, frame_h) * 0.012)
		if self._anchor_tx is None or math.hypot(raw_tx - self._anchor_tx, raw_ty - self._anchor_ty) > deadzone_px:
			self._anchor_tx, self._anchor_ty = raw_tx, raw_ty

		meas_x, meas_y = float(self._anchor_tx), float(self._anchor_ty)

		if self._x is None or self._P is None:
			self._x = np.array([meas_x, meas_y, 0.0, 0.0], dtype=np.float64)
			self._P = np.diag([100.0, 100.0, 1600.0, 1600.0]).astype(np.float64)
			self._last_det_time = float(now)
			return

		jump = math.hypot(meas_x - float(self._x[0]), meas_y - float(self._x[1]))
		if jump > max(frame_w, frame_h) * 0.35:
			self._x = np.array([meas_x, meas_y, 0.0, 0.0], dtype=np.float64)
			self._P = np.diag([100.0, 100.0, 1600.0, 1600.0]).astype(np.float64)
			self._last_det_time = float(now)
			return

		H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
		sigma_r = max(4.0, min(frame_w, frame_h) * 0.012)
		R = np.diag([sigma_r * sigma_r, sigma_r * sigma_r]).astype(np.float64)
		z = np.array([meas_x, meas_y], dtype=np.float64)

		y_res = z - (H @ self._x)
		S = H @ self._P @ H.T + R
		K = self._P @ H.T @ np.linalg.inv(S)
		self._x = self._x + (K @ y_res)
		I = np.eye(4, dtype=np.float64)
		self._P = (I - K @ H) @ self._P

		max_v = max(frame_w, frame_h) * 2.5
		speed = math.hypot(float(self._x[2]), float(self._x[3]))
		if speed > max_v > 0.0:
			scale = max_v / speed
			self._x[2] *= scale
			self._x[3] *= scale

		self._last_det_time = float(now)

	def step(self, frame_w: int, frame_h: int, dt: float, now: float) -> CameraState:
		self._ensure_initialized(frame_w, frame_h)
		dt = max(0.001, min(0.1, float(dt)))

		if self.control_mode == "full":
			mode = "full"
			target_tx = frame_w * 0.5
			target_ty = frame_h * 0.5
			pred_x, pred_y = target_tx, target_ty
			vx, vy = 0.0, 0.0
			target_win_w, target_win_h = float(frame_w), float(frame_h)
		elif self.control_mode == "focus":
			mode = "focus"
			target_tx = max(0.0, min(float(frame_w), self.focus_norm[0] * frame_w))
			target_ty = max(0.0, min(float(frame_h), self.focus_norm[1] * frame_h))
			pred_x, pred_y = target_tx, target_ty
			vx, vy = 0.0, 0.0
			target_win_w = float(max(64.0, min(float(frame_w), frame_w * self.zoom_w_ratio)))
			desired_h = min(frame_h * max(self.zoom_h_max_ratio, self.zoom_w_ratio), target_win_w * self.zoom_aspect)
			target_win_h = float(max(64.0, min(float(frame_h), desired_h)))
		else:
			age = (now - self._last_det_time) if self._last_det_time is not None else float("inf")
			has_lock = self._x is not None and age <= self.hold_sec
			if has_lock:
				is_actively_detected = age <= 0.35
				self._kalman_predict(dt, frame_w, frame_h, damp_velocity=not is_actively_detected)
				kf_x = float(self._x[0])
				kf_y = float(self._x[1])
				vx = float(self._x[2])
				vy = float(self._x[3])

				target_win_w, target_win_h = self._compute_target_zoom(frame_w, frame_h)

				speed = math.hypot(vx, vy)
				min_speed = max(frame_w, frame_h) * self.min_speed_ratio
				if is_actively_detected and speed > min_speed and self.lead_sec > 0.0:
					ramp = min(1.0, (speed - min_speed) / max(1.0, min_speed))
					lead_x = vx * self.lead_sec * ramp
					lead_y = vy * self.lead_sec * ramp
					max_lead = min(target_win_w, target_win_h) * self.max_lead_ratio
					lead_mag = math.hypot(lead_x, lead_y)
					if lead_mag > max_lead > 0.0:
						scale = max_lead / lead_mag
						lead_x *= scale
						lead_y *= scale
					mode = "tracking"
				else:
					lead_x = 0.0
					lead_y = 0.0
					mode = "tracking" if is_actively_detected else "holding"

				pred_x = float(max(0.0, min(float(frame_w), kf_x + lead_x)))
				pred_y = float(max(0.0, min(float(frame_h), kf_y + lead_y)))
				target_tx, target_ty = pred_x, pred_y
			else:
				if self._x is not None and age > self.hold_sec:
					self._x = None
					self._P = None
				mode = "idle"
				target_tx = frame_w * 0.5
				target_ty = frame_h * 0.5
				pred_x, pred_y = target_tx, target_ty
				vx, vy = 0.0, 0.0
				target_win_w = float(frame_w)
				target_win_h = float(frame_h)

		# Stage 1 & Stage 2 smoothing scaled by `smoothness` (higher smoothness -> slower, silkier pan)
		speed_mult = 1.0 / max(0.25, self.smoothness)
		t_alpha = 1.0 - math.exp(-(10.0 * speed_mult) * dt)
		self._smooth_tx += (target_tx - self._smooth_tx) * t_alpha
		self._smooth_ty += (target_ty - self._smooth_ty) * t_alpha

		pan_alpha = 1.0 - math.exp(-(6.5 * speed_mult) * dt)
		zoom_alpha = 1.0 - math.exp(-(4.5 * speed_mult) * dt)
		self._cam_x += (self._smooth_tx - self._cam_x) * pan_alpha
		self._cam_y += (self._smooth_ty - self._cam_y) * pan_alpha
		self._cur_win_w += (target_win_w - self._cur_win_w) * zoom_alpha
		self._cur_win_h += (target_win_h - self._cur_win_h) * zoom_alpha

		is_animating = (
			abs(self._smooth_tx - self._cam_x) > 0.4
			or abs(self._smooth_ty - self._cam_y) > 0.4
			or abs(target_win_w - self._cur_win_w) > 0.6
			or abs(target_win_h - self._cur_win_h) > 0.6
		)

		return CameraState(
			cam_x=self._cam_x,
			cam_y=self._cam_y,
			win_w=self._cur_win_w,
			win_h=self._cur_win_h,
			pred_x=pred_x,
			pred_y=pred_y,
			vx=vx,
			vy=vy,
			mode=mode,
			is_animating=is_animating,
		)
