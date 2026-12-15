from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np

from .geometry import is_bbox_in_effective_mask
from .inference import DetectionBox

DETECTION_WIDTH = 180
DETECTION_HEIGHT = 320
MIN_MOTION_PIXELS = 42
MIN_AREA_RATIO = 0.0012
MAX_AREA_RATIO = 0.65
MAX_BBOX_W_RATIO = 0.85
MAX_BBOX_H_RATIO = 0.85


@dataclass(frozen=True)
class DetectionCandidate:
	x1: float
	y1: float
	x2: float
	y2: float
	conf: float
	source: str  # "ml" | "motion"

	@property
	def cx(self) -> float:
		return (self.x1 + self.x2) * 0.5

	@property
	def cy(self) -> float:
		return (self.y1 + self.y2) * 0.5

	@property
	def w(self) -> float:
		return max(1.0, self.x2 - self.x1)

	@property
	def h(self) -> float:
		return max(1.0, self.y2 - self.y1)


def is_human_hand_or_arm(
	frame: np.ndarray,
	bbox_xyxy: Tuple[float, float, float, float],
	effective_mask: Optional[np.ndarray] = None,
	eroded_mask: Optional[np.ndarray] = None,
) -> bool:
	"""
	Rejects human hands, fingers, and arms using interior YCrCb + HSV flesh masks
	(capping Y <= 165 so printed peach mat artwork does not trigger skin masks).
	Border proximity is determined from `eroded_mask` (polygon perimeter & exclusion edges)
	with zero hardcoded rig coordinates and zero small-robot or color bias.
	"""
	if frame is None or frame.size == 0:
		return False

	fh, fw = frame.shape[:2]
	if fh <= 0 or fw <= 0:
		return False

	x1 = max(0, min(fw - 1, int(round(bbox_xyxy[0]))))
	y1 = max(0, min(fh - 1, int(round(bbox_xyxy[1]))))
	x2 = max(x1 + 1, min(fw, int(round(bbox_xyxy[2]))))
	y2 = max(y1 + 1, min(fh, int(round(bbox_xyxy[3]))))

	crop = frame[y1:y2, x1:x2]
	area = float((x2 - x1) * (y2 - y1))
	if area <= 0.0 or crop.size == 0:
		return False

	ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
	hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
	skin_mask = cv2.bitwise_and(
		cv2.inRange(ycrcb, (40, 133, 77), (165, 177, 127)),
		cv2.inRange(hsv, (0, 25, 50), (22, 180, 255)),
	)
	true_skin_mask = cv2.bitwise_and(
		cv2.inRange(ycrcb, (40, 138, 77), (165, 177, 127)),
		cv2.inRange(hsv, (0, 30, 50), (17, 180, 255)),
	)
	skin_ratio = cv2.countNonZero(skin_mask) / area
	true_skin_ratio = cv2.countNonZero(true_skin_mask) / area

	# Determine if candidate touches the perimeter band of the table polygon or exclusion edge
	if eroded_mask is not None and eroded_mask.shape[:2] == (fh, fw):
		interior_px = cv2.countNonZero(eroded_mask[y1:y2, x1:x2])
		if effective_mask is not None and effective_mask.shape[:2] == (fh, fw):
			eff_px = max(1, cv2.countNonZero(effective_mask[y1:y2, x1:x2]))
			near_border = (interior_px / float(eff_px)) < 0.72
		else:
			near_border = (interior_px / area) < 0.72
	else:
		near_border = (
			x1 < fw * 0.04
			or x2 > fw * 0.96
			or y1 < fh * 0.04
			or y2 > fh * 0.96
		)

	if true_skin_ratio > 0.20 or skin_ratio > 0.28:
		return True
	if near_border and (true_skin_ratio > 0.14 or skin_ratio > 0.20):
		return True
	return False


class AutoEnhancer:
	"""
	Real-time automatic brightness, contrast, and gray-world white-balance normalizer
	using a 1x256x3 LUT, sampled strictly inside the effective table polygon mask.
	"""

	def __init__(self, target_luma: float = 132.0, enabled: bool = True):
		self.target_luma = float(target_luma)
		self.enabled = bool(enabled)
		self._initialized = False
		self._mean_b = 128.0
		self._mean_g = 128.0
		self._mean_r = 128.0
		self._mean_luma = 128.0
		self._p_low = 8.0
		self._p_high = 245.0
		self._lut = np.arange(256, dtype=np.uint8).reshape(1, 256, 1).repeat(3, axis=2)

	def set_enabled(self, enabled: bool) -> None:
		self.enabled = bool(enabled)

	def update_from_sample(self, sample_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> None:
		if not self.enabled or sample_bgr is None or sample_bgr.size == 0:
			return

		sub = sample_bgr[::4, ::4]
		b = sub[:, :, 0].astype(np.float32)
		g = sub[:, :, 1].astype(np.float32)
		r = sub[:, :, 2].astype(np.float32)
		luma = 0.114 * b + 0.587 * g + 0.299 * r

		if mask is not None and mask.shape[:2] == sample_bgr.shape[:2]:
			sub_mask = mask[::4, ::4] > 0
			valid_idx = sub_mask & (luma > 10.0)
			if int(np.count_nonzero(valid_idx)) < 32:
				valid_idx = sub_mask
			if int(np.count_nonzero(valid_idx)) < 16:
				valid_idx = luma > 10.0
		else:
			valid_idx = luma > 10.0

		if int(np.count_nonzero(valid_idx)) < 16:
			valid_luma = luma.reshape(-1)
			valid_b = b.reshape(-1)
			valid_g = g.reshape(-1)
			valid_r = r.reshape(-1)
		else:
			valid_luma = luma[valid_idx]
			valid_b = b[valid_idx]
			valid_g = g[valid_idx]
			valid_r = r[valid_idx]

		cur_luma = float(np.mean(valid_luma))
		cur_low = float(np.percentile(valid_luma, 3))
		cur_high = float(np.percentile(valid_luma, 98))
		cur_b = max(24.0, float(np.mean(valid_b)))
		cur_g = max(24.0, float(np.mean(valid_g)))
		cur_r = max(24.0, float(np.mean(valid_r)))

		if not self._initialized:
			self._initialized = True
			self._mean_luma = cur_luma
			self._p_low = cur_low
			self._p_high = cur_high
			self._mean_b = cur_b
			self._mean_g = cur_g
			self._mean_r = cur_r
		else:
			a = 0.08
			self._mean_luma += (cur_luma - self._mean_luma) * a
			self._p_low += (cur_low - self._p_low) * a
			self._p_high += (cur_high - self._p_high) * a
			self._mean_b += (cur_b - self._mean_b) * a
			self._mean_g += (cur_g - self._mean_g) * a
			self._mean_r += (cur_r - self._mean_r) * a

		lo = max(0.0, min(42.0, self._p_low * 0.65))
		hi = min(255.0, max(lo + 145.0, self._p_high))
		x = np.arange(256, dtype=np.float32)
		norm = np.clip((x - lo) / max(1.0, hi - lo), 0.0, 1.0)

		mid = max(28.0, min(225.0, (self._mean_luma - lo) / max(1.0, hi - lo) * 255.0))
		gamma = math.log(max(0.15, min(0.85, self.target_luma / 255.0))) / math.log(mid / 255.0)
		gamma = max(0.68, min(1.42, gamma))
		curved = np.power(norm, gamma) * 255.0

		avg_rgb = (self._mean_b + self._mean_g + self._mean_r) / 3.0
		gain_b = max(0.91, min(1.09, avg_rgb / self._mean_b))
		gain_g = max(0.93, min(1.07, avg_rgb / self._mean_g))
		gain_r = max(0.91, min(1.09, avg_rgb / self._mean_r))

		lut = np.empty((1, 256, 3), dtype=np.uint8)
		lut[0, :, 0] = np.clip(curved * gain_b, 0.0, 255.0).astype(np.uint8)
		lut[0, :, 1] = np.clip(curved * gain_g, 0.0, 255.0).astype(np.uint8)
		lut[0, :, 2] = np.clip(curved * gain_r, 0.0, 255.0).astype(np.uint8)
		self._lut = lut

	def apply(self, img: np.ndarray) -> np.ndarray:
		if not self.enabled or not self._initialized or img is None:
			return img
		return cv2.LUT(img, self._lut)


class PolygonHybridDetector:
	"""
	Polygon-masked ML candidate filter + multi-horizon motion fallback for one FLL table.
	Operates strictly inside `(table_polygon - exclusions)` so neighboring tables,
	excluded referee/bin regions, and outside-table spectators never trigger tracking.
	"""

	def __init__(self) -> None:
		self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
		self.kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
		self.history: deque[np.ndarray] = deque(maxlen=5)
		self.bg_float: Optional[np.ndarray] = None

	def reset(self) -> None:
		self.history.clear()
		self.bg_float = None

	def filter_ml_candidates(
		self,
		table_frame: np.ndarray,
		ml_boxes: Sequence[DetectionBox],
		effective_mask: Optional[np.ndarray] = None,
		eroded_mask: Optional[np.ndarray] = None,
		motion_mask: Optional[np.ndarray] = None,
	) -> List[DetectionCandidate]:
		"""Filter ML detections strictly by polygon mask, area bounds, and hand/arm rejection."""
		if not ml_boxes or table_frame is None or table_frame.size == 0:
			return []

		orig_h, orig_w = table_frame.shape[:2]
		frame_area = float(max(1, orig_w * orig_h))
		if effective_mask is not None and effective_mask.shape[:2] == (orig_h, orig_w):
			eff_area = float(max(1, cv2.countNonZero(effective_mask)))
		else:
			eff_area = frame_area

		min_motion_px = max(12, int(MIN_MOTION_PIXELS * 0.35))
		valid: List[DetectionCandidate] = []

		for x1, y1, x2, y2, conf in ml_boxes:
			ix1 = max(0, min(orig_w - 1, int(round(x1))))
			iy1 = max(0, min(orig_h - 1, int(round(y1))))
			ix2 = max(ix1 + 1, min(orig_w, int(round(x2))))
			iy2 = max(iy1 + 1, min(orig_h, int(round(y2))))
			area = float((ix2 - ix1) * (iy2 - iy1))
			area_ratio = area / eff_area
			if area_ratio < MIN_AREA_RATIO or area_ratio > MAX_AREA_RATIO:
				continue

			if effective_mask is not None and effective_mask.shape[:2] == (orig_h, orig_w):
				if not is_bbox_in_effective_mask((ix1, iy1, ix2, iy2), effective_mask, min_overlap=0.25):
					continue

			if is_human_hand_or_arm(table_frame, (ix1, iy1, ix2, iy2), effective_mask=effective_mask, eroded_mask=eroded_mask):
				continue

			score = float(conf)
			if motion_mask is not None:
				mx1 = max(0, int(ix1 * DETECTION_WIDTH / float(orig_w)) - 2)
				my1 = max(0, int(iy1 * DETECTION_HEIGHT / float(orig_h)) - 2)
				mx2 = min(DETECTION_WIDTH, int(ix2 * DETECTION_WIDTH / float(orig_w)) + 2)
				my2 = min(DETECTION_HEIGHT, int(iy2 * DETECTION_HEIGHT / float(orig_h)) + 2)
				if mx2 > mx1 and my2 > my1:
					if int(cv2.countNonZero(motion_mask[my1:my2, mx1:mx2])) >= min_motion_px:
						score = min(1.0, score * 1.12)

			valid.append(
				DetectionCandidate(
					x1=float(ix1),
					y1=float(iy1),
					x2=float(ix2),
					y2=float(iy2),
					conf=score,
					source="ml",
				)
			)

		valid.sort(key=lambda c: c.conf, reverse=True)
		return valid

	def _compute_motion_mask(
		self,
		table_frame: np.ndarray,
		effective_mask: Optional[np.ndarray],
	) -> Tuple[np.ndarray, bool, bool]:
		small = cv2.resize(table_frame, (DETECTION_WIDTH, DETECTION_HEIGHT), interpolation=cv2.INTER_AREA)
		blur = cv2.GaussianBlur(small, (5, 5), 0)

		if effective_mask is not None and effective_mask.size > 0:
			det_mask = cv2.resize(effective_mask, (DETECTION_WIDTH, DETECTION_HEIGHT), interpolation=cv2.INTER_NEAREST)
			active_area = float(max(1, cv2.countNonZero(det_mask)))
		else:
			det_mask = None
			active_area = float(DETECTION_WIDTH * DETECTION_HEIGHT)

		if not self.history or self.bg_float is None:
			self.history.append(blur)
			self.bg_float = blur.astype(np.float32)
			return np.zeros((DETECTION_HEIGHT, DETECTION_WIDTH), dtype=np.uint8), True, True

		prev_1 = self.history[-1]
		prev_2 = self.history[-2] if len(self.history) >= 2 else self.history[-1]
		prev_long = self.history[0]
		self.history.append(blur)

		d1 = np.max(cv2.absdiff(blur, prev_1), axis=2)
		d2 = np.max(cv2.absdiff(blur, prev_2), axis=2)
		diff_short = np.maximum(d1, (d2 * 0.75).astype(np.uint8))
		diff_long = np.max(cv2.absdiff(blur, prev_long), axis=2)

		bg_u8 = cv2.convertScaleAbs(self.bg_float)
		diff_bg = np.max(cv2.absdiff(blur, bg_u8), axis=2)

		base_s = float(cv2.mean(d1, mask=det_mask)[0])
		base_l = float(cv2.mean(diff_long, mask=det_mask)[0])
		th_1 = max(14, min(36, int(round(base_s * 2.2 + 11.0))))
		th_short = max(15, min(38, int(round(base_s * 2.2 + 12.0))))
		th_long = max(16, min(42, int(round(base_l * 2.2 + 13.0))))

		_, mask_1 = cv2.threshold(d1, th_1, 255, cv2.THRESH_BINARY)
		_, mask_s = cv2.threshold(diff_short, th_short, 255, cv2.THRESH_BINARY)
		_, mask_l = cv2.threshold(np.maximum(diff_long, diff_bg), th_long, 255, cv2.THRESH_BINARY)

		mask_1 = cv2.morphologyEx(mask_1, cv2.MORPH_OPEN, self.kernel_open)
		mask_s = cv2.morphologyEx(mask_s, cv2.MORPH_OPEN, self.kernel_open)
		mask_l = cv2.morphologyEx(mask_l, cv2.MORPH_OPEN, self.kernel_open)

		motion_mask = cv2.bitwise_and(mask_s, mask_l)
		if det_mask is not None:
			mask_1 = cv2.bitwise_and(mask_1, det_mask)
			motion_mask = cv2.bitwise_and(motion_mask, det_mask)

		live_step_px = cv2.countNonZero(mask_1)
		motion_px = cv2.countNonZero(motion_mask)
		low_motion = (
			live_step_px < (MIN_MOTION_PIXELS // 2)
			or motion_px < MIN_MOTION_PIXELS
			or motion_px > active_area * 0.70
		)
		if low_motion:
			if motion_px > active_area * 0.70:
				self.bg_float = blur.astype(np.float32)
			else:
				cv2.accumulateWeighted(blur, self.bg_float, 0.25)
		else:
			static_mask = cv2.bitwise_not(cv2.dilate(mask_s, self.kernel_open))
			cv2.accumulateWeighted(blur, self.bg_float, 0.12, mask=static_mask)

		return motion_mask, low_motion, False

	def detect_candidates(
		self,
		table_frame: np.ndarray,
		ml_boxes: Sequence[DetectionBox] = (),
		effective_mask: Optional[np.ndarray] = None,
		eroded_mask: Optional[np.ndarray] = None,
	) -> List[DetectionCandidate]:
		"""
		Return ranked valid robot candidates (preferring ML detections inside the polygon,
		falling back to polygon-masked multi-horizon motion contours).
		"""
		if table_frame is None or table_frame.size == 0:
			return []
		orig_h, orig_w = table_frame.shape[:2]
		if orig_h < 16 or orig_w < 16:
			return []

		motion_mask, low_motion, first_frame = self._compute_motion_mask(table_frame, effective_mask)
		active_motion = None if first_frame else motion_mask

		if ml_boxes:
			ml_cands = self.filter_ml_candidates(
				table_frame,
				ml_boxes,
				effective_mask=effective_mask,
				eroded_mask=eroded_mask,
				motion_mask=active_motion,
			)
			if ml_cands:
				return ml_cands

		if first_frame or low_motion:
			return []

		if effective_mask is not None and effective_mask.shape[:2] == (orig_h, orig_w):
			eff_area_det = max(
				1.0,
				float(cv2.countNonZero(cv2.resize(effective_mask, (DETECTION_WIDTH, DETECTION_HEIGHT), interpolation=cv2.INTER_NEAREST))),
			)
		else:
			eff_area_det = float(DETECTION_WIDTH * DETECTION_HEIGHT)

		min_contour_motion = max(16, int(MIN_MOTION_PIXELS * 0.45))
		closed = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, self.kernel_close)
		contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

		scale_x = orig_w / float(DETECTION_WIDTH)
		scale_y = orig_h / float(DETECTION_HEIGHT)
		motion_cands: List[DetectionCandidate] = []

		for c in contours:
			area = cv2.contourArea(c)
			if area < eff_area_det * MIN_AREA_RATIO or area > eff_area_det * MAX_AREA_RATIO:
				continue
			bx, by, bw, bh = cv2.boundingRect(c)
			if bw < 6 or bh < 6:
				continue
			if bw > DETECTION_WIDTH * MAX_BBOX_W_RATIO or bh > DETECTION_HEIGHT * MAX_BBOX_H_RATIO:
				continue
			extent = area / float(max(1, bw * bh))
			if extent < 0.25:
				continue
			hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(c))))
			if (area / hull_area) < 0.40:
				continue
			phys_w = bw * scale_x
			phys_h = bh * scale_y
			aspect = max(phys_w, phys_h) / max(1.0, min(phys_w, phys_h))
			if aspect > 3.2:
				continue
			active_px = int(cv2.countNonZero(motion_mask[by : by + bh, bx : bx + bw]))
			if active_px < min_contour_motion:
				continue

			fx1 = max(0, min(orig_w - 1, int(round(bx * scale_x))))
			fy1 = max(0, min(orig_h - 1, int(round(by * scale_y))))
			fx2 = max(fx1 + 1, min(orig_w, int(round((bx + bw) * scale_x))))
			fy2 = max(fy1 + 1, min(orig_h, int(round((by + bh) * scale_y))))

			if effective_mask is not None and effective_mask.shape[:2] == (orig_h, orig_w):
				if not is_bbox_in_effective_mask((fx1, fy1, fx2, fy2), effective_mask, min_overlap=0.25):
					continue

			if is_human_hand_or_arm(table_frame, (fx1, fy1, fx2, fy2), effective_mask=effective_mask, eroded_mask=eroded_mask):
				continue

			pseudo_conf = min(0.65, 0.30 + (active_px / max(1.0, eff_area_det * 0.08)))
			motion_cands.append(
				DetectionCandidate(
					x1=float(fx1),
					y1=float(fy1),
					x2=float(fx2),
					y2=float(fy2),
					conf=float(pseudo_conf),
					source="motion",
				)
			)

		motion_cands.sort(key=lambda c: c.conf, reverse=True)
		return motion_cands
