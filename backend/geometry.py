from __future__ import annotations

import threading
from typing import Dict, List, Tuple
import cv2
import numpy as np

from .models_schema import (
	Point2D,
	PolygonZone,
	TableZoneConfig,
	default_dual_cam_zones,
	default_single_cam_zones,
)


def compute_bounding_crop(zone: PolygonZone, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
	"""
	Compute a clean axis-aligned rectangular bounding crop `(x1, y1, x2, y2)` in pixels
	covering all vertices of `zone`. Ensures minimum 16x16 size and strictly inside frame bounds.
	"""
	fw = max(16, int(frame_w))
	fh = max(16, int(frame_h))

	xs = [p.x * fw for p in zone.points]
	ys = [p.y * fh for p in zone.points]

	x1 = max(0, min(fw - 16, int(np.floor(min(xs)))))
	y1 = max(0, min(fh - 16, int(np.floor(min(ys)))))
	x2 = max(x1 + 16, min(fw, int(np.ceil(max(xs)))))
	y2 = max(y1 + 16, min(fh, int(np.ceil(max(ys)))))
	return x1, y1, x2, y2


def _poly_to_crop_pixels(
	points: List[Point2D],
	crop_box: Tuple[int, int, int, int],
	frame_w: int,
	frame_h: int,
	target_w: int,
	target_h: int,
) -> np.ndarray:
	cx1, cy1, cx2, cy2 = crop_box
	crop_w = max(1, cx2 - cx1)
	crop_h = max(1, cy2 - cy1)
	sx = target_w / float(crop_w)
	sy = target_h / float(crop_h)

	pts = []
	for p in points:
		px = (p.x * frame_w - cx1) * sx
		py = (p.y * frame_h - cy1) * sy
		pts.append([int(round(px)), int(round(py))])
	return np.array(pts, dtype=np.int32)


def rasterize_effective_mask(
	zone: PolygonZone,
	crop_box: Tuple[int, int, int, int],
	frame_w: int,
	frame_h: int,
	target_w: int,
	target_h: int,
) -> np.ndarray:
	"""
	Rasterize `table_polygon - exclusions` into a binary uint8 mask (255 inside, 0 outside)
	at `(target_h, target_w)` corresponding to `crop_box` within `(frame_w, frame_h)`.
	Handles arbitrary N-point convex and concave polygons.
	"""
	tw = max(4, int(target_w))
	th = max(4, int(target_h))
	mask = np.zeros((th, tw), dtype=np.uint8)

	outer_pts = _poly_to_crop_pixels(zone.points, crop_box, frame_w, frame_h, tw, th)
	if len(outer_pts) >= 3:
		cv2.fillPoly(mask, [outer_pts], 255)

	for excl in zone.exclusions:
		if len(excl.points) >= 3:
			excl_pts = _poly_to_crop_pixels(excl.points, crop_box, frame_w, frame_h, tw, th)
			cv2.fillPoly(mask, [excl_pts], 0)

	return mask


def compute_eroded_interior_mask(mask: np.ndarray, margin_ratio: float = 0.05) -> np.ndarray:
	"""
	Erode `mask` inward by `margin_ratio * min(h, w)` so pixels inside the outer border band
	of the polygon or bordering an exclusion zone are marked 0 in the eroded interior mask.
	"""
	if mask is None or mask.size == 0:
		return mask
	h, w = mask.shape[:2]
	margin_px = max(2, int(round(min(h, w) * max(0.01, min(0.25, margin_ratio)))))
	ksize = margin_px * 2 + 1
	kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
	return cv2.erode(mask, kernel, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0)


def is_bbox_in_effective_mask(
	bbox_xyxy: Tuple[float, float, float, float],
	mask: np.ndarray,
	min_overlap: float = 0.25,
) -> bool:
	"""
	Validate that a candidate bbox `(x1, y1, x2, y2)` lies meaningfully inside the effective
	mask (`table_polygon - exclusions`): requires its center to be inside OR >= `min_overlap`
	pixel coverage inside the mask, and rejects boxes whose center is in an excluded region
	with insufficient overlap.
	"""
	if mask is None or mask.size == 0:
		return True

	mh, mw = mask.shape[:2]
	x1, y1, x2, y2 = bbox_xyxy
	ix1 = max(0, min(mw - 1, int(round(x1))))
	iy1 = max(0, min(mh - 1, int(round(y1))))
	ix2 = max(ix1 + 1, min(mw, int(round(x2))))
	iy2 = max(iy1 + 1, min(mh, int(round(y2))))

	area = float((ix2 - ix1) * (iy2 - iy1))
	if area <= 0.0:
		return False

	cx = max(0, min(mw - 1, int(round((x1 + x2) * 0.5))))
	cy = max(0, min(mh - 1, int(round((y1 + y2) * 0.5))))
	center_inside = mask[cy, cx] > 0

	region = mask[iy1:iy2, ix1:ix2]
	inside_px = float(cv2.countNonZero(region))
	overlap = inside_px / area

	if center_inside:
		return overlap >= min(0.15, min_overlap)
	return overlap >= max(0.50, min_overlap)


def _zone_signature(zone: PolygonZone) -> str:
	pts = ",".join(f"{p.x:.5f}:{p.y:.5f}" for p in zone.points)
	excls = ";".join(
		f"{e.id}:" + ",".join(f"{p.x:.5f}:{p.y:.5f}" for p in e.points)
		for e in zone.exclusions
	)
	return f"{pts}|{excls}"


class TableMaskCache:
	"""Thread-safe cache of rasterized `(effective_mask, eroded_mask)` keyed by zone geometry and resolution."""

	def __init__(self) -> None:
		self._lock = threading.Lock()
		self._cache: Dict[tuple, Tuple[np.ndarray, np.ndarray]] = {}

	def get_masks(
		self,
		zone: PolygonZone,
		crop_box: Tuple[int, int, int, int],
		frame_w: int,
		frame_h: int,
		target_w: int,
		target_h: int,
		margin_ratio: float = 0.045,
	) -> Tuple[np.ndarray, np.ndarray]:
		key = (_zone_signature(zone), crop_box, frame_w, frame_h, target_w, target_h, round(margin_ratio, 4))
		with self._lock:
			cached = self._cache.get(key)
			if cached is not None:
				return cached

		eff = rasterize_effective_mask(zone, crop_box, frame_w, frame_h, target_w, target_h)
		eroded = compute_eroded_interior_mask(eff, margin_ratio=margin_ratio)

		with self._lock:
			if len(self._cache) > 32:
				self._cache.clear()
			self._cache[key] = (eff, eroded)
		return eff, eroded

	def clear(self) -> None:
		with self._lock:
			self._cache.clear()


def _find_runs(profile: np.ndarray, thresh: float, max_gap: int = 3, min_len: int = 2) -> List[List[int]]:
	indices = np.where(profile >= thresh)[0]
	runs: List[List[int]] = []
	for idx in indices:
		i = int(idx)
		if not runs or i > runs[-1][1] + max_gap:
			runs.append([i, i])
		else:
			runs[-1][1] = i
	return [r for r in runs if (r[1] - r[0] + 1) >= min_len]


def _rect_polygon(x1: float, y1: float, x2: float, y2: float) -> PolygonZone:
	x1 = max(0.0, min(0.96, float(x1)))
	y1 = max(0.0, min(0.96, float(y1)))
	x2 = max(x1 + 0.04, min(1.0, float(x2)))
	y2 = max(y1 + 0.04, min(1.0, float(y2)))
	return PolygonZone(
		points=[
			Point2D(x=x1, y=y1),
			Point2D(x=x2, y=y1),
			Point2D(x=x2, y=y2),
			Point2D(x=x1, y=y2),
		],
		exclusions=[],
	)


def auto_detect_table_zones(frame: np.ndarray, topology: str = "single") -> TableZoneConfig:
	"""
	Detect inner playable bounds of FLL tables from a camera frame and return 4-point
	polygon seeds (preserving any future N-point manual refinement).
	"""
	if frame is None or frame.size == 0:
		return default_dual_cam_zones() if topology == "dual" else default_single_cam_zones()

	h, w = frame.shape[:2]
	scale = min(1.0, 512.0 / max(1, w))
	sw = max(64, int(w * scale))
	sh = max(64, int(h * scale))

	small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
	hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
	gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

	wood_mask = (cv2.inRange(hsv, (7, 30, 70), (32, 185, 245)) > 0).astype(np.float32)
	grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))

	if topology == "dual":
		# Single table occupying most of the frame: detect outer wooden rails
		vy0, vy1 = int(sh * 0.15), int(sh * 0.85)
		col_wood = wood_mask[vy0:vy1, :].mean(axis=0)
		min_rail_w = max(2, int(sw * 0.012))
		v_runs = _find_runs(col_wood, 0.40, max_gap=4, min_len=min_rail_w)
		left_rails = [r for r in v_runs if r[1] < sw * 0.25]
		right_rails = [r for r in v_runs if r[0] > sw * 0.75]
		x1 = (left_rails[-1][1] + 1) / float(sw) if left_rails else 0.03
		x2 = right_rails[0][0] / float(sw) if right_rails else 0.97

		row_wood = wood_mask[:, int(x1 * sw) : int(x2 * sw)].mean(axis=1)
		min_rail_h = max(2, int(sh * 0.012))
		h_runs = _find_runs(row_wood, 0.40, max_gap=3, min_len=min_rail_h)
		top_rails = [r for r in h_runs if r[1] < sh * 0.25]
		bot_rails = [r for r in h_runs if r[0] > sh * 0.75]
		y1 = (top_rails[-1][1] + 1) / float(sh) if top_rails else 0.03
		y2 = bot_rails[0][0] / float(sh) if bot_rails else 0.97
		poly = _rect_polygon(x1, y1, x2, y2)
		return TableZoneConfig(red=poly, blue=poly.model_copy(deep=True), calibrated=True)

	vy0, vy1 = int(sh * 0.15), int(sh * 0.85)
	col_wood = wood_mask[vy0:vy1, :].mean(axis=0)
	min_rail_w = max(2, int(sw * 0.012))
	v_runs = _find_runs(col_wood, 0.40, max_gap=4, min_len=min_rail_w)

	left_rails = [r for r in v_runs if r[1] < sw * 0.28]
	center_rails = [r for r in v_runs if sw * 0.35 < (r[0] + r[1]) * 0.5 < sw * 0.65]
	right_rails = [r for r in v_runs if r[0] > sw * 0.72]

	col_grad = grad_x[vy0:vy1, :].mean(axis=0)

	if left_rails:
		lx1 = (left_rails[-1][1] + 1) / float(sw)
	else:
		l_zone = col_grad[int(sw * 0.02) : int(sw * 0.20)]
		if len(l_zone) and float(l_zone.max()) > float(col_grad.mean()) * 1.8:
			lx1 = (int(np.argmax(l_zone)) + int(sw * 0.02)) / float(sw)
		else:
			lx1 = 0.0

	if center_rails:
		c_best = max(center_rails, key=lambda r: float(col_wood[r[0] : r[1] + 1].sum()))
		lx2 = c_best[0] / float(sw)
		rx1 = (c_best[1] + 1) / float(sw)
	else:
		c_zone = col_grad[int(sw * 0.42) : int(sw * 0.58)]
		cx = (int(np.argmax(c_zone)) + int(sw * 0.42)) / float(sw) if len(c_zone) else 0.5
		lx2 = max(0.35, cx - 0.005)
		rx1 = min(0.65, cx + 0.005)

	if right_rails:
		rx2 = right_rails[0][0] / float(sw)
	else:
		r_zone = col_grad[int(sw * 0.80) : int(sw * 0.98)]
		if len(r_zone) and float(r_zone.max()) > float(col_grad.mean()) * 1.8:
			rx2 = (int(np.argmax(r_zone)) + int(sw * 0.80)) / float(sw)
		else:
			rx2 = 1.0

	if not left_rails and right_rails:
		lx1 = max(0.0, min(lx1, lx2 - (rx2 - rx1)))
	elif left_rails and not right_rails:
		rx2 = min(1.0, max(rx2, rx1 + (lx2 - lx1)))

	min_rail_h = max(2, int(sh * 0.012))

	def find_y_bounds(x_start_r: float, x_end_r: float) -> Tuple[float, float]:
		xa = max(0, int(x_start_r * sw) + 2)
		xb = min(sw, int(x_end_r * sw) - 2)
		if xb - xa < 10:
			return 0.0, 1.0
		row_wood = wood_mask[:, xa:xb].mean(axis=1)
		row_roughness = grad_x[:, xa:xb].mean(axis=1)
		smooth_wood = np.where(row_roughness < 38.0, row_wood, 0.0)
		h_runs = _find_runs(smooth_wood, 0.40, max_gap=3, min_len=min_rail_h)
		top_cands = [r for r in h_runs if r[1] < sh * 0.25]
		bot_cands = [r for r in h_runs if r[0] > sh * 0.78]
		y1 = (top_cands[-1][1] + 1) / float(sh) if top_cands else 0.0
		y2 = bot_cands[0][0] / float(sh) if bot_cands else 1.0
		return y1, y2

	ly1, ly2 = find_y_bounds(lx1, lx2)
	ry1, ry2 = find_y_bounds(rx1, rx2)

	if ly1 > 0.01 and ry1 == 0.0:
		ry1 = ly1
	elif ry1 > 0.01 and ly1 == 0.0:
		ly1 = ry1

	if ly2 < 0.99 and ry2 == 1.0:
		ry2 = ly2
	elif ry2 < 0.99 and ly2 == 1.0:
		ly2 = ry2

	if (lx2 - lx1) < 0.20 or (rx2 - rx1) < 0.20 or (ly2 - ly1) < 0.40 or (ry2 - ry1) < 0.40:
		return default_single_cam_zones()

	return TableZoneConfig(
		red=_rect_polygon(lx1, ly1, lx2, ly2),
		blue=_rect_polygon(rx1, ry1, rx2, ry2),
		calibrated=True,
	)
