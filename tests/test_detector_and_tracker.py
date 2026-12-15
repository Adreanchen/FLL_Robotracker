import time
import cv2
import numpy as np
import pytest

from backend.config import MODELS_DIR
from backend.detector import (
	DetectionCandidate,
	PolygonHybridDetector,
	is_human_hand_or_arm,
)
from backend.geometry import compute_bounding_crop, rasterize_effective_mask, compute_eroded_interior_mask
from backend.inference import InferenceEngine, OnnxRunner, resolve_target_class_ids
from backend.models_schema import ExclusionZone, Point2D, PolygonZone, TableControlMode, TrackingSettings
from backend.tracker import MultiCandidateTrackAssociator, PredictiveCameraTracker


def _paint_skin(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
	img[y1:y2, x1:x2] = (110, 145, 200)


def test_onnx_parser_yolov8_and_yolo26_formats():
	runner = OnnxRunner.__new__(OnnxRunner)
	runner.imgsz_w = 640
	runner.imgsz_h = 640
	runner.target_class_ids = (0,)

	# [1, 5, N] format
	raw_v8 = np.zeros((1, 5, 10), dtype=np.float32)
	raw_v8[0, :, 0] = [320, 320, 100, 100, 0.88]
	raw_v8[0, :, 1] = [322, 322, 98, 98, 0.70]  # suppressed by NMS
	raw_v8[0, :, 2] = [100, 100, 60, 60, 0.30]  # below threshold
	res = runner.parse_raw_output(raw_v8, iw=640, ih=640, scale=1.0, pad_x=0.0, pad_y=0.0, conf_thresh=0.55)
	assert len(res) == 1
	assert pytest.approx(res[0][4], abs=1e-4) == 0.88

	# [1, N, 6] end-to-end format with class filtering
	raw_e2e = np.zeros((1, 5, 6), dtype=np.float32)
	raw_e2e[0, 0] = [100, 100, 180, 180, 0.91, 1]  # non-target class
	raw_e2e[0, 1] = [250, 250, 340, 340, 0.81, 0]  # target class
	res2 = runner.parse_raw_output(raw_e2e, iw=640, ih=640, scale=1.0, pad_x=0.0, pad_y=0.0, conf_thresh=0.55)
	assert len(res2) == 1
	assert pytest.approx(res2[0][4], abs=1e-4) == 0.81
	assert resolve_target_class_ids("{0: 'item'}") == (0,)
	assert resolve_target_class_ids({0: "hand", 1: "FLL Robot"}) == (1,)


def test_real_inference_engine_on_models_best_onnx():
	onnx_path = MODELS_DIR / "best.onnx"
	assert onnx_path.is_file()
	eng = InferenceEngine(models_dir=MODELS_DIR, initial_model="best.onnx")
	assert eng.has_ml_model is True
	img1 = np.zeros((480, 360, 3), dtype=np.uint8)
	img2 = np.zeros((480, 360, 3), dtype=np.uint8)
	out = eng.predict_batch([img1, img2], conf_thresh=0.55)
	assert len(out) == 2


def test_polygon_masked_ml_and_motion_ignores_exclusions():
	zone = PolygonZone(
		points=[
			Point2D(x=0.0, y=0.0),
			Point2D(x=1.0, y=0.0),
			Point2D(x=1.0, y=1.0),
			Point2D(x=0.0, y=1.0),
		],
		exclusions=[
			ExclusionZone(
				id="ref",
				label="Referee Zone",
				points=[
					Point2D(x=0.0, y=0.0),
					Point2D(x=0.45, y=0.0),
					Point2D(x=0.45, y=0.45),
					Point2D(x=0.0, y=0.45),
				],
			)
		],
	)
	fw, fh = 360, 480
	crop = compute_bounding_crop(zone, fw, fh)
	eff = rasterize_effective_mask(zone, crop, fw, fh, fw, fh)
	eroded = compute_eroded_interior_mask(eff)

	det = PolygonHybridDetector()
	bg = np.full((fh, fw, 3), (45, 70, 45), dtype=np.uint8)
	det.detect_candidates(bg, effective_mask=eff, eroded_mask=eroded)
	det.detect_candidates(bg, effective_mask=eff, eroded_mask=eroded)

	# ML box inside exclusion zone MUST be rejected; box in playable region MUST pass
	excl_box = (20.0, 20.0, 120.0, 120.0, 0.95)
	valid_box = (200.0, 260.0, 310.0, 380.0, 0.72)
	cands = det.filter_ml_candidates(bg, [excl_box, valid_box], effective_mask=eff, eroded_mask=eroded)
	assert len(cands) == 1
	assert cands[0].x1 >= 195

	# Motion strictly inside exclusion zone MUST be ignored by motion fallback
	for step in range(3):
		f_excl = bg.copy()
		f_excl[30 + step * 15 : 100 + step * 15, 20 + step * 10 : 100 + step * 10] = (230, 230, 230)
		assert det.detect_candidates(f_excl, effective_mask=eff, eroded_mask=eroded) == []

	# Motion inside playable polygon MUST be detected
	res = []
	for step in range(3):
		f_play = bg.copy()
		x1 = 190 + step * 16
		y1 = 240 + step * 14
		f_play[y1 : y1 + 100, x1 : x1 + 90] = (25, 30, 35)
		res = det.detect_candidates(f_play, effective_mask=eff, eroded_mask=eroded)
	assert len(res) >= 1
	assert res[0].source == "motion"


def test_eroded_perimeter_hand_rejection_is_symmetric():
	fw, fh = 400, 500
	zone = PolygonZone(
		points=[Point2D(x=0, y=0), Point2D(x=1, y=0), Point2D(x=1, y=1), Point2D(x=0, y=1)],
		exclusions=[],
	)
	crop = compute_bounding_crop(zone, fw, fh)
	eff = rasterize_effective_mask(zone, crop, fw, fh, fw, fh)
	eroded = compute_eroded_interior_mask(eff, margin_ratio=0.06)

	frame_left = np.full((fh, fw, 3), (50, 80, 50), dtype=np.uint8)
	_paint_skin(frame_left, 2, 180, 75, 260)
	frame_right = cv2.flip(frame_left, 1)

	assert is_human_hand_or_arm(frame_left, (2, 180, 75, 260), eff, eroded) is True
	assert is_human_hand_or_arm(frame_right, (fw - 75, 180, fw - 2, 260), eff, eroded) is True


def test_multi_candidate_associator_rejects_single_frame_false_snap():
	assoc = MultiCandidateTrackAssociator(confirm_frames=2)
	c1 = DetectionCandidate(100, 100, 180, 180, 0.85, "ml")
	# Cold start frame 1 -> pending
	assert assoc.update([c1], 500, 500) is None
	# Cold start frame 2 -> confirmed
	t1 = assoc.update([c1], 500, 500)
	assert t1 is not None

	# Single-frame distant outlier at (400, 400) while primary robot is still present near (105, 105)
	outlier = DetectionCandidate(390, 390, 450, 450, 0.92, "ml")
	near = DetectionCandidate(104, 104, 182, 182, 0.78, "ml")
	t2 = assoc.update([outlier, near], 500, 500)
	assert t2 is not None
	assert t2.bbox[0] < 160  # stayed locked onto primary robot


def test_predictive_tracker_modes_adaptive_zoom_and_live_settings():
	tracker = PredictiveCameraTracker(hold_sec=2.0, zoom_w_ratio=0.60, adaptive_zoom=True)
	now = time.perf_counter()

	# Auto mode tracking
	tracker.observe(250, 300, 500, 600, now, bbox_wh=(80, 90))
	st = tracker.step(500, 600, 0.016, now + 0.016)
	assert st.mode == "tracking"

	# Switch to Full Table mode
	tracker.set_control_mode(TableControlMode(mode="full"))
	for i in range(40):
		st_full = tracker.step(500, 600, 0.05, now + 0.05 * (i + 1))
	assert st_full.mode == "full"
	assert st_full.win_w > 480

	# Switch to Click-to-Focus mode
	tracker.set_control_mode(TableControlMode(mode="focus", focus_point=Point2D(x=0.2, y=0.8)))
	for i in range(40):
		st_focus = tracker.step(500, 600, 0.05, now + 2.1 + 0.05 * (i + 1))
	assert st_focus.mode == "focus"
	assert st_focus.cam_x < 160 and st_focus.cam_y > 420

	# Live parameter update preserves state
	tracker.apply_settings(TrackingSettings(zoom_level=0.45, lead_sec=0.4, smoothness=1.5))
	assert tracker.zoom_w_ratio == pytest.approx(0.45)
	assert tracker.lead_sec == pytest.approx(0.4)
