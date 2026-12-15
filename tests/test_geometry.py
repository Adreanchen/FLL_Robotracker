import numpy as np

from backend.geometry import (
	TableMaskCache,
	auto_detect_table_zones,
	compute_bounding_crop,
	compute_eroded_interior_mask,
	is_bbox_in_effective_mask,
	rasterize_effective_mask,
)
from backend.models_schema import ExclusionZone, Point2D, PolygonZone


def test_npoint_concave_polygon_and_exclusions():
	# L-shaped concave polygon covering left half with a top-right notch cut out
	l_shape = PolygonZone(
		points=[
			Point2D(x=0.0, y=0.0),
			Point2D(x=0.25, y=0.0),
			Point2D(x=0.25, y=0.4),
			Point2D(x=0.5, y=0.4),
			Point2D(x=0.5, y=1.0),
			Point2D(x=0.0, y=1.0),
		],
		exclusions=[
			ExclusionZone(
				id="bin_1",
				label="Parts Bin",
				points=[
					Point2D(x=0.05, y=0.55),
					Point2D(x=0.20, y=0.55),
					Point2D(x=0.20, y=0.75),
					Point2D(x=0.05, y=0.75),
				],
			)
		],
	)

	crop = compute_bounding_crop(l_shape, 1000, 1000)
	assert crop == (0, 0, 500, 1000)

	mask = rasterize_effective_mask(l_shape, crop, 1000, 1000, 500, 1000)
	assert mask.shape == (1000, 500)

	# Inside playable L-shape bottom-right -> 255
	assert mask[800, 400] == 255
	# Inside concave notch (x=0.40, y=0.20 -> px 400, 200) -> 0
	assert mask[200, 400] == 0
	# Inside exclusion zone (x=0.12, y=0.65 -> px 120, 650) -> 0
	assert mask[650, 120] == 0


def test_bbox_in_effective_mask_and_eroded_perimeter():
	zone = PolygonZone(
		points=[
			Point2D(x=0.0, y=0.0),
			Point2D(x=1.0, y=0.0),
			Point2D(x=1.0, y=1.0),
			Point2D(x=0.0, y=1.0),
		],
		exclusions=[
			ExclusionZone(
				id="ref_box",
				label="Ref",
				points=[
					Point2D(x=0.4, y=0.4),
					Point2D(x=0.6, y=0.4),
					Point2D(x=0.6, y=0.6),
					Point2D(x=0.4, y=0.6),
				],
			)
		],
	)
	crop = compute_bounding_crop(zone, 400, 400)
	cache = TableMaskCache()
	eff, eroded = cache.get_masks(zone, crop, 400, 400, 400, 400, margin_ratio=0.05)

	# Box strictly inside exclusion (170..230, 170..230) -> rejected
	assert is_bbox_in_effective_mask((170, 170, 230, 230), eff) is False
	# Box strictly inside playable area (40..100, 40..100) -> accepted
	assert is_bbox_in_effective_mask((40, 40, 100, 100), eff) is True
	# Eroded interior mask is 0 along outer edges and around exclusion
	assert eroded[5, 200] == 0
	assert eroded[165, 200] == 0
	assert eroded[100, 100] == 255


def test_auto_detect_table_zones_handles_synthetic_and_dual():
	# Synthetic frame with wooden border rails around left and right tables
	frame = np.full((360, 640, 3), (45, 70, 45), dtype=np.uint8)
	# Wood color in BGR ~(90, 150, 195) -> HSV ~(18, 137, 195)
	wood = (90, 150, 195)
	frame[:, 10:28] = wood
	frame[:, 310:330] = wood
	frame[:, 612:630] = wood
	frame[10:25, :] = wood
	frame[335:350, :] = wood

	zones = auto_detect_table_zones(frame, topology="single")
	assert zones.calibrated is True
	assert len(zones.red.points) == 4
	assert len(zones.blue.points) == 4
	red_xs = [p.x for p in zones.red.points]
	blue_xs = [p.x for p in zones.blue.points]
	assert max(red_xs) < min(blue_xs) + 0.02

	dual_zones = auto_detect_table_zones(frame, topology="dual")
	assert dual_zones.calibrated is True
	assert len(dual_zones.red.points) == 4
