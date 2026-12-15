from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


def _clamp01(v: float) -> float:
	return round(max(0.0, min(1.0, float(v))), 5)


class Point2D(BaseModel):
	x: float = Field(..., description="Normalized horizontal coordinate [0..1]")
	y: float = Field(..., description="Normalized vertical coordinate [0..1]")

	@field_validator("x", "y", mode="before")
	@classmethod
	def clamp_coord(cls, v: float) -> float:
		return _clamp01(float(v))


class ExclusionZone(BaseModel):
	id: str = Field(..., min_length=1, max_length=64)
	label: str = Field(default="Exclusion", max_length=64)
	points: List[Point2D] = Field(..., min_length=3)


class PolygonZone(BaseModel):
	points: List[Point2D] = Field(..., min_length=3)
	exclusions: List[ExclusionZone] = Field(default_factory=list)


def default_single_cam_zones() -> "TableZoneConfig":
	return TableZoneConfig(
		red=PolygonZone(
			points=[
				Point2D(x=0.0, y=0.0),
				Point2D(x=0.5, y=0.0),
				Point2D(x=0.5, y=1.0),
				Point2D(x=0.0, y=1.0),
			],
			exclusions=[],
		),
		blue=PolygonZone(
			points=[
				Point2D(x=0.5, y=0.0),
				Point2D(x=1.0, y=0.0),
				Point2D(x=1.0, y=1.0),
				Point2D(x=0.5, y=1.0),
			],
			exclusions=[],
		),
		calibrated=False,
	)


def default_dual_cam_zones() -> "TableZoneConfig":
	full_poly = [
		Point2D(x=0.0, y=0.0),
		Point2D(x=1.0, y=0.0),
		Point2D(x=1.0, y=1.0),
		Point2D(x=0.0, y=1.0),
	]
	return TableZoneConfig(
		red=PolygonZone(points=list(full_poly), exclusions=[]),
		blue=PolygonZone(points=list(full_poly), exclusions=[]),
		calibrated=False,
	)


class TableZoneConfig(BaseModel):
	red: PolygonZone
	blue: PolygonZone
	calibrated: bool = False


class TrackingSettings(BaseModel):
	conf_threshold: float = Field(default=0.55, ge=0.05, le=0.99)
	zoom_level: float = Field(default=0.64, ge=0.25, le=1.0)
	adaptive_zoom: bool = True
	smoothness: float = Field(default=1.0, ge=0.2, le=3.0)
	lead_sec: float = Field(default=0.28, ge=0.0, le=1.0)
	hold_sec: float = Field(default=15.0, ge=1.0, le=60.0)
	auto_enhance: bool = True
	detection_fps: int = Field(default=30, ge=1, le=60)
	active_model: str = Field(default="auto", min_length=1, max_length=128)


class TableControlMode(BaseModel):
	mode: Literal["auto", "full", "focus"] = "auto"
	focus_point: Optional[Point2D] = None


class MatchQueueItem(BaseModel):
	id: str = Field(..., min_length=1, max_length=64)
	red: str = Field(..., min_length=1, max_length=120)
	blue: str = Field(..., min_length=1, max_length=120)
	round_label: str = Field(default="", max_length=80)
	notes: str = Field(default="", max_length=240)


class BrandingConfig(BaseModel):
	event_title: str = Field(default="FIRST LEGO League", max_length=100)
	round_label: str = Field(default="", max_length=80)
	logo_url: Optional[str] = Field(default=None, max_length=300)
	framing_mode: Literal["ambient", "fit", "cover"] = "ambient"


class RecordingConfig(BaseModel):
	auto_record_on_match: bool = False
	record_raw: bool = True
	record_red: bool = False
	record_blue: bool = False


class TelemetrySnapshot(BaseModel):
	backend: str
	device: str
	model_name: str
	batch_mode: str
	capture_fps: float
	inference_ms: float
	render_fps: float
	topology: str
	red_status: str
	blue_status: str
	red_conf: Optional[float] = None
	blue_conf: Optional[float] = None
	red_mode: str
	blue_mode: str
	viewers: Dict[str, int] = Field(default_factory=dict)
	uptime_sec: float = 0.0
