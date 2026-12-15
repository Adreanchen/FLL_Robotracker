from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Union

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = WORKSPACE_ROOT / "models"
DATA_DIR = WORKSPACE_ROOT / "data"
RECORDINGS_DIR = WORKSPACE_ROOT / "recordings"
VIDEOS_DIR = WORKSPACE_ROOT / "videos"
FRONTEND_DIST_DIR = WORKSPACE_ROOT / "frontend" / "dist"
TEAMS_TXT_PATH = WORKSPACE_ROOT / "teams.txt"
STATE_JSON_PATH = DATA_DIR / "state.json"
LOGOS_DIR = DATA_DIR / "logos"


def load_dotenv(env_path: Path | None = None) -> None:
	"""Load key=value pairs from workspace .env without overriding existing environment variables."""
	target = env_path or (WORKSPACE_ROOT / ".env")
	if not target.is_file():
		return
	try:
		with target.open("r", encoding="utf-8") as f:
			for raw_line in f:
				line = raw_line.strip()
				if not line or line.startswith("#") or "=" not in line:
					continue
				key, val = line.split("=", 1)
				key = key.strip()
				val = val.strip()
				if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
					val = val[1:-1]
				if key and key not in os.environ:
					os.environ[key] = val
	except OSError:
		pass


load_dotenv()


def _env_int(name: str, default: int) -> int:
	raw = os.environ.get(name, "").strip()
	if not raw:
		return default
	try:
		return int(raw)
	except ValueError:
		return default


def _env_float(name: str, default: float) -> float:
	raw = os.environ.get(name, "").strip()
	if not raw:
		return default
	try:
		return float(raw)
	except ValueError:
		return default


def _resolve_source_value(raw: str | None, fallback: Union[int, str, None]) -> Union[int, str, None]:
	if raw is None or not raw.strip():
		return fallback
	val = raw.strip()
	if val.isdigit():
		return int(val)
	if val.lower().startswith(("/dev/video", "rtsp://", "rtmp://", "http://", "https://")):
		return val
	cand = Path(val)
	if not cand.is_absolute():
		ws_cand = WORKSPACE_ROOT / cand
		if ws_cand.exists():
			return str(ws_cand)
	return val


@dataclass(frozen=True)
class Settings:
	host: str
	port: int
	log_level: str
	camera_topology: str
	video_source: Union[int, str]
	secondary_video_source: Union[int, str, None]
	active_model: str
	yolo_imgsz: int
	yolo_conf: float
	detection_fps: int
	target_fps: int
	jpeg_quality: int
	stream_width: int
	stream_height: int
	max_output_width: int
	max_output_height: int
	analysis_width: int
	analysis_height: int
	auth_disabled: bool


def get_settings() -> Settings:
	"""Read typed runtime settings from the current environment."""
	load_dotenv()
	topology = os.environ.get("CAMERA_TOPOLOGY", "single").strip().lower()
	if topology not in ("single", "dual"):
		topology = "single"

	default_video: Union[int, str] = 0
	if os.environ.get("VIDEO_SOURCE") is None:
		sample_video = VIDEOS_DIR / "videobombe.mp4"
		if sample_video.is_file():
			default_video = str(sample_video)

	primary_source = _resolve_source_value(os.environ.get("VIDEO_SOURCE"), default_video)
	assert primary_source is not None
	secondary_source = _resolve_source_value(os.environ.get("SECONDARY_VIDEO_SOURCE"), None)

	stream_w = _env_int("STREAM_WIDTH", 1920)
	stream_h = _env_int("STREAM_HEIGHT", 1080)

	return Settings(
		host=os.environ.get("HOST", "0.0.0.0").strip() or "0.0.0.0",
		port=_env_int("PORT", 8000),
		log_level=os.environ.get("LOG_LEVEL", "info").strip().lower() or "info",
		camera_topology=topology,
		video_source=primary_source,
		secondary_video_source=secondary_source,
		active_model=os.environ.get("ACTIVE_MODEL", "auto").strip() or "auto",
		yolo_imgsz=max(160, _env_int("YOLO_IMGSZ", 640)),
		yolo_conf=max(0.05, min(0.99, _env_float("YOLO_CONF", 0.55))),
		detection_fps=max(1, min(120, _env_int("DETECTION_FPS", 30))),
		target_fps=max(10, min(120, _env_int("TARGET_FPS", 60))),
		jpeg_quality=max(40, min(98, _env_int("JPEG_QUALITY", 80))),
		stream_width=stream_w,
		stream_height=stream_h,
		max_output_width=_env_int("MAX_OUTPUT_WIDTH", stream_w),
		max_output_height=_env_int("MAX_OUTPUT_HEIGHT", stream_h),
		analysis_width=_env_int("ANALYSIS_WIDTH", 1280),
		analysis_height=_env_int("ANALYSIS_HEIGHT", 720),
		auth_disabled=os.environ.get("AUTH_DISABLED", "0").strip().lower() in ("1", "true", "yes"),
	)


settings = get_settings()
