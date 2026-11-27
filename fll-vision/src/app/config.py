import os

_VISION_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_WORKSPACE_ROOT = os.path.abspath(os.path.join(_VISION_DIR, ".."))

LEFT_GPU = int(os.environ.get("LEFT_GPU", 0))
RIGHT_GPU = int(os.environ.get("RIGHT_GPU", 0))


def _resolve_video_source():
	raw = os.environ.get("VIDEO_SOURCE")
	if raw is not None:
		raw = raw.strip()
		if raw.isdigit():
			return int(raw)
		if not os.path.exists(raw):
			ws_cand = os.path.join(_WORKSPACE_ROOT, raw)
			if os.path.exists(ws_cand):
				return ws_cand
		return raw
	for cand in ("match.mp4", os.path.join(_WORKSPACE_ROOT, "match.mp4")):
		if os.path.exists(cand):
			return cand
	return 1


# Can be an integer (camera index 0 or 1), a V4L2 device (/dev/video0), an RTSP URL, or a file path
VIDEO_SOURCE = _resolve_video_source()

# Frame rates, resolutions & encoding
TARGET_FPS = 60
DETECTION_FPS = 15           # Frames per second to analyze per table (15 FPS default; <= 0 or None analyzes every new frame)
JPEG_QUALITY = 78            # Clean MJPEG encoding with low latency
STREAM_WIDTH = 1920          # Camera capture and stream/videowall output width
STREAM_HEIGHT = 1080         # Camera capture and stream/videowall output height
MAX_OUTPUT_WIDTH = STREAM_WIDTH    # Cap output width without upscaling smaller table crops
MAX_OUTPUT_HEIGHT = STREAM_HEIGHT  # Cap output height without upscaling smaller table crops
ANALYSIS_WIDTH = 1280        # Backend frame analysis width budget
ANALYSIS_HEIGHT = 720        # Backend frame analysis height budget

# Portrait downscaled detection grid matching FLL table aspect ratio (~1 : 1.8)
DETECTION_WIDTH = 180
DETECTION_HEIGHT = 320
MIN_MOTION_PIXELS = 45       # Minimum active motion pixels to trigger tracking (ignores static camera noise)

# Moving object filter settings (evaluated on 180x320 cropped table region)
MIN_AREA_RATIO = 0.0012      # Minimum moving contour area fraction (~70 px on 180x320)
MAX_AREA_RATIO = 0.65        # Rejects full-frame camera bumps / global lighting flashes
MAX_BBOX_W_RATIO = 0.85      # Max width fraction of table region
MAX_BBOX_H_RATIO = 0.85      # Max height fraction of table region
MIN_SOLIDITY = 0.15
MIN_EXTENT = 0.10
MIN_COMPACTNESS = 0.02
MIN_ASPECT_RATIO = 0.12
MAX_ASPECT_RATIO = 8.0
MAX_SKIN_RATIO = 1.0
BORDER_MAX_SKIN_RATIO = 1.0
CONFIRM_FRAMES = 2           # Consecutive detection ticks to confirm movement
MAX_STEP_RATIO = 0.45        # Continuity preference radius ratio

# Hold focus briefly when a moving robot pauses, while releasing cleanly when removed
STOPPED_HOLD_SEC = 1.2       # Grace window to hold lock across brief pauses before unfocusing
TARGET_SMOOTH_SPEED = 8.0    # Stage-1 60Hz target trajectory smoothing (removes detection-rate stepping)
PAN_SPEED = 6.5              # Stage-2 fluid-head camera pan speed
ZOOM_SPEED = 4.5             # Stage-2 smooth optical zoom speed
PAN_DEADZONE_RATIO = 0.012   # Ignore sub-1.2% contour micro-wobble

# Automatic Brightness / Contrast / White-Balance settings
AUTO_ENHANCE_ENABLED = True
TARGET_BRIGHTNESS = 132.0    # Target mean luminance (0..255) for clear broadcast visibility

# Video Wall Zoom Framing (constant-size zoom window -> zero zoom breathing/pumping):
ROBOT_ZOOM_W = 0.64          # Fraction of table width when zoomed in on active/stopped robot
ROBOT_ZOOM_ASPECT = 1.08     # Height/Width ratio of zoomed window (matches Video Wall pane)
ROBOT_ZOOM_H_MAX = 0.64      # Maximum height fraction when zoomed in

# YOLO26x detector settings (end-to-end NMS-free inference)
YOLO_IMGSZ = 1280
YOLO_CONF = 0.55
