# syntax=docker/dockerfile:1.7
# ==============================================================================
# FLL Robot Game Livestream & YOLO26x Vision Tracker
# Single-container multi-stage build for NVIDIA DGX Spark (GB10 / ARM64 / sm_121)
#
# Base image: NVIDIA NGC PyTorch (multi-arch: automatically pulls linux/arm64 on
# DGX Spark with native CUDA 13, Blackwell sm_121 PyTorch, and TensorRT).
# Override if needed:
#   docker build --build-arg PYTORCH_BASE_IMAGE=nvcr.io/nvidia/pytorch:26.08-py3 .
# ==============================================================================
ARG PYTORCH_BASE_IMAGE=nvcr.io/nvidia/pytorch:25.11-py3

# ------------------------------------------------------------------------------
# Stage 1: Build React Video Wall / OBS Overlay production bundle (multi-arch)
# ------------------------------------------------------------------------------
FROM node:22-slim AS frontend-builder

WORKDIR /frontend

COPY fll-robot-game-livestream/package.json fll-robot-game-livestream/package-lock.json ./
RUN npm ci --legacy-peer-deps || npm install --legacy-peer-deps

COPY fll-robot-game-livestream/ ./
ENV CI=false
RUN npm run build

# ------------------------------------------------------------------------------
# Stage 2: NVIDIA DGX Spark (GB10 Blackwell + ARM64 + TensorRT) Runtime
# ------------------------------------------------------------------------------
FROM ${PYTORCH_BASE_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SERVE_STATIC_FRONTEND=1 \
    FRONTEND_PORT=3000 \
    BACKEND_PORT=8002 \
    PYTHONPATH=/app:/app/fll-vision \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    ULTRALYTICS_AUTOINSTALL=False

# System libraries for OpenCV video I/O, FFmpeg encoding, and V4L2 USB cameras
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    ffmpeg \
    v4l-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies while strictly preserving NGC's native GB10/sm_121
# PyTorch, torchvision, TensorRT, and NumPy builds.
RUN python3 -c "import numpy; print(f'numpy=={numpy.__version__}')" > /tmp/ngc-constraints.txt \
    && pip install --no-cache-dir -c /tmp/ngc-constraints.txt \
        "fastapi>=0.115.0" \
        "uvicorn[standard]>=0.30.0" \
        "websockets>=12.0" \
        "PyYAML>=6.0.1" \
        "onnx>=1.16.0" \
        "onnxslim>=0.1.31" \
        "scipy" \
        "matplotlib" \
        "psutil" \
        "pillow" \
        "requests" \
        "tqdm" \
        "polars" \
        "ultralytics-thop" \
    && (pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python-headless >/dev/null 2>&1 || true) \
    && pip install --no-cache-dir --no-deps \
        "opencv-contrib-python>=4.10.0" \
        "ultralytics>=8.4.215" \
    && rm -f /tmp/ngc-constraints.txt \
    && python3 -c "import torch, torchvision, cv2, numpy, ultralytics, fastapi, uvicorn, websockets; print('Runtime OK:', torch.__version__, 'CUDA:', torch.version.cuda, 'CV2:', cv2.__version__, 'Ultralytics:', ultralytics.__version__)"

# Copy project source and pre-built frontend bundle
COPY . /app
COPY --from=frontend-builder /frontend/build /app/fll-robot-game-livestream/build

RUN mkdir -p /app/videos /app/models /app/runs /app/dataset/raw

EXPOSE 3000 8002

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8002/api/state', timeout=3)" || exit 1

ENTRYPOINT ["python3", "run.py"]
