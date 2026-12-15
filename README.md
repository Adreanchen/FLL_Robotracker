# RoboTracki v2 — FLL Robot Game Vision Tracker & Broadcast Studio

Production-grade **FIRST LEGO League (FLL)** AI robot tracking, calibration, tournament queue, and OBS broadcast system running from a single unified FastAPI + React/TypeScript/Tailwind server on port `8000`.

## Key Architecture Highlights
- **Single-Process, Multithreaded Shared Inference**: One shared `InferenceEngine` across both Red and Blue tables with priority cascade:
  `TensorRT FP16 (.engine)` → `PyTorch CUDA FP16 (.pt)` → `ONNX Runtime (CUDA / DirectML / CoreML / CPU)` → `OpenCV DNN ONNX (Python 3.15+ zero-PyTorch fallback)`.
- **Freeform N-Point Polygon & Exclusion Calibration**: Draw arbitrary custom N-point polygons for Red and Blue tables plus amber-hatched exclusion zones (bins, referee/hand zones). Detection and motion fallback run strictly inside `(table_polygon - exclusions)` while Video Wall streams emit clean natural rectangular broadcast crops.
- **Smarter Tracking & Live Controls**: Multi-candidate IoU+distance track association, 2D constant-velocity Kalman filter with bounded look-ahead, adaptive zoom with hysteresis, per-table modes (`Auto-Track`, `Full Table`, `Click-to-Focus`), and live tuning sliders.
- **Event-Driven Low-Latency MJPEG**: `asyncio.Event` wakeup with zero busy-polling.
- **Full Broadcast & Tournament Suite**: Match Queue with CSV/TXT import & one-click `Next Match`, Pause/Resume/+/-10s/Custom-duration FLL Timer with SFX, Event Logo & Framing branding, and Match-Synced Multi-Stream Recording (`raw`, `red`, `blue`).

## Quickstart (Local Windows / Linux)

1. **Build the frontend** (first time or after UI edits):
   ```bash
   cd frontend
   npm install
   npm run build
   cd ..
   ```
2. **Launch RoboTracki v2**:
   ```bash
   python run.py
   ```
   For frontend HMR development:
   ```bash
   python run.py --dev
   ```
3. **Open in Browser / OBS**:
   - **Broadcast Video Wall (OBS Dual)**: `http://localhost:8000/wall` (or `/`)
   - **Solo OBS Table Views**: `http://localhost:8000/wall/red` and `http://localhost:8000/wall/blue`
   - **Operator Control Studio**: `http://localhost:8000/studio` (or `/control`)

## NVIDIA DGX Spark Deployment (Primary)
Use the helper script `./dgx.sh` (or raw `docker compose -f docker-compose.dgx.yml ...`) to start, stop, inspect logs, or retrieve the auto-generated Control Studio password anytime:

```bash
chmod +x dgx.sh

# Build & start in background (Blackwell GB10 / ARM64 / CUDA 13 / TensorRT)
./dgx.sh up

# Start / Stop / Restart anytime
./dgx.sh stop
./dgx.sh start
./dgx.sh restart

# Follow live logs or print the generated Control Studio password
./dgx.sh logs
./dgx.sh password        # Also persisted to data/control_password.log

# Optional: compile TensorRT FP16 engine inside the container
./dgx.sh export-trt
```

Raw Docker Compose equivalents:
```bash
docker compose -f docker-compose.dgx.yml up -d --build
docker compose -f docker-compose.dgx.yml stop
docker compose -f docker-compose.dgx.yml start
docker compose -f docker-compose.dgx.yml logs -f
cat data/control_password.log
```

## Lightweight Fallback Container (Python 3.15 + OpenCV DNN ONNX)
```bash
docker compose up -d --build
```

## Environment Variables (`.env`)
Copy `.env.example` to `.env` (done automatically on first `python run.py`). Key options:
- `PORT=8000`
- `CAMERA_TOPOLOGY=single` (`single` or `dual`)
- `VIDEO_SOURCE=0` (`0`, `/dev/video0`, `rtsp://...`, or `videos/videobombe.mp4`)
- `SECONDARY_VIDEO_SOURCE=` (Blue table camera when `CAMERA_TOPOLOGY=dual`)
- `CONTROL_PASSWORD=` (auto-generates and prints temporary password if empty; set `AUTH_DISABLED=1` for trusted local dev)
