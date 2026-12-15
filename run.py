"""
run.py — Unified Launcher for RoboTracki v2
------------------------------------------
Single-command startup for the FLL Vision Tracker & Broadcast Studio:

    python run.py                # Production mode (FastAPI + built SPA on :8000)
    python run.py --dev          # Dev mode (FastAPI on :8000 + Vite HMR on :5173)
    python run.py --port 8080    # Custom port
    python run.py --export-trt   # Export models/best.pt -> models/best.engine (CUDA/DGX)
    python run.py --no-install   # Skip automatic dependency bootstrap
"""

from __future__ import annotations

import argparse
import importlib.util
from multiprocessing import freeze_support
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"
FRONTEND_DIST = FRONTEND_DIR / "dist"
REQUIREMENTS_FILE = ROOT_DIR / "requirements.txt"

_REQUIRED_MODULES = ("cv2", "numpy", "yaml", "fastapi", "uvicorn", "websockets", "pydantic")


def _ensure_env_file() -> None:
	env_path = ROOT_DIR / ".env"
	example_path = ROOT_DIR / ".env.example"
	if not env_path.is_file() and example_path.is_file():
		shutil.copy2(example_path, env_path)
		print("[SETUP] Created .env from .env.example (edit CONTROL_PASSWORD in .env to set a fixed password).")


def _ensure_runtime_dependencies(skip_install: bool = False) -> None:
	if skip_install or os.environ.get("SKIP_AUTO_INSTALL", "").strip().lower() in ("1", "true", "yes"):
		return
	missing = [mod for mod in _REQUIRED_MODULES if importlib.util.find_spec(mod) is None]
	if not missing:
		return
	if not REQUIREMENTS_FILE.is_file():
		raise FileNotFoundError(f"Missing packages ({', '.join(missing)}) and requirements.txt not found.")
	print(f"[SETUP] Installing missing runtime packages ({', '.join(missing)})...")
	subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)], cwd=str(ROOT_DIR), check=True)


def _get_lan_ip() -> str:
	try:
		with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
			s.connect(("8.8.8.8", 80))
			return s.getsockname()[0]
	except Exception:
		return "127.0.0.1"


def main(argv: list[str] | None = None) -> int:
	freeze_support()
	parser = argparse.ArgumentParser(description="RoboTracki v2 Unified Launcher")
	parser.add_argument("--dev", action="store_true", help="Run Vite HMR dev server alongside FastAPI")
	parser.add_argument("--export-trt", action="store_true", help="Export models/best.pt to TensorRT FP16 .engine")
	parser.add_argument("--port", type=int, default=None, help="Override HTTP server port (default 8000)")
	parser.add_argument("--no-install", action="store_true", help="Skip automatic pip dependency check")
	args = parser.parse_args(argv)

	if str(ROOT_DIR) not in sys.path:
		sys.path.insert(0, str(ROOT_DIR))

	if args.export_trt:
		from backend.export_trt import main as export_trt_main
		return export_trt_main([])

	_ensure_env_file()
	_ensure_runtime_dependencies(skip_install=args.no_install)

	if args.port is not None:
		os.environ["PORT"] = str(args.port)

	from backend.config import load_dotenv, settings
	from backend.logging_setup import setup_logging

	load_dotenv()
	port = args.port if args.port is not None else settings.port
	host = settings.host
	log_level = settings.log_level
	setup_logging(log_level)

	vite_proc = None
	if args.dev:
		npm_cmd = "npm.cmd" if sys.platform.startswith("win") else "npm"
		if shutil.which(npm_cmd) is None:
			raise RuntimeError("npm is required for --dev mode.")
		if not (FRONTEND_DIR / "node_modules").is_dir():
			print("[SETUP] Installing frontend npm dependencies...")
			subprocess.run([npm_cmd, "install"], cwd=str(FRONTEND_DIR), check=True)
		env = os.environ.copy()
		env["VITE_BACKEND_URL"] = f"http://127.0.0.1:{port}"
		vite_proc = subprocess.Popen([npm_cmd, "run", "dev"], cwd=str(FRONTEND_DIR), env=env)
	elif not (FRONTEND_DIST / "index.html").is_file():
		print("[WARN] frontend/dist/index.html not found. Run `npm run build` in frontend/ or pass --dev.")

	lan_ip = _get_lan_ip()
	print("=" * 72)
	print("  ROBOTRACKI v2 — FLL VISION TRACKER & BROADCAST STUDIO")
	print("=" * 72)
	if args.dev:
		print(f"  Vite Dev Studio / Wall : http://{lan_ip}:5173/studio  (HMR)")
	print(f"  Video Wall (OBS Dual)  : http://{lan_ip}:{port}/wall")
	print(f"  Solo OBS Views         : http://{lan_ip}:{port}/wall/red  |  /wall/blue")
	print(f"  Control Studio         : http://{lan_ip}:{port}/studio")
	print("  Press Ctrl+C to stop.")
	print("=" * 72, flush=True)

	import uvicorn

	def _shutdown(_signum, _frame):
		raise KeyboardInterrupt()

	signal.signal(signal.SIGTERM, _shutdown)

	try:
		uvicorn.run(
			"backend.api:app",
			host=host,
			port=port,
			log_level=log_level if log_level in ("critical", "error", "warning", "info", "debug") else "info",
			access_log=(log_level == "debug"),
			timeout_graceful_shutdown=3,
		)
	except KeyboardInterrupt:
		pass
	finally:
		if vite_proc is not None and vite_proc.poll() is None:
			if sys.platform.startswith("win"):
				subprocess.run(["taskkill", "/F", "/T", "/PID", str(vite_proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
			else:
				vite_proc.terminate()
				try:
					vite_proc.wait(timeout=4)
				except subprocess.TimeoutExpired:
					vite_proc.kill()
		time.sleep(0.1)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
