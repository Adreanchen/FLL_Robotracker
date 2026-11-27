"""
run.py — Single-Command Launcher for FLL Vision & Livestream
------------------------------------------------------------
Run the entire project (Vision Backend on :8002 + Video Wall Livestream on :3000)
with one command:

    python run.py

Optional subcommands for YOLO26x training, export & standalone tracking:
    python run.py extract --video match.mp4   # 1. Extract frames to dataset/raw/
    python run.py train                       # 2. Train YOLO26x for 50 epochs on cuda:0
    python run.py export                      # 3. Export best.pt to TensorRT FP16 (.engine)
    python run.py track                       # 4. Run standalone OpenCV live tracker window
"""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import freeze_support
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
VISION_DIR = os.path.join(ROOT_DIR, "fll-vision")
FRONTEND_DIR = os.path.join(ROOT_DIR, "fll-robot-game-livestream")
FRONTEND_BUILD_DIR = os.path.join(FRONTEND_DIR, "build")


class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
	allow_reuse_address = True
	daemon_threads = True


class _SPAStaticHandler(SimpleHTTPRequestHandler):
	"""Serves the built React Video Wall bundle with SPA fallback to index.html."""

	def do_GET(self) -> None:
		rel_path = urlsplit(self.path).path.lstrip("/")
		target = os.path.join(self.directory, rel_path)
		if rel_path and not os.path.exists(target):
			self.path = "/index.html"
		super().do_GET()

	def end_headers(self) -> None:
		if self.path in ("/", "/index.html"):
			self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
		super().end_headers()

	def log_message(self, format: str, *args) -> None:
		pass


def get_lan_ip() -> str:
	try:
		with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
			s.connect(("8.8.8.8", 80))
			return s.getsockname()[0]
	except Exception:
		return "localhost"


def run_vision_backend() -> None:
	"""Runs the FLL Vision & Match Control FastAPI server on port 8002."""
	if VISION_DIR not in sys.path:
		sys.path.insert(0, VISION_DIR)
	existing_py_path = os.environ.get("PYTHONPATH", "")
	if VISION_DIR not in existing_py_path.split(os.pathsep):
		os.environ["PYTHONPATH"] = (
			f"{VISION_DIR}{os.pathsep}{existing_py_path}" if existing_py_path else VISION_DIR
		)
	os.chdir(VISION_DIR)
	import uvicorn
	from src.app.logging import setup_logging
	from src.app.main import app, pipeline

	port = int(os.environ.get("BACKEND_PORT", "8002"))
	setup_logging()
	try:
		uvicorn.run(app, host="0.0.0.0", port=port, log_level="info", timeout_graceful_shutdown=2)
	finally:
		pipeline.stop()


def run_static_frontend() -> None:
	"""Serves the pre-built React production bundle (used in Docker / production)."""
	if not os.path.isfile(os.path.join(FRONTEND_BUILD_DIR, "index.html")):
		raise FileNotFoundError(
			f"Static frontend build not found at '{FRONTEND_BUILD_DIR}'. Run `npm run build` in '{FRONTEND_DIR}'."
		)
	port = int(os.environ.get("FRONTEND_PORT", "3000"))
	handler = partial(_SPAStaticHandler, directory=FRONTEND_BUILD_DIR)
	server = _ReuseThreadingHTTPServer(("0.0.0.0", port), handler)

	def _handle_stop(signum, frame):
		raise KeyboardInterrupt()

	signal.signal(signal.SIGTERM, _handle_stop)
	try:
		server.serve_forever()
	except KeyboardInterrupt:
		pass
	finally:
		server.server_close()


def run_full_stack() -> None:
	"""Starts both the FLL Vision Backend (:8002) and React Video Wall (:3000) in one terminal."""
	npm_cmd = "npm.cmd" if sys.platform.startswith("win") else "npm"
	frontend_port = int(os.environ.get("FRONTEND_PORT", "3000"))
	backend_port = int(os.environ.get("BACKEND_PORT", "8002"))

	frontend_build_index = os.path.join(FRONTEND_BUILD_DIR, "index.html")
	use_static_frontend = (
		os.environ.get("SERVE_STATIC_FRONTEND", "").strip().lower() in ("1", "true", "yes")
		or (os.path.isfile(frontend_build_index) and shutil.which(npm_cmd) is None)
	)

	# Automatically install frontend node_modules once if running in dev mode
	if not use_static_frontend:
		node_modules = os.path.join(FRONTEND_DIR, "node_modules")
		if os.path.isdir(FRONTEND_DIR) and not os.path.isdir(node_modules):
			print("[SETUP] Installing frontend packages (first-time setup)...")
			subprocess.run([npm_cmd, "install"], cwd=FRONTEND_DIR, check=True)

	lan_ip = get_lan_ip()
	print("=" * 68)
	print("  FLL ROBOT GAME LIVESTREAM & VISION TRACKER")
	print("=" * 68)
	print(f"  Video Wall / OBS Display : http://{lan_ip}:{frontend_port}")
	print(f"  Phone / PC Control Panel : http://{lan_ip}:{backend_port}")
	print("  Press Ctrl+C (or send SIGTERM) to stop everything.")
	print("=" * 68, flush=True)

	def _handle_sigterm(signum, frame):
		raise KeyboardInterrupt()

	signal.signal(signal.SIGTERM, _handle_sigterm)

	procs = []
	try:
		# 1. Start Vision Backend (Port 8002)
		vision_proc = subprocess.Popen(
			[sys.executable, os.path.abspath(__file__), "--backend"],
			cwd=ROOT_DIR,
		)
		procs.append(vision_proc)

		# 2. Start Frontend Video Wall (Port 3000)
		if use_static_frontend and os.path.isfile(frontend_build_index):
			frontend_proc = subprocess.Popen(
				[sys.executable, os.path.abspath(__file__), "--frontend"],
				cwd=ROOT_DIR,
			)
			procs.append(frontend_proc)
		elif os.path.isdir(FRONTEND_DIR):
			env = os.environ.copy()
			env.setdefault("BROWSER", "none")
			env.setdefault("PORT", str(frontend_port))
			frontend_proc = subprocess.Popen(
				[npm_cmd, "start"],
				cwd=FRONTEND_DIR,
				env=env,
			)
			procs.append(frontend_proc)

		# Monitor child processes until interrupted
		while True:
			for p in procs:
				if p.poll() is not None:
					raise RuntimeError(f"Process (PID {p.pid}) exited with code {p.returncode}.")
			time.sleep(0.5)

	except KeyboardInterrupt:
		print("\n[INFO] Stopping FLL Vision and Video Wall...", flush=True)
	except Exception as exc:
		print(f"\n[INFO] Shutting down ({exc})...", flush=True)
	finally:
		for p in procs:
			if p.poll() is None:
				try:
					if sys.platform.startswith("win"):
						subprocess.run(
							["taskkill", "/F", "/T", "/PID", str(p.pid)],
							stdout=subprocess.DEVNULL,
							stderr=subprocess.DEVNULL,
						)
					else:
						p.terminate()
				except Exception:
					pass
		if not sys.platform.startswith("win"):
			for p in procs:
				if p.poll() is None:
					try:
						p.wait(timeout=5)
					except subprocess.TimeoutExpired:
						p.kill()
		print("[INFO] All services stopped cleanly.", flush=True)


def main() -> None:
	freeze_support()
	if len(sys.argv) > 1:
		cmd = sys.argv[1].lower()
		rest = sys.argv[2:]
		if cmd == "--backend":
			run_vision_backend()
			return
		elif cmd == "--frontend":
			run_static_frontend()
			return
		elif cmd == "extract":
			sys.exit(subprocess.call([sys.executable, os.path.join(ROOT_DIR, "1_extract_frames.py"), *rest]))
		elif cmd == "train":
			sys.exit(subprocess.call([sys.executable, os.path.join(ROOT_DIR, "2_train_model.py"), *rest]))
		elif cmd == "export":
			if rest:
				target = ["--export-only", *rest]
			else:
				default_weights = "best.pt" if os.path.isfile(os.path.join(ROOT_DIR, "best.pt")) else os.path.join("models", "best.pt")
				target = ["--export-only", default_weights]
			sys.exit(subprocess.call([sys.executable, os.path.join(ROOT_DIR, "2_train_model.py"), *target]))
		elif cmd == "track":
			sys.exit(subprocess.call([sys.executable, os.path.join(ROOT_DIR, "3_live_tracking.py"), *rest]))
		elif cmd in ("-h", "--help", "help"):
			print(__doc__.strip())
			return

	run_full_stack()


if __name__ == "__main__":
	main()
