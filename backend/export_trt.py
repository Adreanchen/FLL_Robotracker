from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .config import MODELS_DIR


def export_tensorrt(
	weights: Path | None = None,
	imgsz: int = 640,
	batch: int = 2,
	half: bool = True,
	workspace: int = 4,
) -> Path:
	"""
	Export `models/best.pt` to FP16 TensorRT `.engine` (`models/best.engine`)
	with dynamic batch=2 support for DGX Spark (GB10) and NVIDIA CUDA GPUs.
	"""
	try:
		import torch
		from ultralytics import YOLO
	except ImportError as exc:
		raise RuntimeError(
			"PyTorch and Ultralytics are required for TensorRT export. "
			"Install requirements-gpu.txt or run inside Dockerfile.dgx."
		) from exc

	if not torch.cuda.is_available():
		raise RuntimeError("CUDA GPU is not available; TensorRT .engine export requires an NVIDIA GPU.")

	src_pt = Path(weights or (MODELS_DIR / "best.pt")).resolve()
	if not src_pt.is_file():
		raise FileNotFoundError(f"PyTorch weights not found at: {src_pt}")

	print(f"[TRT] Exporting {src_pt.name} -> TensorRT FP16 engine (imgsz={imgsz}, batch={batch})...")
	model = YOLO(str(src_pt), task="detect")
	exported = Path(
		model.export(
			format="engine",
			imgsz=int(imgsz),
			half=bool(half),
			dynamic=True,
			batch=int(batch),
			workspace=int(workspace),
			device=0,
		)
	)
	target = src_pt.with_suffix(".engine")
	if exported.resolve() != target.resolve():
		target.write_bytes(exported.read_bytes())
	print(f"[TRT] Ready: {target}")
	return target


def main(argv: list[str] | None = None) -> int:
	parser = argparse.ArgumentParser(description="Export RoboTracki YOLO weights to TensorRT FP16 .engine")
	parser.add_argument("--weights", type=Path, default=MODELS_DIR / "best.pt")
	parser.add_argument("--imgsz", type=int, default=640)
	parser.add_argument("--batch", type=int, default=2)
	parser.add_argument("--fp32", action="store_true", help="Disable FP16 and export FP32")
	args = parser.parse_args(argv)
	try:
		export_tensorrt(weights=args.weights, imgsz=args.imgsz, batch=args.batch, half=not args.fp32)
		return 0
	except Exception as exc:
		print(f"[TRT ERROR] {exc}", file=sys.stderr)
		return 1


if __name__ == "__main__":
	raise SystemExit(main())
