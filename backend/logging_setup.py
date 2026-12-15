from __future__ import annotations

import logging
import os
import sys


def setup_logging(level: str | None = None) -> None:
	"""Configure structured timestamped logging for RoboTracki v2."""
	raw_level = (level or os.environ.get("LOG_LEVEL", "info")).strip().upper()
	numeric_level = getattr(logging, raw_level, logging.INFO)

	root = logging.getLogger()
	if not root.handlers:
		handler = logging.StreamHandler(sys.stdout)
		formatter = logging.Formatter(
			fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
			datefmt="%Y-%m-%d %H:%M:%S",
		)
		handler.setFormatter(formatter)
		root.addHandler(handler)
	root.setLevel(numeric_level)

	# Suppress noisy per-request access logs unless explicitly in debug mode
	uvicorn_access = logging.getLogger("uvicorn.access")
	uvicorn_access.setLevel(logging.INFO if numeric_level <= logging.DEBUG else logging.WARNING)

	# Keep third-party HTTP/multipart chatter quiet
	for noisy in ("multipart", "urllib3", "asyncio"):
		logging.getLogger(noisy).setLevel(max(numeric_level, logging.WARNING))
