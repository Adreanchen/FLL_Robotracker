from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Callable, Dict, List, Optional, Set
import uuid
from fastapi import WebSocket

from .config import DATA_DIR, STATE_JSON_PATH, TEAMS_TXT_PATH, settings
from .models_schema import (
	BrandingConfig,
	MatchQueueItem,
	RecordingConfig,
	TableControlMode,
	TableZoneConfig,
	TrackingSettings,
	default_dual_cam_zones,
	default_single_cam_zones,
)

logger = logging.getLogger("robotracki.state")

DEFAULT_MATCH_DURATION = 150
DEFAULT_PRE_COUNT_DURATION = 10


class MatchStateManager:
	"""
	Thread-safe, atomically persisted state store & WebSocket hub managing:
	- Active Red & Blue teams + `teams.txt` roster
	- Match Queue & Schedule (add/edit/reorder/delete/CSV+TXT import/Next Match)
	- Upgraded Match Timer (start/pause/resume/reset/+/-10s adjust/custom duration/expiry)
	- Broadcast Branding, Polygon Zones, Tracking Settings, Per-Table Modes & Recording Config
	"""

	def __init__(
		self,
		state_path: Path | None = None,
		teams_path: Path | None = None,
	):
		self._lock = threading.RLock()
		self._clients: Set[WebSocket] = set()
		self._state_path = Path(state_path or STATE_JSON_PATH)
		self._teams_path = Path(teams_path or TEAMS_TXT_PATH)

		self._on_match_start: Optional[Callable[[dict], None]] = None
		self._on_match_end: Optional[Callable[[dict], None]] = None

		self._version: int = 1
		self._team_list: List[str] = self._load_initial_team_list()

		default_red = self._team_list[0] if len(self._team_list) >= 1 else "Red Team"
		default_blue = self._team_list[1] if len(self._team_list) >= 2 else "Blue Team"

		saved = self._load_saved_state()
		self._red_team: str = str(saved.get("red") or "").strip() or default_red
		self._blue_team: str = str(saved.get("blue") or "").strip() or default_blue
		self._pre_count_enabled: bool = bool(saved.get("preCountEnabled", True))
		self._pre_count_duration: int = max(0, min(30, int(saved.get("preCountDuration", DEFAULT_PRE_COUNT_DURATION))))
		self._duration: int = max(10, min(900, int(saved.get("duration", DEFAULT_MATCH_DURATION))))

		self._timer_status: str = "idle"  # "idle" | "running" | "paused" | "finished"
		self._timer_action_id: int = 0
		self._timer_started_at: Optional[float] = None
		self._timer_paused_elapsed: float = 0.0

		# Branding
		raw_branding = saved.get("branding")
		if isinstance(raw_branding, dict):
			try:
				self._branding = BrandingConfig.model_validate(raw_branding)
			except Exception:
				self._branding = BrandingConfig()
		else:
			self._branding = BrandingConfig()

		# Match Queue
		self._match_queue: List[MatchQueueItem] = []
		raw_queue = saved.get("matchQueue")
		if isinstance(raw_queue, list):
			for item in raw_queue:
				try:
					self._match_queue.append(MatchQueueItem.model_validate(item))
				except Exception:
					continue
		self._active_match_id: Optional[str] = saved.get("activeMatchId")

		# Zones
		raw_zones = saved.get("zones")
		if isinstance(raw_zones, dict):
			try:
				self._zones = TableZoneConfig.model_validate(raw_zones)
			except Exception:
				self._zones = default_single_cam_zones()
		else:
			self._zones = default_single_cam_zones()

		# Tracking Settings
		raw_tracking = saved.get("trackingSettings")
		if isinstance(raw_tracking, dict):
			try:
				self._tracking_settings = TrackingSettings.model_validate(raw_tracking)
			except Exception:
				self._tracking_settings = TrackingSettings(
					conf_threshold=settings.yolo_conf,
					detection_fps=settings.detection_fps,
					active_model=settings.active_model,
				)
		else:
			self._tracking_settings = TrackingSettings(
				conf_threshold=settings.yolo_conf,
				detection_fps=settings.detection_fps,
				active_model=settings.active_model,
			)

		# Per-table Modes
		self._table_modes: Dict[str, TableControlMode] = {
			"red": TableControlMode(),
			"blue": TableControlMode(),
		}
		raw_modes = saved.get("tableModes")
		if isinstance(raw_modes, dict):
			for side in ("red", "blue"):
				if isinstance(raw_modes.get(side), dict):
					try:
						self._table_modes[side] = TableControlMode.model_validate(raw_modes[side])
					except Exception:
						pass

		# Recording Config
		raw_rec = saved.get("recordingConfig")
		if isinstance(raw_rec, dict):
			try:
				self._recording_config = RecordingConfig.model_validate(raw_rec)
			except Exception:
				self._recording_config = RecordingConfig()
		else:
			self._recording_config = RecordingConfig()

		# Camera Config
		raw_cam = saved.get("cameraConfig")
		if isinstance(raw_cam, dict):
			self._camera_topology: str = "dual" if raw_cam.get("topology") == "dual" else "single"
			self._primary_source = raw_cam.get("primarySource", settings.video_source)
			self._secondary_source = raw_cam.get("secondarySource", settings.secondary_video_source)
		else:
			self._camera_topology = settings.camera_topology
			self._primary_source = settings.video_source
			self._secondary_source = settings.secondary_video_source

	def set_match_hooks(
		self,
		on_match_start: Optional[Callable[[dict], None]] = None,
		on_match_end: Optional[Callable[[dict], None]] = None,
	) -> None:
		self._on_match_start = on_match_start
		self._on_match_end = on_match_end

	def _load_initial_team_list(self) -> List[str]:
		if self._teams_path.is_file():
			try:
				with self._teams_path.open("r", encoding="utf-8") as f:
					teams = self._clean_team_list(f.read().splitlines())
				if teams:
					return teams
			except Exception as exc:
				logger.warning("Failed to read teams.txt from %s: %s", self._teams_path, exc)
		return ["RoboKnights", "CyberHawks", "TechnoTitans", "BrickBuilders", "LegoWizards"]

	def _load_saved_state(self) -> dict:
		if not self._state_path.is_file():
			return {}
		try:
			with self._state_path.open("r", encoding="utf-8") as f:
				data = json.load(f)
			return data if isinstance(data, dict) else {}
		except Exception as exc:
			logger.warning("Failed to read %s: %s", self._state_path, exc)
			return {}

	def _save_state(self) -> None:
		self._state_path.parent.mkdir(parents=True, exist_ok=True)
		payload = {
			"red": self._red_team,
			"blue": self._blue_team,
			"preCountEnabled": self._pre_count_enabled,
			"preCountDuration": self._pre_count_duration,
			"duration": self._duration,
			"branding": self._branding.model_dump(),
			"matchQueue": [m.model_dump() for m in self._match_queue],
			"activeMatchId": self._active_match_id,
			"zones": self._zones.model_dump(),
			"trackingSettings": self._tracking_settings.model_dump(),
			"tableModes": {k: v.model_dump() for k, v in self._table_modes.items()},
			"recordingConfig": self._recording_config.model_dump(),
			"cameraConfig": {
				"topology": self._camera_topology,
				"primarySource": self._primary_source,
				"secondarySource": self._secondary_source,
			},
		}
		tmp_path = self._state_path.with_suffix(".json.tmp")
		try:
			with tmp_path.open("w", encoding="utf-8") as f:
				json.dump(payload, f, indent=2, ensure_ascii=False)
			os.replace(tmp_path, self._state_path)
		except Exception as exc:
			logger.warning("Failed atomic state write to %s: %s", self._state_path, exc)

	@staticmethod
	def _clean_team_list(raw_teams: List[str]) -> List[str]:
		seen = set()
		cleaned = []
		for item in raw_teams:
			if not isinstance(item, str):
				continue
			name = item.strip()
			if name and name not in seen:
				seen.add(name)
				cleaned.append(name)
		return cleaned

	def _total_countdown_seconds(self) -> int:
		pre = self._pre_count_duration if self._pre_count_enabled else 0
		return pre + self._duration

	def _current_elapsed_locked(self, now: Optional[float] = None) -> float:
		t_now = now if now is not None else time.time()
		if self._timer_status == "running" and self._timer_started_at is not None:
			return max(0.0, t_now - self._timer_started_at)
		if self._timer_status == "paused":
			return max(0.0, self._timer_paused_elapsed)
		if self._timer_status == "finished":
			return float(self._total_countdown_seconds())
		return 0.0

	def get_zones(self) -> TableZoneConfig:
		with self._lock:
			return self._zones.model_copy(deep=True)

	def get_tracking_settings(self) -> TrackingSettings:
		with self._lock:
			return self._tracking_settings.model_copy(deep=True)

	def get_table_modes(self) -> Dict[str, TableControlMode]:
		with self._lock:
			return {k: v.model_copy(deep=True) for k, v in self._table_modes.items()}

	def get_recording_config(self) -> RecordingConfig:
		with self._lock:
			return self._recording_config.model_copy(deep=True)

	def get_camera_config(self) -> dict:
		with self._lock:
			return {
				"topology": self._camera_topology,
				"primarySource": self._primary_source,
				"secondarySource": self._secondary_source,
			}

	def set_camera_config(self, topology: str, primary_source, secondary_source) -> dict:
		with self._lock:
			self._camera_topology = "dual" if topology == "dual" else "single"
			self._primary_source = primary_source
			self._secondary_source = secondary_source
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def set_zones(self, zones: TableZoneConfig) -> dict:
		with self._lock:
			self._zones = zones.model_copy(deep=True)
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def reset_zones(self, topology: str = "single") -> dict:
		with self._lock:
			self._zones = default_dual_cam_zones() if topology == "dual" else default_single_cam_zones()
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def set_tracking_settings(self, cfg: TrackingSettings) -> dict:
		with self._lock:
			self._tracking_settings = cfg.model_copy(deep=True)
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def set_table_mode(self, side: str, mode_cfg: TableControlMode) -> dict:
		if side not in ("red", "blue"):
			raise ValueError(f"Invalid table side: {side}")
		with self._lock:
			self._table_modes[side] = mode_cfg.model_copy(deep=True)
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def set_branding(self, branding: BrandingConfig) -> dict:
		with self._lock:
			self._branding = branding.model_copy(deep=True)
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def get_branding(self) -> BrandingConfig:
		with self._lock:
			return self._branding.model_copy(deep=True)

	def set_recording_config(self, cfg: RecordingConfig) -> dict:
		with self._lock:
			self._recording_config = cfg.model_copy(deep=True)
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	# -----------------------------------------------------------------------
	# Snapshot
	# -----------------------------------------------------------------------
	def get_snapshot(self) -> dict:
		with self._lock:
			now = time.time()
			elapsed = self._current_elapsed_locked(now)
			return {
				"version": self._version,
				"serverTime": now,
				"teams": {
					"red": self._red_team,
					"blue": self._blue_team,
				},
				"teamList": list(self._team_list),
				"matchQueue": [m.model_dump() for m in self._match_queue],
				"activeMatchId": self._active_match_id,
				"branding": self._branding.model_dump(),
				"videoWallFraming": self._branding.framing_mode,
				"timer": {
					"status": self._timer_status,
					"actionId": self._timer_action_id,
					"elapsed": round(elapsed, 3),
					"preCountEnabled": self._pre_count_enabled,
					"preCountDuration": self._pre_count_duration,
					"duration": self._duration,
					"totalDuration": self._total_countdown_seconds(),
				},
				"zones": self._zones.model_dump(),
				"trackingSettings": self._tracking_settings.model_dump(),
				"tableModes": {k: v.model_dump() for k, v in self._table_modes.items()},
				"recordingConfig": self._recording_config.model_dump(),
				"cameraConfig": {
					"topology": self._camera_topology,
					"primarySource": str(self._primary_source) if self._primary_source is not None else "",
					"secondarySource": str(self._secondary_source) if self._secondary_source is not None else "",
				},
			}

	# -----------------------------------------------------------------------
	# Teams & Roster
	# -----------------------------------------------------------------------
	def set_teams(self, red: str, blue: str) -> dict:
		with self._lock:
			self._red_team = (red or "").strip() or "Red Team"
			self._blue_team = (blue or "").strip() or "Blue Team"
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def swap_teams(self) -> dict:
		with self._lock:
			self._red_team, self._blue_team = self._blue_team, self._red_team
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def set_team_list(self, teams: List[str]) -> dict:
		cleaned = self._clean_team_list(teams)
		if not cleaned:
			raise ValueError("Please provide at least one team name.")
		with self._lock:
			self._team_list = cleaned
			try:
				self._teams_path.parent.mkdir(parents=True, exist_ok=True)
				with self._teams_path.open("w", encoding="utf-8") as f:
					f.write("\n".join(cleaned) + "\n")
			except Exception as exc:
				logger.warning("Failed to write %s: %s", self._teams_path, exc)

			if self._red_team == "Red Team" and len(cleaned) >= 1:
				self._red_team = cleaned[0]
			if self._blue_team == "Blue Team" and len(cleaned) >= 2:
				self._blue_team = cleaned[1]
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	# -----------------------------------------------------------------------
	# Match Queue & Schedule
	# -----------------------------------------------------------------------
	def add_match(self, red: str, blue: str, round_label: str = "", notes: str = "") -> dict:
		item = MatchQueueItem(
			id=uuid.uuid4().hex[:10],
			red=(red or "").strip() or "Red Team",
			blue=(blue or "").strip() or "Blue Team",
			round_label=(round_label or "").strip(),
			notes=(notes or "").strip(),
		)
		with self._lock:
			self._match_queue.append(item)
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def update_match(self, match_id: str, red: str, blue: str, round_label: str = "", notes: str = "") -> dict:
		with self._lock:
			for idx, item in enumerate(self._match_queue):
				if item.id == match_id:
					self._match_queue[idx] = MatchQueueItem(
						id=item.id,
						red=(red or "").strip() or item.red,
						blue=(blue or "").strip() or item.blue,
						round_label=(round_label or "").strip(),
						notes=(notes or "").strip(),
					)
					self._version += 1
					self._save_state()
					return self.get_snapshot()
		raise KeyError(f"Match not found: {match_id}")

	def delete_match(self, match_id: str) -> dict:
		with self._lock:
			new_q = [m for m in self._match_queue if m.id != match_id]
			if len(new_q) == len(self._match_queue):
				raise KeyError(f"Match not found: {match_id}")
			self._match_queue = new_q
			if self._active_match_id == match_id:
				self._active_match_id = None
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def reorder_matches(self, match_ids: List[str]) -> dict:
		with self._lock:
			by_id = {m.id: m for m in self._match_queue}
			reordered: List[MatchQueueItem] = []
			seen = set()
			for mid in match_ids:
				if mid in by_id and mid not in seen:
					reordered.append(by_id[mid])
					seen.add(mid)
			for m in self._match_queue:
				if m.id not in seen:
					reordered.append(m)
			self._match_queue = reordered
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def load_match(self, match_id: str) -> dict:
		with self._lock:
			for m in self._match_queue:
				if m.id == match_id:
					self._active_match_id = m.id
					self._red_team = m.red
					self._blue_team = m.blue
					if m.round_label:
						self._branding = self._branding.model_copy(update={"round_label": m.round_label})
					self._version += 1
					self._save_state()
					return self.get_snapshot()
		raise KeyError(f"Match not found: {match_id}")

	def next_match(self) -> dict:
		"""Advance to the next match in the queue (or first if none active) and reset idle timer."""
		with self._lock:
			if not self._match_queue:
				raise ValueError("Match queue is empty.")
			next_idx = 0
			if self._active_match_id is not None:
				for idx, m in enumerate(self._match_queue):
					if m.id == self._active_match_id:
						next_idx = (idx + 1) % len(self._match_queue)
						break
			target = self._match_queue[next_idx]
			self._active_match_id = target.id
			self._red_team = target.red
			self._blue_team = target.blue
			if target.round_label:
				self._branding = self._branding.model_copy(update={"round_label": target.round_label})

			# Reset timer cleanly for the next match
			self._timer_status = "idle"
			self._timer_started_at = None
			self._timer_paused_elapsed = 0.0
			self._timer_action_id += 1
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def import_matches_text(self, raw_text: str, replace: bool = False) -> dict:
		"""
		Parse CSV (`Red, Blue[, Round[, Notes]]`) or TXT (`Red vs Blue`, `Red - Blue`, `Red | Blue`).
		"""
		lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip() and not ln.strip().startswith("#")]
		imported: List[MatchQueueItem] = []

		for idx, line in enumerate(lines):
			red = ""
			blue = ""
			round_label = ""
			notes = ""

			if "," in line or ";" in line:
				delim = ";" if (";" in line and "," not in line) else ","
				row = next(csv.reader(io.StringIO(line), delimiter=delim))
				if idx == 0 and len(row) >= 2 and row[0].strip().lower() in ("red", "red team", "team 1"):
					continue
				if len(row) >= 2:
					red = row[0].strip()
					blue = row[1].strip()
					round_label = row[2].strip() if len(row) >= 3 else ""
					notes = row[3].strip() if len(row) >= 4 else ""
			else:
				for sep in (" vs ", " VS ", " v ", " | ", " - "):
					if sep in line:
						parts = line.split(sep, 1)
						red = parts[0].strip()
						blue = parts[1].strip()
						break

			if red and blue:
				imported.append(
					MatchQueueItem(
						id=uuid.uuid4().hex[:10],
						red=red,
						blue=blue,
						round_label=round_label,
						notes=notes,
					)
				)

		if not imported:
			raise ValueError("No valid matches found. Use 'Red, Blue, Round' CSV or 'Red vs Blue' lines.")

		with self._lock:
			if replace:
				self._match_queue = imported
				self._active_match_id = None
			else:
				self._match_queue.extend(imported)
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	# -----------------------------------------------------------------------
	# Upgraded Match Timer
	# -----------------------------------------------------------------------
	def start_timer(self, pre_count_enabled: Optional[bool] = None) -> dict:
		fire_start_hook = False
		with self._lock:
			now = time.time()
			if self._timer_status == "running" and self._timer_started_at is not None:
				elapsed = max(0.0, now - self._timer_started_at)
				if elapsed < self._total_countdown_seconds():
					return self.get_snapshot()

			if self._timer_status == "paused":
				return self.resume_timer()

			if pre_count_enabled is not None:
				self._pre_count_enabled = bool(pre_count_enabled)
				self._save_state()

			self._timer_status = "running"
			self._timer_started_at = now
			self._timer_paused_elapsed = 0.0
			self._timer_action_id += 1
			self._version += 1
			fire_start_hook = True
			snap = self.get_snapshot()

		if fire_start_hook and self._on_match_start is not None:
			try:
				self._on_match_start(snap)
			except Exception as exc:
				logger.warning("on_match_start hook failed: %s", exc)
		return snap

	def pause_timer(self) -> dict:
		with self._lock:
			if self._timer_status != "running" or self._timer_started_at is None:
				return self.get_snapshot()
			now = time.time()
			elapsed = min(float(self._total_countdown_seconds()), max(0.0, now - self._timer_started_at))
			self._timer_paused_elapsed = elapsed
			self._timer_started_at = None
			self._timer_status = "paused"
			self._timer_action_id += 1
			self._version += 1
			return self.get_snapshot()

	def resume_timer(self) -> dict:
		with self._lock:
			if self._timer_status != "paused":
				return self.get_snapshot()
			now = time.time()
			self._timer_started_at = now - self._timer_paused_elapsed
			self._timer_status = "running"
			self._timer_action_id += 1
			self._version += 1
			return self.get_snapshot()

	def reset_timer(self) -> dict:
		with self._lock:
			was_running_or_paused = self._timer_status in ("running", "paused")
			self._timer_status = "idle"
			self._timer_started_at = None
			self._timer_paused_elapsed = 0.0
			self._timer_action_id += 1
			self._version += 1
			snap = self.get_snapshot()

		if was_running_or_paused and self._on_match_end is not None:
			try:
				self._on_match_end(snap)
			except Exception as exc:
				logger.warning("on_match_end hook failed on reset: %s", exc)
		return snap

	def adjust_timer(self, delta_seconds: int) -> dict:
		"""Add or subtract `delta_seconds` from remaining countdown time."""
		delta = int(delta_seconds)
		with self._lock:
			total = float(self._total_countdown_seconds())
			if self._timer_status == "running" and self._timer_started_at is not None:
				now = time.time()
				elapsed = max(0.0, now - self._timer_started_at)
				# Adding remaining time means reducing elapsed; subtracting remaining increases elapsed
				new_elapsed = max(0.0, min(total, elapsed - delta))
				self._timer_started_at = now - new_elapsed
				self._timer_action_id += 1
				self._version += 1
			elif self._timer_status == "paused":
				self._timer_paused_elapsed = max(0.0, min(total, self._timer_paused_elapsed - delta))
				self._timer_action_id += 1
				self._version += 1
			else:
				# When idle, adjust the match duration itself
				self._duration = max(10, min(900, self._duration + delta))
				self._timer_action_id += 1
				self._version += 1
				self._save_state()
			return self.get_snapshot()

	def set_timer_settings(
		self,
		pre_count_enabled: Optional[bool] = None,
		duration: Optional[int] = None,
		pre_count_duration: Optional[int] = None,
	) -> dict:
		with self._lock:
			if self._timer_status in ("running", "paused"):
				return self.get_snapshot()
			if pre_count_enabled is not None:
				self._pre_count_enabled = bool(pre_count_enabled)
			if duration is not None:
				self._duration = max(10, min(900, int(duration)))
			if pre_count_duration is not None:
				self._pre_count_duration = max(0, min(30, int(pre_count_duration)))
			self._version += 1
			self._save_state()
			return self.get_snapshot()

	def check_timer_expiry(self) -> Optional[dict]:
		"""Check if a running timer has reached 0:00 and transition it to `finished`."""
		expired_snap: Optional[dict] = None
		with self._lock:
			if self._timer_status == "running" and self._timer_started_at is not None:
				elapsed = time.time() - self._timer_started_at
				if elapsed >= float(self._total_countdown_seconds()):
					self._timer_status = "finished"
					self._timer_started_at = None
					self._timer_paused_elapsed = float(self._total_countdown_seconds())
					self._timer_action_id += 1
					self._version += 1
					expired_snap = self.get_snapshot()

		if expired_snap is not None and self._on_match_end is not None:
			try:
				self._on_match_end(expired_snap)
			except Exception as exc:
				logger.warning("on_match_end hook failed on expiry: %s", exc)
		return expired_snap

	# -----------------------------------------------------------------------
	# WebSocket Hub
	# -----------------------------------------------------------------------
	async def connect(self, websocket: WebSocket) -> None:
		await websocket.accept()
		self._clients.add(websocket)
		try:
			await websocket.send_json({"type": "state", "data": self.get_snapshot()})
		except Exception:
			self._clients.discard(websocket)

	def disconnect(self, websocket: WebSocket) -> None:
		self._clients.discard(websocket)

	async def _broadcast_payload(self, payload: dict) -> None:
		stale: List[WebSocket] = []
		for client in list(self._clients):
			try:
				await client.send_json(payload)
			except Exception:
				stale.append(client)
		for client in stale:
			self._clients.discard(client)

	async def broadcast(self) -> None:
		await self._broadcast_payload({"type": "state", "data": self.get_snapshot()})

	async def broadcast_telemetry(self, telemetry: dict) -> None:
		if not self._clients:
			return
		await self._broadcast_payload({"type": "telemetry", "data": telemetry})

	async def run_timer_watcher(self) -> None:
		while True:
			await asyncio.sleep(0.25)
			expired = self.check_timer_expiry()
			if expired is not None:
				await self._broadcast_payload({"type": "state", "data": expired})
