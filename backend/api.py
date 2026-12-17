from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Dict, List, Literal, Optional
import uuid

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import FRONTEND_DIST_DIR, LOGOS_DIR, MODELS_DIR, RECORDINGS_DIR, WORKSPACE_ROOT
from .geometry import auto_detect_table_zones
from .inference import list_available_models
from .models_schema import (
	BrandingConfig,
	RecordingConfig,
	TableControlMode,
	TableZoneConfig,
	TrackingSettings,
)
from .pipeline import VisionPipeline, encode_raw_frame_jpeg
from .recorder import MultiStreamRecorder
from .security import (
	SESSION_COOKIE_NAME,
	auth_manager,
	clear_session_cookie,
	get_allowed_origins,
	get_client_ip,
	is_auth_disabled,
	rate_limiter,
	require_auth,
	require_auth_csrf,
	security_headers_middleware,
	session_manager,
	set_session_cookie,
)
from .state import MatchStateManager
from .stream import AsyncFrameBroadcaster, mjpeg_stream
from .video_source import list_video_files, probe_cameras, resolve_requested_source

logger = logging.getLogger("robotracki.api")

MAX_LOGO_BYTES = 5 * 1024 * 1024


class LoginRequest(BaseModel):
	password: str


class TeamsUpdateRequest(BaseModel):
	red: str
	blue: str


class TeamListUpdateRequest(BaseModel):
	teams: Optional[List[str]] = None
	text: Optional[str] = None


class MatchCreateRequest(BaseModel):
	red: str
	blue: str
	round_label: str = ""
	notes: str = ""


class MatchReorderRequest(BaseModel):
	ids: List[str]


class MatchImportRequest(BaseModel):
	text: str
	replace: bool = False


class TimerStartRequest(BaseModel):
	preCountEnabled: Optional[bool] = None


class TimerAdjustRequest(BaseModel):
	deltaSeconds: int = Field(..., ge=-300, le=300)


class TimerSettingsRequest(BaseModel):
	preCountEnabled: Optional[bool] = None
	duration: Optional[int] = Field(default=None, ge=10, le=900)
	preCountDuration: Optional[int] = Field(default=None, ge=0, le=30)


class SourceSelectRequest(BaseModel):
	topology: Literal["single", "dual"] = "single"
	primarySource: str
	secondarySource: Optional[str] = None


class RecordingStartRequest(BaseModel):
	channels: Optional[List[Literal["raw", "red", "blue"]]] = None
	label: str = ""


def _detect_image_extension(data: bytes) -> Optional[str]:
	if data.startswith(b"\x89PNG\r\n\x1a\n"):
		return ".png"
	if data.startswith(b"\xff\xd8\xff"):
		return ".jpg"
	if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
		return ".webp"
	if data.startswith((b"GIF87a", b"GIF89a")):
		return ".gif"
	return None


def create_app(
	state_manager: Optional[MatchStateManager] = None,
	recorder: Optional[MultiStreamRecorder] = None,
	enable_pipeline: Optional[bool] = None,
) -> FastAPI:
	sm = state_manager or MatchStateManager()
	rec = recorder or MultiStreamRecorder(RECORDINGS_DIR)

	red_broadcaster = AsyncFrameBroadcaster("red")
	blue_broadcaster = AsyncFrameBroadcaster("blue")
	red_ctrl_broadcaster = AsyncFrameBroadcaster("red_ctrl")
	blue_ctrl_broadcaster = AsyncFrameBroadcaster("blue_ctrl")
	raw_primary_broadcaster = AsyncFrameBroadcaster("raw_primary")
	raw_secondary_broadcaster = AsyncFrameBroadcaster("raw_secondary")

	cam_cfg = sm.get_camera_config()
	pipeline = VisionPipeline(
		red_broadcaster=red_broadcaster,
		blue_broadcaster=blue_broadcaster,
		red_ctrl_broadcaster=red_ctrl_broadcaster,
		blue_ctrl_broadcaster=blue_ctrl_broadcaster,
		raw_primary_broadcaster=raw_primary_broadcaster,
		raw_secondary_broadcaster=raw_secondary_broadcaster,
		initial_zones=sm.get_zones(),
		initial_settings=sm.get_tracking_settings(),
		initial_modes=sm.get_table_modes(),
		topology=cam_cfg["topology"],
		primary_source=cam_cfg["primarySource"] or 0,
		secondary_source=cam_cfg["secondarySource"] or None,
	)
	pipeline.set_recorder_hooks(
		on_raw=rec.on_raw_frame,
		on_red=rec.on_red_frame,
		on_blue=rec.on_blue_frame,
	)

	def _on_match_start(snap: dict) -> None:
		rcfg = sm.get_recording_config()
		if not rcfg.auto_record_on_match or rec.is_recording():
			return
		channels = []
		if rcfg.record_raw:
			channels.append("raw")
		if rcfg.record_red:
			channels.append("red")
		if rcfg.record_blue:
			channels.append("blue")
		if not channels:
			channels = ["raw"]
		round_lbl = snap.get("branding", {}).get("round_label", "")
		red_name = snap.get("teams", {}).get("red", "Red")
		blue_name = snap.get("teams", {}).get("blue", "Blue")
		label = f"{round_lbl}_{red_name}_vs_{blue_name}" if round_lbl else f"{red_name}_vs_{blue_name}"
		rec.start(channels=channels, label=label, match_synced=True)

	def _on_match_end(_snap: dict) -> None:
		if rec.is_match_synced():
			rec.stop()

	sm.set_match_hooks(on_match_start=_on_match_start, on_match_end=_on_match_end)

	should_run_pipeline = (
		enable_pipeline
		if enable_pipeline is not None
		else os.environ.get("ROBOTRACKI_NO_PIPELINE", "0").strip() not in ("1", "true", "yes")
	)

	@asynccontextmanager
	async def lifespan(_app: FastAPI):
		tasks: List[asyncio.Task] = []
		if should_run_pipeline:
			pipeline.start()
		tasks.append(asyncio.create_task(sm.run_timer_watcher()))

		async def _telemetry_loop():
			while True:
				await asyncio.sleep(0.5)
				telem = pipeline.get_telemetry().model_dump()
				await sm.broadcast_telemetry(telem)

		tasks.append(asyncio.create_task(_telemetry_loop()))
		try:
			yield
		finally:
			for t in tasks:
				t.cancel()
			rec.stop()
			if should_run_pipeline:
				pipeline.stop()

	app = FastAPI(title="RoboTracki v2 — FLL Vision Tracker & Broadcast Studio", lifespan=lifespan)
	app.state.state_manager = sm
	app.state.pipeline = pipeline
	app.state.recorder = rec

	app.middleware("http")(security_headers_middleware)
	app.add_middleware(
		CORSMiddleware,
		allow_origins=get_allowed_origins(),
		allow_credentials=True,
		allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
		allow_headers=["Content-Type", "X-CSRF-Token"],
	)

	assets_dir = FRONTEND_DIST_DIR / "assets"
	if assets_dir.is_dir():
		app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

	# -----------------------------------------------------------------------
	# Public Health, State, Telemetry & Video Wall MJPEG Streams
	# -----------------------------------------------------------------------
	@app.get("/api/health")
	async def health():
		eng = pipeline.engine.info()
		return {
			"ok": True,
			"backend": eng["backend"],
			"device": eng["device"],
			"model": eng["model_name"],
			"authDisabled": is_auth_disabled(),
		}

	@app.get("/api/state")
	async def get_state():
		snap = sm.get_snapshot()
		snap["recording"] = rec.status()
		return snap

	@app.get("/api/telemetry")
	async def get_telemetry():
		return pipeline.get_telemetry().model_dump()

	@app.websocket("/ws")
	async def websocket_endpoint(websocket: WebSocket):
		await sm.connect(websocket)
		try:
			while True:
				msg = await websocket.receive_text()
				if msg == "ping":
					await websocket.send_json({"type": "state", "data": sm.get_snapshot()})
		except WebSocketDisconnect:
			pass
		except Exception:
			pass
		finally:
			sm.disconnect(websocket)

	@app.get("/stream/red")
	@app.get("/video-stream/red-team")
	@app.get("/left")
	def stream_red():
		return mjpeg_stream(red_broadcaster)

	@app.get("/stream/blue")
	@app.get("/video-stream/blue-team")
	@app.get("/right")
	def stream_blue():
		return mjpeg_stream(blue_broadcaster)

	@app.get("/api/branding/logo/{filename}")
	async def get_branding_logo(filename: str):
		if "/" in filename or "\\" in filename or ".." in filename:
			raise HTTPException(status_code=400, detail="Invalid logo filename")
		logos_root = LOGOS_DIR.resolve()
		path = (logos_root / filename).resolve()
		if path.parent != logos_root or not path.is_file():
			raise HTTPException(status_code=404, detail="Logo not found")
		return FileResponse(str(path))

	# -----------------------------------------------------------------------
	# Authentication
	# -----------------------------------------------------------------------
	@app.post("/api/auth/login")
	async def auth_login(payload: LoginRequest, request: Request):
		if is_auth_disabled():
			return {"authenticated": True, "authDisabled": True, "csrfToken": "dev-disabled"}

		client_ip = get_client_ip(request)
		retry_after = rate_limiter.check(client_ip)
		if retry_after is not None:
			return JSONResponse(
				status_code=429,
				content={"detail": f"Too many login attempts. Try again in {retry_after}s."},
				headers={"Retry-After": str(retry_after)},
			)

		if not auth_manager.verify(payload.password):
			rate_limiter.record_failure(client_ip)
			raise HTTPException(status_code=401, detail="Invalid password")

		rate_limiter.reset(client_ip)
		cookie_val, csrf_token = session_manager.create_session()
		resp = JSONResponse(content={"authenticated": True, "authDisabled": False, "csrfToken": csrf_token})
		set_session_cookie(resp, cookie_val, request, max_age=session_manager.ttl_seconds)
		return resp

	@app.post("/api/auth/logout")
	async def auth_logout(request: Request):
		session_manager.revoke_cookie(request.cookies.get(SESSION_COOKIE_NAME))
		resp = JSONResponse(content={"authenticated": False})
		clear_session_cookie(resp, request)
		return resp

	@app.get("/api/auth/me")
	async def auth_me(request: Request):
		if is_auth_disabled():
			return {"authenticated": True, "authDisabled": True, "csrfToken": "dev-disabled"}
		session = session_manager.validate_cookie(request.cookies.get(SESSION_COOKIE_NAME))
		if session is None:
			return {"authenticated": False, "authDisabled": False}
		return {"authenticated": True, "authDisabled": False, "csrfToken": session["csrf_token"]}

	# -----------------------------------------------------------------------
	# Diagnostic & Calibration Control Streams (Protected)
	# -----------------------------------------------------------------------
	@app.get("/stream/red/control", dependencies=[Depends(require_auth)])
	@app.get("/video-stream/red-team/control", dependencies=[Depends(require_auth)])
	def stream_red_control():
		return mjpeg_stream(red_ctrl_broadcaster)

	@app.get("/stream/blue/control", dependencies=[Depends(require_auth)])
	@app.get("/video-stream/blue-team/control", dependencies=[Depends(require_auth)])
	def stream_blue_control():
		return mjpeg_stream(blue_ctrl_broadcaster)

	@app.get("/stream/raw/control", dependencies=[Depends(require_auth)])
	@app.get("/video-stream/raw/control", dependencies=[Depends(require_auth)])
	def stream_raw_control():
		return mjpeg_stream(raw_primary_broadcaster)

	@app.get("/stream/raw-secondary/control", dependencies=[Depends(require_auth)])
	def stream_raw_secondary_control():
		return mjpeg_stream(raw_secondary_broadcaster)

	@app.get("/api/raw-frame", dependencies=[Depends(require_auth)])
	async def get_raw_frame(channel: Literal["primary", "secondary"] = Query(default="primary")):
		frame = pipeline.get_latest_frame(channel=channel)
		if frame is None:
			raise HTTPException(status_code=503, detail="Camera feed is not ready yet.")
		jpg = encode_raw_frame_jpeg(frame, max_width=1280)
		return Response(
			content=jpg,
			media_type="image/jpeg",
			headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
		)

	# -----------------------------------------------------------------------
	# Teams & Roster
	# -----------------------------------------------------------------------
	@app.post("/api/teams", dependencies=[Depends(require_auth_csrf)])
	async def update_teams(payload: TeamsUpdateRequest):
		snap = sm.set_teams(payload.red, payload.blue)
		await sm.broadcast()
		return snap

	@app.post("/api/teams/swap", dependencies=[Depends(require_auth_csrf)])
	async def swap_teams():
		snap = sm.swap_teams()
		await sm.broadcast()
		return snap

	@app.post("/api/team-list", dependencies=[Depends(require_auth_csrf)])
	async def update_team_list(payload: TeamListUpdateRequest):
		items: List[str] = []
		if payload.teams is not None:
			items = payload.teams
		elif payload.text is not None:
			items = payload.text.splitlines()
		try:
			snap = sm.set_team_list(items)
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		await sm.broadcast()
		return snap

	# -----------------------------------------------------------------------
	# Match Queue & Schedule
	# -----------------------------------------------------------------------
	@app.post("/api/matches", dependencies=[Depends(require_auth_csrf)])
	async def add_match(payload: MatchCreateRequest):
		snap = sm.add_match(payload.red, payload.blue, payload.round_label, payload.notes)
		await sm.broadcast()
		return snap

	@app.put("/api/matches/{match_id}", dependencies=[Depends(require_auth_csrf)])
	async def update_match(match_id: str, payload: MatchCreateRequest):
		try:
			snap = sm.update_match(match_id, payload.red, payload.blue, payload.round_label, payload.notes)
		except KeyError as exc:
			raise HTTPException(status_code=404, detail=str(exc)) from exc
		await sm.broadcast()
		return snap

	@app.delete("/api/matches/{match_id}", dependencies=[Depends(require_auth_csrf)])
	async def delete_match(match_id: str):
		try:
			snap = sm.delete_match(match_id)
		except KeyError as exc:
			raise HTTPException(status_code=404, detail=str(exc)) from exc
		await sm.broadcast()
		return snap

	@app.post("/api/matches/reorder", dependencies=[Depends(require_auth_csrf)])
	async def reorder_matches(payload: MatchReorderRequest):
		snap = sm.reorder_matches(payload.ids)
		await sm.broadcast()
		return snap

	@app.post("/api/matches/{match_id}/load", dependencies=[Depends(require_auth_csrf)])
	async def load_match(match_id: str):
		try:
			snap = sm.load_match(match_id)
		except KeyError as exc:
			raise HTTPException(status_code=404, detail=str(exc)) from exc
		await sm.broadcast()
		return snap

	@app.post("/api/matches/next", dependencies=[Depends(require_auth_csrf)])
	async def next_match():
		try:
			snap = sm.next_match()
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		pipeline.reset_tracking()
		await sm.broadcast()
		return snap

	@app.post("/api/matches/import", dependencies=[Depends(require_auth_csrf)])
	async def import_matches(payload: MatchImportRequest):
		try:
			snap = sm.import_matches_text(payload.text, replace=payload.replace)
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		await sm.broadcast()
		return snap

	# -----------------------------------------------------------------------
	# Upgraded Match Timer
	# -----------------------------------------------------------------------
	@app.post("/api/timer/start", dependencies=[Depends(require_auth_csrf)])
	async def start_timer(payload: Optional[TimerStartRequest] = Body(default=None)):
		pre = payload.preCountEnabled if payload is not None else None
		snap = sm.start_timer(pre_count_enabled=pre)
		await sm.broadcast()
		return snap

	@app.post("/api/timer/pause", dependencies=[Depends(require_auth_csrf)])
	async def pause_timer():
		snap = sm.pause_timer()
		await sm.broadcast()
		return snap

	@app.post("/api/timer/resume", dependencies=[Depends(require_auth_csrf)])
	async def resume_timer():
		snap = sm.resume_timer()
		await sm.broadcast()
		return snap

	@app.post("/api/timer/reset", dependencies=[Depends(require_auth_csrf)])
	async def reset_timer():
		pipeline.reset_tracking()
		snap = sm.reset_timer()
		await sm.broadcast()
		return snap

	@app.post("/api/timer/adjust", dependencies=[Depends(require_auth_csrf)])
	async def adjust_timer(payload: TimerAdjustRequest):
		snap = sm.adjust_timer(payload.deltaSeconds)
		await sm.broadcast()
		return snap

	@app.post("/api/timer/settings", dependencies=[Depends(require_auth_csrf)])
	async def update_timer_settings(payload: TimerSettingsRequest):
		snap = sm.set_timer_settings(
			pre_count_enabled=payload.preCountEnabled,
			duration=payload.duration,
			pre_count_duration=payload.preCountDuration,
		)
		await sm.broadcast()
		return snap

	# -----------------------------------------------------------------------
	# Freeform Polygon Zones & Calibration
	# -----------------------------------------------------------------------
	@app.post("/api/zones", dependencies=[Depends(require_auth_csrf)])
	async def update_zones(payload: TableZoneConfig):
		pipeline.set_zones(payload)
		snap = sm.set_zones(payload)
		await sm.broadcast()
		return snap

	@app.post("/api/zones/auto-detect", dependencies=[Depends(require_auth_csrf)])
	async def auto_detect_zones():
		frame = pipeline.get_latest_frame("primary")
		if frame is None:
			raise HTTPException(status_code=503, detail="Camera feed is not ready yet.")
		topo = sm.get_camera_config()["topology"]
		detected = auto_detect_table_zones(frame, topology=topo)
		pipeline.set_zones(detected)
		snap = sm.set_zones(detected)
		await sm.broadcast()
		return snap

	@app.post("/api/zones/reset", dependencies=[Depends(require_auth_csrf)])
	async def reset_zones():
		topo = sm.get_camera_config()["topology"]
		snap = sm.reset_zones(topology=topo)
		pipeline.set_zones(sm.get_zones())
		await sm.broadcast()
		return snap

	# -----------------------------------------------------------------------
	# Sources (Single / Dual Camera Topology + Hot-Plug + Videos + RTSP)
	# -----------------------------------------------------------------------
	@app.get("/api/sources", dependencies=[Depends(require_auth)])
	async def list_sources(probe: bool = Query(default=True)):
		status_info = pipeline.get_source_status()
		active_specs = status_info.get("activeSpecs", [])
		active_res = status_info.get("activeResolutions", {})
		videos = await asyncio.to_thread(list_video_files, WORKSPACE_ROOT)
		cameras: List[dict] = []
		if probe:
			try:
				cameras = await asyncio.wait_for(
					asyncio.to_thread(probe_cameras, active_specs, active_res),
					timeout=4.0,
				)
			except Exception as exc:
				logger.warning("Camera probe timed out or failed: %s", exc)
		return {
			"active": status_info,
			"cameras": cameras,
			"videos": videos,
		}

	@app.post("/api/sources/select", dependencies=[Depends(require_auth_csrf)])
	async def select_sources(payload: SourceSelectRequest):
		try:
			resolved_primary = resolve_requested_source(payload.primarySource, WORKSPACE_ROOT)
			resolved_secondary = None
			if payload.topology == "dual":
				if not payload.secondarySource or not payload.secondarySource.strip():
					raise ValueError("Dual-camera mode requires a secondary source for the Blue table.")
				resolved_secondary = resolve_requested_source(payload.secondarySource, WORKSPACE_ROOT)
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc

		if rec.is_recording():
			rec.stop()

		try:
			active_status = await asyncio.to_thread(
				pipeline.switch_sources,
				payload.topology,
				resolved_primary,
				resolved_secondary,
			)
		except RuntimeError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc

		sm.set_camera_config(payload.topology, resolved_primary, resolved_secondary)
		await sm.broadcast()
		return {"ok": True, "active": active_status}

	# -----------------------------------------------------------------------
	# Tracking Settings, Per-Table Modes & Models
	# -----------------------------------------------------------------------
	@app.get("/api/models", dependencies=[Depends(require_auth)])
	async def get_models():
		return {
			"models": list_available_models(MODELS_DIR),
			"active": pipeline.engine.info(),
		}

	@app.post("/api/tracking/settings", dependencies=[Depends(require_auth_csrf)])
	async def update_tracking_settings(payload: TrackingSettings):
		try:
			engine_info = await asyncio.to_thread(pipeline.set_tracking_settings, payload)
		except (FileNotFoundError, ValueError, RuntimeError) as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		snap = sm.set_tracking_settings(payload)
		await sm.broadcast()
		return {"state": snap, "engine": engine_info}

	@app.post("/api/tracking/mode/{side}", dependencies=[Depends(require_auth_csrf)])
	async def set_table_mode(side: Literal["red", "blue"], payload: TableControlMode):
		pipeline.set_table_mode(side, payload)
		snap = sm.set_table_mode(side, payload)
		await sm.broadcast()
		return snap

	@app.post("/api/tracking/reset", dependencies=[Depends(require_auth_csrf)])
	async def reset_tracking(side: Optional[Literal["red", "blue"]] = Query(default=None)):
		pipeline.reset_tracking(side)
		return {"ok": True}

	# -----------------------------------------------------------------------
	# Broadcast Branding & Logo Upload
	# -----------------------------------------------------------------------
	@app.post("/api/branding", dependencies=[Depends(require_auth_csrf)])
	async def update_branding(payload: BrandingConfig):
		snap = sm.set_branding(payload)
		await sm.broadcast()
		return snap

	@app.post("/api/branding/logo", dependencies=[Depends(require_auth_csrf)])
	async def upload_branding_logo(request: Request):
		raw_bytes: Optional[bytes] = None
		ctype = (request.headers.get("content-type") or "").lower()

		if "application/json" in ctype:
			body = await request.json()
			data_url = str(body.get("dataUrl") or "")
			if "," in data_url and data_url.startswith("data:image/"):
				b64_part = data_url.split(",", 1)[1]
				try:
					raw_bytes = base64.b64decode(b64_part, validate=True)
				except Exception as exc:
					raise HTTPException(status_code=400, detail="Invalid base64 logo image") from exc
		elif "multipart/form-data" in ctype:
			try:
				form = await request.form()
			except Exception as exc:
				raise HTTPException(status_code=400, detail=f"Multipart upload unavailable: {exc}") from exc
			file_item = form.get("file")
			if file_item is not None and hasattr(file_item, "read"):
				raw_bytes = await file_item.read()
		elif ctype.startswith("image/"):
			raw_bytes = await request.body()

		if not raw_bytes:
			raise HTTPException(status_code=400, detail="No image payload provided")
		if len(raw_bytes) > MAX_LOGO_BYTES:
			raise HTTPException(status_code=413, detail="Logo exceeds 5 MB limit")

		ext = _detect_image_extension(raw_bytes)
		if ext is None:
			raise HTTPException(status_code=400, detail="Unsupported image format (use PNG, JPEG, WEBP, or GIF)")

		LOGOS_DIR.mkdir(parents=True, exist_ok=True)
		# Clean up previous logo file if local
		prev_branding = sm.get_branding()
		if prev_branding.logo_url and prev_branding.logo_url.startswith("/api/branding/logo/"):
			old_name = prev_branding.logo_url.rsplit("/", 1)[-1]
			old_path = (LOGOS_DIR / old_name).resolve()
			if old_path.parent == LOGOS_DIR.resolve() and old_path.is_file():
				try:
					old_path.unlink()
				except OSError:
					pass

		filename = f"event_logo_{uuid.uuid4().hex[:10]}{ext}"
		target = LOGOS_DIR / filename
		target.write_bytes(raw_bytes)

		updated = prev_branding.model_copy(update={"logo_url": f"/api/branding/logo/{filename}"})
		snap = sm.set_branding(updated)
		await sm.broadcast()
		return snap

	@app.delete("/api/branding/logo", dependencies=[Depends(require_auth_csrf)])
	async def delete_branding_logo():
		prev_branding = sm.get_branding()
		if prev_branding.logo_url and prev_branding.logo_url.startswith("/api/branding/logo/"):
			old_name = prev_branding.logo_url.rsplit("/", 1)[-1]
			old_path = (LOGOS_DIR / old_name).resolve()
			if old_path.parent == LOGOS_DIR.resolve() and old_path.is_file():
				try:
					old_path.unlink()
				except OSError:
					pass
		updated = prev_branding.model_copy(update={"logo_url": None})
		snap = sm.set_branding(updated)
		await sm.broadcast()
		return snap

	# -----------------------------------------------------------------------
	# Multi-Stream Recording & Match-Synced Auto-Record
	# -----------------------------------------------------------------------
	@app.get("/api/recordings", dependencies=[Depends(require_auth)])
	async def list_recordings():
		return {
			"status": rec.status(),
			"config": sm.get_recording_config().model_dump(),
			"files": rec.list_recordings(),
		}

	@app.post("/api/recordings/config", dependencies=[Depends(require_auth_csrf)])
	async def update_recording_config(payload: RecordingConfig):
		snap = sm.set_recording_config(payload)
		await sm.broadcast()
		return snap

	@app.post("/api/recordings/start", dependencies=[Depends(require_auth_csrf)])
	async def start_recording(payload: Optional[RecordingStartRequest] = Body(default=None)):
		rcfg = sm.get_recording_config()
		if payload and payload.channels:
			channels = list(payload.channels)
		else:
			channels = []
			if rcfg.record_raw:
				channels.append("raw")
			if rcfg.record_red:
				channels.append("red")
			if rcfg.record_blue:
				channels.append("blue")
			if not channels:
				channels = ["raw"]
		label = payload.label if payload and payload.label else "manual"
		status_data = rec.start(channels=channels, label=label, match_synced=False)
		await sm.broadcast()
		return status_data

	@app.post("/api/recordings/stop", dependencies=[Depends(require_auth_csrf)])
	async def stop_recording():
		status_data = rec.stop()
		await sm.broadcast()
		return status_data

	@app.get("/api/recordings/{filename}/download", dependencies=[Depends(require_auth)])
	async def download_recording(filename: str):
		try:
			path = rec.get_recording_path(filename)
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		except FileNotFoundError as exc:
			raise HTTPException(status_code=404, detail=str(exc)) from exc
		return FileResponse(str(path), filename=path.name, media_type="video/mp4")

	@app.delete("/api/recordings/{filename}", dependencies=[Depends(require_auth_csrf)])
	async def delete_recording(filename: str):
		try:
			rec.delete_recording(filename)
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		except FileNotFoundError as exc:
			raise HTTPException(status_code=404, detail=str(exc)) from exc
		except RuntimeError as exc:
			raise HTTPException(status_code=409, detail=str(exc)) from exc
		return {"ok": True, "files": rec.list_recordings()}

	# -----------------------------------------------------------------------
	# SPA Frontend Fallback (/, /wall, /wall/red, /wall/blue, /studio, /control)
	# -----------------------------------------------------------------------
	@app.get("/{full_path:path}", response_class=HTMLResponse)
	async def serve_spa(full_path: str):
		if full_path.startswith(("api/", "stream/", "video-stream/", "ws")):
			raise HTTPException(status_code=404, detail="Not found")
		index_path = FRONTEND_DIST_DIR / "index.html"
		if index_path.is_file():
			return HTMLResponse(
				content=index_path.read_text(encoding="utf-8"),
				headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
			)
		return HTMLResponse(
			content=(
				"<html><body style='font-family:sans-serif;background:#0f172a;color:#e2e8f0;padding:2rem'>"
				"<h1>RoboTracki v2 Backend Running</h1>"
				"<p>Frontend production bundle not built yet. Run <code>npm run build</code> inside "
				"<code>frontend/</code> or launch with <code>python run.py --dev</code>.</p>"
				"</body></html>"
			),
			status_code=200,
		)

	return app


app = create_app()
