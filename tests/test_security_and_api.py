import base64
from pathlib import Path
from fastapi.testclient import TestClient

from backend.api import create_app
from backend.recorder import MultiStreamRecorder
from backend.security import (
	LoginRateLimiter,
	auth_manager,
	hash_password_pbkdf2,
	rate_limiter,
	verify_password_pbkdf2,
)
from backend.state import MatchStateManager


def _make_test_client(tmp_path: Path, monkeypatch, password: str = "secret123", auth_disabled: bool = False):
	monkeypatch.setenv("AUTH_DISABLED", "1" if auth_disabled else "0")
	monkeypatch.setenv("CONTROL_PASSWORD", password)
	monkeypatch.delenv("CONTROL_PASSWORD_HASH", raising=False)
	auth_manager.reload_from_env()
	rate_limiter._attempts.clear()

	sm = MatchStateManager(state_path=tmp_path / "state.json", teams_path=tmp_path / "teams.txt")
	rec = MultiStreamRecorder(tmp_path / "recordings")
	app = create_app(state_manager=sm, recorder=rec, enable_pipeline=False)
	return TestClient(app)


def test_pbkdf2_and_rate_limiter():
	h = hash_password_pbkdf2("FllTrack2026!")
	assert verify_password_pbkdf2("FllTrack2026!", h) is True
	assert verify_password_pbkdf2("wrong", h) is False

	lim = LoginRateLimiter(max_attempts=3, window_sec=60.0)
	assert lim.check("10.0.0.1") is None
	lim.record_failure("10.0.0.1")
	lim.record_failure("10.0.0.1")
	lim.record_failure("10.0.0.1")
	assert lim.check("10.0.0.1") is not None
	lim.reset("10.0.0.1")
	assert lim.check("10.0.0.1") is None


def test_auth_csrf_rate_limit_and_api_endpoints(tmp_path, monkeypatch):
	with _make_test_client(tmp_path, monkeypatch, password="test-pass") as client:
		# Public endpoints work unauthenticated and emit strict CSP allowing data: audio/img
		health = client.get("/api/health")
		assert health.status_code == 200
		csp = health.headers.get("Content-Security-Policy", "")
		assert "media-src 'self' data: blob:" in csp
		assert client.get("/api/state").status_code == 200
		assert client.get("/api/telemetry").status_code == 200

		# Protected endpoint blocked without session
		assert client.get("/api/sources").status_code == 401
		assert client.post("/api/teams", json={"red": "A", "blue": "B"}).status_code == 401

		# Brute force 5 bad logins -> 6th gets 429
		for _ in range(5):
			r = client.post("/api/auth/login", json={"password": "bad"})
			assert r.status_code == 401
		r_429 = client.post("/api/auth/login", json={"password": "bad"})
		assert r_429.status_code == 429

		# Clear rate limiter for valid login
		rate_limiter.reset("testclient")
		ok = client.post("/api/auth/login", json={"password": "test-pass"})
		assert ok.status_code == 200
		csrf = ok.json()["csrfToken"]

		# Missing CSRF -> 403
		assert client.post("/api/teams", json={"red": "A", "blue": "B"}).status_code == 403

		# With CSRF -> 200
		r_team = client.post(
			"/api/teams",
			json={"red": "Nova", "blue": "Apex"},
			headers={"X-CSRF-Token": csrf},
		)
		assert r_team.status_code == 200
		assert r_team.json()["teams"] == {"red": "Nova", "blue": "Apex"}

		# Valid PNG logo upload via JSON dataUrl
		png_1x1 = base64.b64decode(
			"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
		)
		data_url = "data:image/png;base64," + base64.b64encode(png_1x1).decode("ascii")
		r_logo = client.post(
			"/api/branding/logo",
			json={"dataUrl": data_url},
			headers={"X-CSRF-Token": csrf},
		)
		assert r_logo.status_code == 200
		logo_url = r_logo.json()["branding"]["logo_url"]
		assert logo_url.startswith("/api/branding/logo/")
		assert client.get(logo_url).status_code == 200

		# WebSocket initial state snapshot
		with client.websocket_connect("/ws") as ws:
			msg = ws.receive_json()
			assert msg["type"] == "state"
			assert msg["data"]["teams"]["red"] == "Nova"


def test_auth_disabled_mode(tmp_path, monkeypatch):
	with _make_test_client(tmp_path, monkeypatch, auth_disabled=True) as client:
		me = client.get("/api/auth/me").json()
		assert me["authenticated"] is True
		assert me["authDisabled"] is True
		r = client.post("/api/teams", json={"red": "DevRed", "blue": "DevBlue"})
		assert r.status_code == 200
		assert r.json()["teams"]["red"] == "DevRed"


def test_generated_password_written_to_log_and_cleaned_up(tmp_path, monkeypatch):
	log_file = tmp_path / "control_password.log"
	monkeypatch.setenv("PASSWORD_LOG_FILE", str(log_file))
	monkeypatch.setenv("AUTH_DISABLED", "0")
	monkeypatch.delenv("CONTROL_PASSWORD", raising=False)
	monkeypatch.delenv("CONTROL_PASSWORD_HASH", raising=False)

	auth_manager.reload_from_env()
	assert auth_manager.generated_password is not None
	assert log_file.is_file()
	text = log_file.read_text(encoding="utf-8")
	assert f"CONTROL_PASSWORD={auth_manager.generated_password}" in text

	# Configuring a fixed password cleans up the temporary password log
	monkeypatch.setenv("CONTROL_PASSWORD", "FixedEventPass99")
	auth_manager.reload_from_env()
	assert auth_manager.generated_password is None
	assert not log_file.exists()
