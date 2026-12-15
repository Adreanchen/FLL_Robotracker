from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime
import hashlib
import hmac
import logging
import os
from pathlib import Path
import secrets
import socket
import threading
import time
from typing import Dict, List, Optional

from fastapi import Depends, HTTPException, Request, Response, status

from .config import DATA_DIR

logger = logging.getLogger("robotracki.security")

SESSION_COOKIE_NAME = "robotracki_session"
PBKDF2_ITERATIONS = 260_000
MAX_LOGIN_ATTEMPTS = 5
RATE_LIMIT_WINDOW_SEC = 300.0
DEFAULT_SESSION_TTL_HOURS = 12.0


def is_auth_disabled() -> bool:
	return os.environ.get("AUTH_DISABLED", "0").strip().lower() in ("1", "true", "yes")


def hash_password_pbkdf2(password: str, salt: Optional[str] = None, iterations: int = PBKDF2_ITERATIONS) -> str:
	actual_salt = salt or secrets.token_hex(16)
	dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), actual_salt.encode("utf-8"), iterations)
	return f"pbkdf2_sha256${iterations}${actual_salt}${dk.hex()}"


def verify_password_pbkdf2(password: str, encoded_hash: str) -> bool:
	try:
		algo, iter_str, salt, expected_hex = encoded_hash.split("$", 3)
		if algo != "pbkdf2_sha256":
			return False
		iterations = int(iter_str)
		dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
		return hmac.compare_digest(dk.hex(), expected_hex)
	except Exception:
		return False


def get_password_log_path() -> Path:
	raw = os.environ.get("PASSWORD_LOG_FILE", "").strip()
	if raw:
		return Path(raw)
	return DATA_DIR / "control_password.log"


class PasswordAuthManager:
	def __init__(self) -> None:
		self._encoded_hash: str = ""
		self.generated_password: Optional[str] = None
		self.reload_from_env()

	@staticmethod
	def _write_password_log(log_path: Path, generated: str) -> None:
		try:
			log_path.parent.mkdir(parents=True, exist_ok=True)
			stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
			content = (
				f"# RoboTracki v2 — Active Temporary Control Studio Password\n"
				f"# Generated at: {stamp}\n"
				f"# Set CONTROL_PASSWORD in .env to replace this with a fixed password.\n"
				f"CONTROL_PASSWORD={generated}\n"
			)
			log_path.write_text(content, encoding="utf-8")
			try:
				os.chmod(log_path, 0o600)
			except OSError:
				pass
		except OSError as exc:
			logger.warning("Failed writing password log %s: %s", log_path, exc)

	@staticmethod
	def _remove_password_log(log_path: Path) -> None:
		try:
			if log_path.is_file():
				log_path.unlink()
		except OSError:
			pass

	def reload_from_env(self) -> None:
		env_hash = os.environ.get("CONTROL_PASSWORD_HASH", "").strip()
		env_plain = os.environ.get("CONTROL_PASSWORD", "").strip()
		log_path = get_password_log_path()

		if env_hash and env_hash.startswith("pbkdf2_sha256$"):
			self._encoded_hash = env_hash
			self.generated_password = None
			self._remove_password_log(log_path)
		elif env_plain:
			self._encoded_hash = hash_password_pbkdf2(env_plain)
			self.generated_password = None
			self._remove_password_log(log_path)
		else:
			generated = secrets.token_urlsafe(12)
			self._encoded_hash = hash_password_pbkdf2(generated)
			self.generated_password = generated
			if is_auth_disabled():
				self._remove_password_log(log_path)
			else:
				self._write_password_log(log_path, generated)
				print(
					"\n" + "=" * 68 + "\n"
					"  [SECURITY] CONTROL_PASSWORD is not set in .env.\n"
					f"  [SECURITY] Temporary Control Studio password: {generated}\n"
					f"  [SECURITY] Also saved to: {log_path}\n"
					"  [SECURITY] Set CONTROL_PASSWORD in .env to keep a fixed password.\n"
					+ "=" * 68,
					flush=True,
				)
				logger.warning("Control Studio temporary password: %s (saved to %s)", generated, log_path)

	def verify(self, password: str) -> bool:
		if not isinstance(password, str) or not password:
			return False
		return verify_password_pbkdf2(password, self._encoded_hash)


class LoginRateLimiter:
	def __init__(self, max_attempts: int = MAX_LOGIN_ATTEMPTS, window_sec: float = RATE_LIMIT_WINDOW_SEC):
		self.max_attempts = max_attempts
		self.window_sec = window_sec
		self._attempts: Dict[str, deque] = defaultdict(deque)
		self._lock = threading.Lock()

	def _prune(self, dq: deque, now: float) -> None:
		cutoff = now - self.window_sec
		while dq and dq[0] < cutoff:
			dq.popleft()

	def check(self, client_ip: str) -> Optional[int]:
		now = time.monotonic()
		with self._lock:
			dq = self._attempts[client_ip]
			self._prune(dq, now)
			if len(dq) >= self.max_attempts:
				return max(1, int(round(self.window_sec - (now - dq[0]))))
		return None

	def record_failure(self, client_ip: str) -> None:
		now = time.monotonic()
		with self._lock:
			dq = self._attempts[client_ip]
			self._prune(dq, now)
			dq.append(now)

	def reset(self, client_ip: str) -> None:
		with self._lock:
			self._attempts.pop(client_ip, None)


class SessionManager:
	def __init__(self) -> None:
		raw_secret = os.environ.get("SESSION_SECRET", "").strip()
		self._secret = raw_secret.encode("utf-8") if raw_secret else secrets.token_bytes(32)
		try:
			ttl_hours = float(os.environ.get("SESSION_TTL_HOURS", str(DEFAULT_SESSION_TTL_HOURS)))
		except ValueError:
			ttl_hours = DEFAULT_SESSION_TTL_HOURS
		self.ttl_seconds = max(300, int(ttl_hours * 3600))
		self._sessions: Dict[str, dict] = {}
		self._lock = threading.Lock()

	def _sign(self, sid: str) -> str:
		return hmac.new(self._secret, sid.encode("utf-8"), hashlib.sha256).hexdigest()

	def create_session(self) -> tuple[str, str]:
		sid = secrets.token_urlsafe(24)
		csrf_token = secrets.token_urlsafe(24)
		expires_at = time.time() + self.ttl_seconds
		with self._lock:
			self._cleanup_locked()
			self._sessions[sid] = {"csrf_token": csrf_token, "expires_at": expires_at}
		return f"{sid}.{self._sign(sid)}", csrf_token

	def _cleanup_locked(self) -> None:
		now = time.time()
		expired = [k for k, v in self._sessions.items() if v["expires_at"] <= now]
		for k in expired:
			self._sessions.pop(k, None)

	def validate_cookie(self, cookie_val: Optional[str]) -> Optional[dict]:
		if not cookie_val or "." not in cookie_val:
			return None
		sid, sig = cookie_val.rsplit(".", 1)
		if not hmac.compare_digest(sig, self._sign(sid)):
			return None
		with self._lock:
			session = self._sessions.get(sid)
			if not session:
				return None
			if session["expires_at"] <= time.time():
				self._sessions.pop(sid, None)
				return None
			return {"sid": sid, "csrf_token": session["csrf_token"], "expires_at": session["expires_at"]}

	def revoke_cookie(self, cookie_val: Optional[str]) -> None:
		if not cookie_val or "." not in cookie_val:
			return
		sid, sig = cookie_val.rsplit(".", 1)
		if hmac.compare_digest(sig, self._sign(sid)):
			with self._lock:
				self._sessions.pop(sid, None)


def get_client_ip(request: Request) -> str:
	forwarded = request.headers.get("x-forwarded-for")
	if forwarded:
		return forwarded.split(",")[0].strip()
	if request.client and request.client.host:
		return request.client.host
	return "unknown"


def _detect_lan_ip() -> Optional[str]:
	try:
		with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
			s.connect(("8.8.8.8", 80))
			return s.getsockname()[0]
	except Exception:
		return None


def get_allowed_origins() -> List[str]:
	port = os.environ.get("PORT", "8000").strip() or "8000"
	dev_port = "5173"
	origins = {
		f"http://localhost:{port}",
		f"http://127.0.0.1:{port}",
		f"http://localhost:{dev_port}",
		f"http://127.0.0.1:{dev_port}",
	}
	lan_ip = _detect_lan_ip()
	if lan_ip:
		origins.add(f"http://{lan_ip}:{port}")
		origins.add(f"http://{lan_ip}:{dev_port}")
	extra = os.environ.get("ALLOWED_ORIGINS", "")
	for item in extra.split(","):
		cleaned = item.strip().rstrip("/")
		if cleaned and cleaned != "*":
			origins.add(cleaned)
	return sorted(origins)


def is_cookie_secure(request: Request) -> bool:
	env_flag = os.environ.get("COOKIE_SECURE", "").strip().lower()
	if env_flag in ("1", "true", "yes"):
		return True
	proto = request.headers.get("x-forwarded-proto", request.url.scheme)
	return str(proto).lower() == "https"


def set_session_cookie(response: Response, cookie_val: str, request: Request, max_age: int) -> None:
	response.set_cookie(
		key=SESSION_COOKIE_NAME,
		value=cookie_val,
		max_age=max_age,
		httponly=True,
		samesite="lax",
		secure=is_cookie_secure(request),
		path="/",
	)


def clear_session_cookie(response: Response, request: Request) -> None:
	response.delete_cookie(
		key=SESSION_COOKIE_NAME,
		httponly=True,
		samesite="lax",
		secure=is_cookie_secure(request),
		path="/",
	)


auth_manager = PasswordAuthManager()
session_manager = SessionManager()
rate_limiter = LoginRateLimiter()


def require_auth(request: Request) -> dict:
	if is_auth_disabled():
		return {"sid": "dev-disabled", "csrf_token": "dev-disabled", "expires_at": float("inf")}
	cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
	session = session_manager.validate_cookie(cookie_val)
	if session is None:
		raise HTTPException(
			status_code=status.HTTP_401_UNAUTHORIZED,
			detail="Authentication required",
		)
	return session


def require_auth_csrf(request: Request, session: dict = Depends(require_auth)) -> dict:
	if is_auth_disabled():
		return session
	csrf_header = request.headers.get("x-csrf-token", "")
	if not csrf_header or not hmac.compare_digest(csrf_header, session["csrf_token"]):
		raise HTTPException(
			status_code=status.HTTP_403_FORBIDDEN,
			detail="Invalid or missing CSRF token",
		)
	return session


async def security_headers_middleware(request: Request, call_next):
	response = await call_next(request)
	response.headers.setdefault(
		"Content-Security-Policy",
		"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
		"img-src 'self' data: blob:; media-src 'self' data: blob:; connect-src 'self' ws: wss:; "
		"font-src 'self' data:; frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
	)
	response.headers.setdefault("X-Content-Type-Options", "nosniff")
	response.headers.setdefault("X-Frame-Options", "DENY")
	response.headers.setdefault("Referrer-Policy", "no-referrer")
	response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
	return response
