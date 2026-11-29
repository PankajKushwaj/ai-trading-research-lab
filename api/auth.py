"""
Stateless server-side authentication for FastAPI (Vercel & local compatible).

- Single authorized user: APP_USER_ID (default: "Pankaj Kushwah")
- Password verification: Argon2id or bcrypt via src.auth.auth_manager.verify_password
- Session management: HMAC-SHA256 signed HttpOnly cookie (no server-side RAM needed,
  works across Vercel serverless invocations)
- Rate limiting: per-IP in-memory sliding window (5 failures -> 15 min lockout)
- Generic login errors, zero secret logging
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from typing import Any

from fastapi import HTTPException, Request, Response, status

from src.auth.auth_manager import verify_password

log = logging.getLogger(__name__)

COOKIE_NAME = "trl_session"
_MAX_FAILURES = 5
_LOCKOUT_SECS = 900
_DEFAULT_TIMEOUT = 28_800

# Per-process sliding failure tracker (best-effort on serverless, strict on persistent server)
_FAILURE_TRACKER: dict[str, dict[str, Any]] = {}


def _get_secret() -> bytes:
    raw = os.environ.get("SESSION_SECRET", "")
    if not raw or len(raw) < 32:
        # Ephemeral fallback only when env var is missing (warns without leaking)
        log.warning("API_AUTH: SESSION_SECRET missing or <32 chars; using ephemeral fallback.")
        if not hasattr(_get_secret, "_ephemeral"):
            _get_secret._ephemeral = secrets.token_bytes(32)  # type: ignore[attr-defined]
        return _get_secret._ephemeral  # type: ignore[attr-defined]
    return raw.encode("utf-8")


def _b64_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64_decode(txt: str) -> bytes:
    pad = "=" * (-len(txt) % 4)
    return base64.urlsafe_b64decode(txt + pad)


def create_session_token(user_id: str) -> str:
    now = int(time.time())
    timeout = int(os.environ.get("SESSION_TIMEOUT_SECS", _DEFAULT_TIMEOUT))
    payload = {
        "uid": user_id,
        "iat": now,
        "exp": now + timeout,
        "jti": secrets.token_hex(12),
    }
    raw_b64 = _b64_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(_get_secret(), raw_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{raw_b64}.{sig}"


def verify_session_token(token: str) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    try:
        raw_b64, sig = token.split(".", 1)
        expected_sig = hmac.new(_get_secret(), raw_b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        payload = json.loads(_b64_decode(raw_b64).decode("utf-8"))
        expected_uid = os.environ.get("APP_USER_ID", "Pankaj Kushwah").strip()
        if not hmac.compare_digest(str(payload.get("uid", "")), expected_uid):
            return None
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def _client_key(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "")
    return proto == "https" or os.environ.get("APP_ENV") == "production" and os.environ.get("VERCEL") == "1"


def set_session_cookie(response: Response, request: Request, token: str) -> None:
    timeout = int(os.environ.get("SESSION_TIMEOUT_SECS", _DEFAULT_TIMEOUT))
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=timeout,
        httponly=True,
        secure=_is_https(request),
        samesite="lax",
        path="/",
    )


def clear_session_cookie(response: Response, request: Request) -> None:
    response.delete_cookie(
        key=COOKIE_NAME,
        httponly=True,
        secure=_is_https(request),
        samesite="lax",
        path="/",
    )


def authenticate_credentials(request: Request, user_id: str, password: str) -> tuple[bool, str]:
    key = _client_key(request)
    now = time.time()
    rec = _FAILURE_TRACKER.get(key, {"count": 0, "locked_until": 0.0})

    if now < rec.get("locked_until", 0.0):
        rem = int(rec["locked_until"] - now)
        return False, f"Too many failed attempts. Try again in {rem // 60}m {rem % 60}s."

    expected_uid = os.environ.get("APP_USER_ID", "Pankaj Kushwah").strip()
    stored_hash = os.environ.get("APP_PASSWORD_HASH", "")

    if not stored_hash:
        log.warning("API_AUTH: APP_PASSWORD_HASH is not configured.")
        return False, "Server authentication is not configured."

    uid_ok = hmac.compare_digest(user_id.strip(), expected_uid)
    pwd_ok = verify_password(stored_hash, password)

    if not (uid_ok and pwd_ok):
        count = int(rec.get("count", 0)) + 1
        if count >= _MAX_FAILURES:
            _FAILURE_TRACKER[key] = {"count": 0, "locked_until": now + _LOCKOUT_SECS}
            return False, f"Too many failed attempts. Account locked for {_LOCKOUT_SECS // 60} minutes."
        _FAILURE_TRACKER[key] = {"count": count, "locked_until": 0.0}
        return False, "Invalid credentials. Please check your User ID and password."

    _FAILURE_TRACKER.pop(key, None)
    return True, ""


def require_auth(request: Request) -> dict[str, Any]:
    """FastAPI dependency that enforces authenticated single-user access."""
    token = request.cookies.get(COOKIE_NAME, "")
    payload = verify_session_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    return payload
