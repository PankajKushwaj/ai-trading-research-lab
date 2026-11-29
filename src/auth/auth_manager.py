"""
Authentication manager for AI Trading Research Lab.

Implements:
- Argon2id password hashing (via argon2-cffi) with bcrypt fallback.
- Secure server-side session state (Streamlit session_state).
- Login rate-limiting and temporary lockout (5 failures → 15-minute lockout).
- Configurable session inactivity timeout (default 8 hours).
- Generic error messages that never reveal which credential was wrong.
- No passwords or secrets ever appear in logs.

Environment variables (never hardcoded here):
  APP_USER_ID          – authorised user display name
  APP_PASSWORD_HASH    – Argon2id or bcrypt hash of the password
  SESSION_SECRET       – 32+ byte random hex used for HMAC session tokens
  SESSION_TIMEOUT_SECS – inactivity timeout in seconds (default 28800 = 8 h)
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import time
from typing import Any

try:
    import streamlit as st
except ImportError:  # pragma: no cover - Vercel FastAPI serverless runtime
    st = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_MAX_FAILURES = 5
_LOCKOUT_SECS = 900          # 15 minutes
_DEFAULT_TIMEOUT = 28_800    # 8 hours

# Session-state keys (all prefixed to avoid clashes)
_KEY_AUTHENTICATED = "_auth_ok"
_KEY_TOKEN = "_auth_token"
_KEY_LAST_ACTIVE = "_auth_last_active"
_KEY_FAILURES = "_auth_failures"
_KEY_LOCKED_UNTIL = "_auth_locked_until"

# ---------------------------------------------------------------------------
# Hash verification helpers
# ---------------------------------------------------------------------------

def _verify_argon2(stored_hash: str, password: str) -> bool:
    try:
        from argon2 import PasswordHasher  # type: ignore[import]
        from argon2.exceptions import VerifyMismatchError, VerificationError, InvalidHashError  # type: ignore[import]
        ph = PasswordHasher()
        try:
            return ph.verify(stored_hash, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False
    except ImportError:
        return False


def _verify_bcrypt(stored_hash: str, password: str) -> bool:
    try:
        import bcrypt  # type: ignore[import]
        return bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
    except Exception:
        return False


def verify_password(stored_hash: str, password: str) -> bool:
    """Verify *password* against a stored Argon2id or bcrypt hash.

    Auto-detects hash type by prefix ($argon2id$ or $2b$).
    Never logs the password or hash value.
    """
    if not stored_hash or not password:
        return False
    if stored_hash.startswith("$argon2"):
        return _verify_argon2(stored_hash, password)
    if stored_hash.startswith("$2b$") or stored_hash.startswith("$2a$"):
        return _verify_bcrypt(stored_hash, password)
    # Unknown format – refuse and log a warning (no secret values)
    log.warning("AUTH: Unrecognised password hash format. Update APP_PASSWORD_HASH.")
    return False


# ---------------------------------------------------------------------------
# Session token helpers
# ---------------------------------------------------------------------------

def _session_secret() -> bytes:
    """Return SESSION_SECRET as bytes; generates a temporary one if missing."""
    raw = os.environ.get("SESSION_SECRET", "")
    if not raw or len(raw) < 32:
        # Warn once per process start (no secret value in log)
        log.warning(
            "AUTH: SESSION_SECRET not set or too short. "
            "Set a 64-hex-char value in .env for persistent sessions."
        )
        return secrets.token_bytes(32)
    return raw.encode()


def _make_token() -> str:
    return secrets.token_hex(32)


def _sign_token(token: str) -> str:
    return hmac.new(_session_secret(), token.encode(), hashlib.sha256).hexdigest()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _ss() -> Any:
    """Shorthand: Streamlit session_state dict."""
    return st.session_state


def is_authenticated() -> bool:
    """Return True only if the current browser session has a valid, non-expired auth token."""
    ss = _ss()
    if not ss.get(_KEY_AUTHENTICATED):
        return False
    # Inactivity timeout
    timeout = int(os.environ.get("SESSION_TIMEOUT_SECS", _DEFAULT_TIMEOUT))
    last = ss.get(_KEY_LAST_ACTIVE, 0)
    if time.time() - last > timeout:
        _invalidate_session(ss, reason="timeout")
        return False
    # Token integrity check (guards against session-state tampering in edge cases)
    token = ss.get(_KEY_TOKEN, "")
    expected = _sign_token(token)
    stored_sig = ss.get("_auth_token_sig", "")
    if not hmac.compare_digest(expected, stored_sig):
        _invalidate_session(ss, reason="token_tamper")
        return False
    # Bump last-active timestamp
    ss[_KEY_LAST_ACTIVE] = time.time()
    return True


def attempt_login(user_id_input: str, password_input: str) -> tuple[bool, str]:
    """Validate credentials and establish a session on success.

    Returns (success: bool, error_message: str).
    Error messages are always generic to prevent user-enumeration.
    """
    ss = _ss()
    now = time.time()

    # --- Rate limiting / lockout ---
    locked_until = ss.get(_KEY_LOCKED_UNTIL, 0)
    if now < locked_until:
        remaining = int(locked_until - now)
        log.warning("AUTH: Login attempt while account locked.")
        return False, f"Too many failed attempts. Try again in {remaining // 60}m {remaining % 60}s."

    # --- Credential check ---
    expected_uid = os.environ.get("APP_USER_ID", "Pankaj Kushwah")
    stored_hash = os.environ.get("APP_PASSWORD_HASH", "")

    # Always run both checks (constant-time style: compare uid first, then hash)
    uid_ok = hmac.compare_digest(user_id_input.strip(), expected_uid.strip())
    pwd_ok = verify_password(stored_hash, password_input) if stored_hash else False

    if not (uid_ok and pwd_ok):
        failures = ss.get(_KEY_FAILURES, 0) + 1
        ss[_KEY_FAILURES] = failures
        log.warning("AUTH: Failed login attempt. Failure count: %d", failures)
        if failures >= _MAX_FAILURES:
            ss[_KEY_LOCKED_UNTIL] = now + _LOCKOUT_SECS
            ss[_KEY_FAILURES] = 0
            log.warning(
                "AUTH: Account locked for %d seconds after %d failures.",
                _LOCKOUT_SECS, _MAX_FAILURES,
            )
            return False, f"Too many failed attempts. Account locked for {_LOCKOUT_SECS // 60} minutes."
        return False, "Invalid credentials. Please check your User ID and password."

    if not stored_hash:
        log.warning("AUTH: APP_PASSWORD_HASH is not set. Run setup_password.py to configure.")
        return False, "Server not configured. Contact the administrator."

    # --- Establish session ---
    token = _make_token()
    ss[_KEY_AUTHENTICATED] = True
    ss[_KEY_TOKEN] = token
    ss["_auth_token_sig"] = _sign_token(token)
    ss[_KEY_LAST_ACTIVE] = time.time()
    ss[_KEY_FAILURES] = 0
    ss[_KEY_LOCKED_UNTIL] = 0
    log.info("AUTH: Successful login for user '%s'.", expected_uid)
    return True, ""


def logout() -> None:
    """Invalidate the current session and clear all auth state."""
    _invalidate_session(_ss(), reason="logout")
    log.info("AUTH: User logged out.")


def _invalidate_session(ss: Any, reason: str = "unknown") -> None:
    for key in (_KEY_AUTHENTICATED, _KEY_TOKEN, "_auth_token_sig", _KEY_LAST_ACTIVE):
        ss.pop(key, None)
    log.info("AUTH: Session invalidated (reason=%s).", reason)
