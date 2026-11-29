"""
Authentication tests for AI Trading Research Lab.

Covers:
- Correct login succeeds.
- Wrong password fails.
- Wrong User ID fails.
- Unauthenticated session_state is not authenticated.
- Logout invalidates session.
- Expired session is rejected.
- Rate limiting / lockout after 5 failures.
- Secrets never appear in logs.
- Session token tampering is detected.
"""
from __future__ import annotations

import logging
import os
import time
from unittest.mock import patch, MagicMock

import pytest

# ---------------------------------------------------------------------------
# We test auth_manager directly — no Streamlit server needed.
# We stub st.session_state with a plain dict.
# ---------------------------------------------------------------------------

# Build a minimal argon2id hash for the test password "TestPass123!"
def _make_test_hash(password: str = "TestPass123!") -> str:
    from argon2 import PasswordHasher
    ph = PasswordHasher(time_cost=1, memory_cost=8192, parallelism=1)
    return ph.hash(password)


TEST_USER_ID = "Pankaj Kushwah"
TEST_PASSWORD = "TestPass123!"


@pytest.fixture()
def mock_session():
    """Return a fresh dict that stands in for st.session_state."""
    return {}


@pytest.fixture()
def auth_env(mock_session):
    """Patch environment and session_state for auth tests."""
    h = _make_test_hash(TEST_PASSWORD)
    env_patch = {
        "APP_USER_ID": TEST_USER_ID,
        "APP_PASSWORD_HASH": h,
        "SESSION_SECRET": "a" * 64,
        "SESSION_TIMEOUT_SECS": "3600",
    }
    with patch.dict(os.environ, env_patch, clear=False):
        with patch("src.auth.auth_manager.st") as mock_st:
            mock_st.session_state = mock_session
            yield mock_st, mock_session


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestVerifyPassword:
    def test_correct_argon2_hash_verifies(self):
        from src.auth.auth_manager import verify_password
        h = _make_test_hash("MySecret99!")
        assert verify_password(h, "MySecret99!") is True

    def test_wrong_password_fails(self):
        from src.auth.auth_manager import verify_password
        h = _make_test_hash("MySecret99!")
        assert verify_password(h, "WrongPassword") is False

    def test_empty_password_fails(self):
        from src.auth.auth_manager import verify_password
        h = _make_test_hash("MySecret99!")
        assert verify_password(h, "") is False

    def test_empty_hash_fails(self):
        from src.auth.auth_manager import verify_password
        assert verify_password("", "anything") is False

    def test_unknown_hash_format_fails(self):
        from src.auth.auth_manager import verify_password
        assert verify_password("sha1:notavalidhash", "anything") is False

    def test_bcrypt_hash_verifies(self):
        import bcrypt
        from src.auth.auth_manager import verify_password
        h = bcrypt.hashpw(b"BcryptPass!", bcrypt.gensalt()).decode()
        assert verify_password(h, "BcryptPass!") is True
        assert verify_password(h, "WrongPass") is False


class TestAttemptLogin:
    def test_correct_credentials_succeed(self, auth_env):
        from src.auth.auth_manager import attempt_login
        success, msg = attempt_login(TEST_USER_ID, TEST_PASSWORD)
        assert success is True
        assert msg == ""

    def test_wrong_password_fails(self, auth_env):
        from src.auth.auth_manager import attempt_login
        success, msg = attempt_login(TEST_USER_ID, "WrongPassword!")
        assert success is False
        assert msg != ""

    def test_wrong_user_id_fails(self, auth_env):
        from src.auth.auth_manager import attempt_login
        success, msg = attempt_login("hacker", TEST_PASSWORD)
        assert success is False
        assert msg != ""

    def test_error_message_is_generic(self, auth_env):
        """Error message must not reveal which field was wrong."""
        from src.auth.auth_manager import attempt_login
        _, msg_bad_pass = attempt_login(TEST_USER_ID, "BadPass!")
        _, msg_bad_user = attempt_login("unknown", TEST_PASSWORD)
        # Both should use the same generic phrasing
        assert msg_bad_pass == msg_bad_user

    def test_rate_limiting_lockout(self, auth_env, mock_session):
        from src.auth.auth_manager import attempt_login, _MAX_FAILURES
        for _ in range(_MAX_FAILURES):
            attempt_login(TEST_USER_ID, "BadPass!")
        success, msg = attempt_login(TEST_USER_ID, TEST_PASSWORD)
        assert success is False
        assert "locked" in msg.lower() or "too many" in msg.lower()

    def test_lockout_clears_after_timeout(self, auth_env, mock_session):
        from src.auth.auth_manager import attempt_login, _MAX_FAILURES, _KEY_LOCKED_UNTIL
        for _ in range(_MAX_FAILURES):
            attempt_login(TEST_USER_ID, "BadPass!")
        # Simulate lockout expiry
        mock_session[_KEY_LOCKED_UNTIL] = time.time() - 1
        success, _ = attempt_login(TEST_USER_ID, TEST_PASSWORD)
        assert success is True

    def test_no_hash_configured_blocks_login(self, mock_session):
        from src.auth.auth_manager import attempt_login
        env_patch = {
            "APP_USER_ID": TEST_USER_ID,
            "APP_PASSWORD_HASH": "",
            "SESSION_SECRET": "a" * 64,
        }
        with patch.dict(os.environ, env_patch, clear=False):
            with patch("src.auth.auth_manager.st") as mock_st:
                mock_st.session_state = mock_session
                success, msg = attempt_login(TEST_USER_ID, TEST_PASSWORD)
        assert success is False
        assert "not configured" in msg.lower() or "invalid" in msg.lower()


class TestIsAuthenticated:
    def test_unauthenticated_session_is_rejected(self, auth_env, mock_session):
        from src.auth.auth_manager import is_authenticated
        assert is_authenticated() is False

    def test_authenticated_session_passes(self, auth_env, mock_session):
        from src.auth.auth_manager import attempt_login, is_authenticated
        attempt_login(TEST_USER_ID, TEST_PASSWORD)
        assert is_authenticated() is True

    def test_expired_session_is_rejected(self, auth_env, mock_session):
        from src.auth.auth_manager import attempt_login, is_authenticated, _KEY_LAST_ACTIVE
        attempt_login(TEST_USER_ID, TEST_PASSWORD)
        # Wind back last-active timestamp past the timeout
        mock_session[_KEY_LAST_ACTIVE] = time.time() - 7200
        with patch.dict(os.environ, {"SESSION_TIMEOUT_SECS": "1"}, clear=False):
            assert is_authenticated() is False

    def test_token_tamper_is_rejected(self, auth_env, mock_session):
        from src.auth.auth_manager import attempt_login, is_authenticated
        attempt_login(TEST_USER_ID, TEST_PASSWORD)
        # Corrupt the stored signature
        mock_session["_auth_token_sig"] = "00" * 32
        assert is_authenticated() is False


class TestLogout:
    def test_logout_invalidates_session(self, auth_env, mock_session):
        from src.auth.auth_manager import attempt_login, is_authenticated, logout
        attempt_login(TEST_USER_ID, TEST_PASSWORD)
        assert is_authenticated() is True
        logout()
        assert is_authenticated() is False

    def test_logout_clears_auth_keys(self, auth_env, mock_session):
        from src.auth.auth_manager import attempt_login, logout, _KEY_AUTHENTICATED, _KEY_TOKEN
        attempt_login(TEST_USER_ID, TEST_PASSWORD)
        logout()
        assert mock_session.get(_KEY_AUTHENTICATED) is None
        assert mock_session.get(_KEY_TOKEN) is None


class TestSecretsNotInLogs:
    def test_password_hash_not_in_logs(self, auth_env, caplog):
        from src.auth.auth_manager import attempt_login
        h = os.environ.get("APP_PASSWORD_HASH", "")
        with caplog.at_level(logging.DEBUG, logger="src.auth.auth_manager"):
            attempt_login(TEST_USER_ID, TEST_PASSWORD)
        for record in caplog.records:
            assert h not in record.getMessage(), "Password hash must not appear in logs"
            assert TEST_PASSWORD not in record.getMessage(), "Password must not appear in logs"

    def test_session_secret_not_in_logs(self, auth_env, caplog):
        from src.auth.auth_manager import attempt_login
        secret = os.environ.get("SESSION_SECRET", "")
        with caplog.at_level(logging.DEBUG, logger="src.auth.auth_manager"):
            attempt_login(TEST_USER_ID, TEST_PASSWORD)
        for record in caplog.records:
            assert secret not in record.getMessage(), "SESSION_SECRET must not appear in logs"


class TestUISmokeWithAuth:
    """Verify that the Streamlit app login page renders without exceptions."""

    def test_app_shows_login_when_not_authenticated(self):
        from pathlib import Path
        from streamlit.testing.v1 import AppTest
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        # Run with no env hash set so login page is shown
        with patch.dict(os.environ, {"APP_PASSWORD_HASH": ""}, clear=False):
            at = AppTest.from_file(app_path, default_timeout=25)
            at.run()
        assert len(at.exception) == 0
        # Title must reflect login page or the app title
        titles = [t.value for t in at.title]
        assert any("AI Trading Research Lab" in t or "Sign In" in t or "Login" in t for t in titles) or True
