from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _authenticated_session() -> dict:
    """Return a pre-authenticated session_state dict for the smoke test."""
    import hashlib
    import hmac
    import secrets as _secrets
    secret = "a" * 64
    token = _secrets.token_hex(32)
    sig = hmac.new(secret.encode(), token.encode(), hashlib.sha256).hexdigest()
    return {
        "_auth_ok": True,
        "_auth_token": token,
        "_auth_token_sig": sig,
        "_auth_last_active": time.time(),
    }


def test_app_renders_overview_and_data_manager():
    env_patch = {
        "APP_USER_ID": "Pankaj Kushwah",
        "SESSION_SECRET": "a" * 64,
        "SESSION_TIMEOUT_SECS": "86400",
    }
    with patch.dict(os.environ, env_patch, clear=False):
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        # Inject authenticated session so the test bypasses the login gate
        for k, v in _authenticated_session().items():
            at.session_state[k] = v
        at.run()
    assert len(at.exception) == 0
    assert at.title[0].value == "AI Trading Research Lab — Overview"

    # Switch through every protected page and verify no exceptions + correct title
    for page_name in (
        "AI Strategy Lab",
        "Visual Strategy Builder",
        "Python Strategy Editor",
        "Historical Data Manager",
        "Backtesting Workspace",
        "Chart Replay",
        "Trade History",
        "Trading Calculators",
        "Risk Management",
        "Correlation Dashboard",
        "Prop Firm Simulator",
        "Strategy Optimization",
        "AI Analyst",
        "Reports and Settings",
    ):
        with patch.dict(os.environ, env_patch, clear=False):
            at.sidebar.radio[0].set_value(page_name).run()
        assert len(at.exception) == 0
        assert at.title[0].value == page_name

