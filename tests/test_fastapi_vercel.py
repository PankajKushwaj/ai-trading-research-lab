from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient

from api.auth import _FAILURE_TRACKER, COOKIE_NAME
from api.index import app


def _test_env() -> dict[str, str]:
    ph = PasswordHasher(time_cost=1, memory_cost=8192, parallelism=1)
    return {
        "APP_USER_ID": "Pankaj Kushwah",
        "APP_PASSWORD_HASH": ph.hash("TestVercelPass99!"),
        "SESSION_SECRET": "b" * 64,
        "SESSION_TIMEOUT_SECS": "3600",
        "APP_ENV": "development",
    }


@pytest.fixture()
def client():
    _FAILURE_TRACKER.clear()
    with patch.dict(os.environ, _test_env(), clear=False):
        with TestClient(app) as tc:
            yield tc
    _FAILURE_TRACKER.clear()


def test_health_public_and_all_protected_endpoints_reject_unauth(client: TestClient):
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    for method, path in [
        ("GET", "/api/auth/me"),
        ("GET", "/api/overview"),
        ("GET", "/api/instruments"),
        ("GET", "/api/datasets"),
        ("GET", "/api/candles?symbol=XAUUSD&timeframe=h1"),
        ("GET", "/api/strategies"),
        ("GET", "/api/backtests"),
        ("POST", "/api/calculators/run"),
        ("POST", "/api/correlation/analyze"),
        ("GET", "/api/reports/nonexistent/csv"),
    ]:
        res = client.request(method, path, json={})
        assert res.status_code == 401, f"Expected 401 for {method} {path}, got {res.status_code}"


def test_login_logout_rate_limit_and_cookie_flags(client: TestClient):
    # Wrong password & wrong user produce identical generic error
    r1 = client.post("/api/auth/login", json={"user_id": "Pankaj Kushwah", "password": "wrong"})
    r2 = client.post("/api/auth/login", json={"user_id": "Other User", "password": "TestVercelPass99!"})
    assert r1.status_code == 401
    assert r2.status_code == 401
    assert r1.json()["detail"] == r2.json()["detail"]

    # Rate limit after 5 total failures
    for _ in range(3):
        client.post("/api/auth/login", json={"user_id": "Pankaj Kushwah", "password": "wrong"})
    locked = client.post("/api/auth/login", json={"user_id": "Pankaj Kushwah", "password": "TestVercelPass99!"})
    assert locked.status_code == 401
    assert "too many failed attempts" in locked.json()["detail"].lower()

    # Clear tracker and verify valid login sets HttpOnly cookie
    _FAILURE_TRACKER.clear()
    ok = client.post("/api/auth/login", json={"user_id": "Pankaj Kushwah", "password": "TestVercelPass99!"})
    assert ok.status_code == 200
    assert ok.json()["user_id"] == "Pankaj Kushwah"
    set_cookie = ok.headers.get("set-cookie", "")
    assert COOKIE_NAME in set_cookie
    assert "httponly" in set_cookie.lower()

    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["authenticated"] is True

    # Logout invalidates session
    out = client.post("/api/auth/logout")
    assert out.status_code == 200
    assert client.get("/api/auth/me").status_code == 401


def test_authenticated_api_features_and_vercel_tmp_storage(client: TestClient):
    ok = client.post("/api/auth/login", json={"user_id": "Pankaj Kushwah", "password": "TestVercelPass99!"})
    assert ok.status_code == 200

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    assert "XAUUSD" in ov.json()["supported_instruments"]

    calc = client.post(
        "/api/calculators/run",
        json={
            "symbol": "XAUUSD",
            "direction": "long",
            "account_equity": 10000,
            "risk_value": 1.0,
            "entry_price": 2650.0,
            "stop_loss": 2642.0,
            "take_profit": 2670.0,
        },
    )
    assert calc.status_code == 200
    assert calc.json()["rr_ratio"] == 2.5

    candles = client.get("/api/candles?symbol=XAUUSD&timeframe=h1&limit=120")
    assert candles.status_code == 200
    c_json = candles.json()
    assert len(c_json["candles"]) == 120
    assert "sma20" in c_json["candles"][-1]
    assert "sma80" in c_json["candles"][-1]

    nl = client.post(
        "/api/strategies/ai-interpret",
        json={"description": "Buy XAUUSD M15 after sweep of PDL and FVG with 1.5 ATR stop and 2.5R TP"},
    )
    assert nl.status_code == 200
    assert "strategy_spec" in nl.json()

    # Verify VERCEL=1 ephemeral /tmp storage mode initializes cleanly without crashing
    with patch.dict(os.environ, {"VERCEL": "1"}, clear=False):
        from api.storage import get_runtime_db_and_data_mgr
        db_v, _, meta = get_runtime_db_and_data_mgr()
        assert meta["environment"] == "vercel_serverless"
        assert db_v.get_table_counts()["datasets"] == 0
