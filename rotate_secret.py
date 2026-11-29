"""
rotate_secret.py — Rotate SESSION_SECRET (invalidates all active sessions).

Run this script locally whenever you want to force all sessions to re-login,
e.g. after a suspected compromise or password rotation.

Usage:
    python rotate_secret.py
"""
from __future__ import annotations

import os
import secrets


ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")


def _load_env(path: str) -> dict[str, str]:
    env: dict[str, str] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    env[k.strip()] = v.strip()
    return env


def _write_env(path: str, env: dict[str, str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# AI Trading Research Lab — environment secrets\n")
        f.write("# DO NOT COMMIT THIS FILE. It is listed in .gitignore.\n\n")
        for k, v in env.items():
            f.write(f"{k}={v}\n")


def main() -> None:
    print("Rotating SESSION_SECRET — all active sessions will be invalidated.")
    env = _load_env(ENV_PATH)
    env["SESSION_SECRET"] = secrets.token_hex(32)
    _write_env(ENV_PATH, env)
    print("✅  SESSION_SECRET rotated. Restart the Streamlit server.")


if __name__ == "__main__":
    main()
