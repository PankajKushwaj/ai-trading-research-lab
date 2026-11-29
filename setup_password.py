"""
setup_password.py — Secure password configuration for AI Trading Research Lab.

Run this script LOCALLY (on the server machine) to set your password.
Your password is NEVER sent over the network or stored in this repository.

Usage:
    python setup_password.py

The script:
1. Prompts you for a new password (input is hidden).
2. Generates an Argon2id hash of the password.
3. Writes the hash and a fresh SESSION_SECRET into your .env file.

Requirements:
- Run from E:\\trade back (the project root).
- argon2-cffi must be installed (it is included in requirements.txt).
- Never share the .env file or commit it to any repository.
"""
from __future__ import annotations

import getpass
import os
import secrets
import sys

try:
    from argon2 import PasswordHasher
except ImportError:
    print("ERROR: argon2-cffi is not installed.")
    print("Run: .venv\\Scripts\\python.exe -m pip install argon2-cffi")
    sys.exit(1)


ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
APP_USER_ID = "Pankaj Kushwah"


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
    print("=" * 60)
    print("  AI Trading Research Lab — Password Setup")
    print("=" * 60)
    print(f"  Authorised User ID: {APP_USER_ID}")
    print()

    password = getpass.getpass("  Enter new password: ")
    if not password:
        print("ERROR: Password cannot be empty.")
        sys.exit(1)
    confirm = getpass.getpass("  Confirm new password: ")
    if password != confirm:
        print("ERROR: Passwords do not match.")
        sys.exit(1)
    if len(password) < 8:
        print("WARNING: Password is very short. Consider using 12+ characters.")

    ph = PasswordHasher(
        time_cost=3,
        memory_cost=65536,   # 64 MB
        parallelism=2,
        hash_len=32,
        salt_len=16,
    )
    hashed = ph.hash(password)
    del password, confirm  # clear from local scope immediately

    env = _load_env(ENV_PATH)
    env["APP_USER_ID"] = APP_USER_ID
    env["APP_PASSWORD_HASH"] = hashed
    # Rotate SESSION_SECRET if not already set or if user wants a fresh one
    if "SESSION_SECRET" not in env or env["SESSION_SECRET"] == "<generate-a-64-hex-char-random-string>":
        env["SESSION_SECRET"] = secrets.token_hex(32)
        print("  Generated new SESSION_SECRET.")
    env.setdefault("APP_ENV", "production")
    env.setdefault("SESSION_TIMEOUT_SECS", "28800")  # 8 hours

    _write_env(ENV_PATH, env)
    print()
    print("✅  Password hash written to .env")
    print("✅  Restart the Streamlit server for changes to take effect.")
    print()
    print("NEVER share your .env file or paste its contents in chat.")
    print("=" * 60)


if __name__ == "__main__":
    main()
