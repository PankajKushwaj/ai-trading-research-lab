"""Login page UI for AI Trading Research Lab."""
from __future__ import annotations

import os

import streamlit as st

from config.settings import APP_NAME, APP_VERSION, THEME
from src.auth.auth_manager import attempt_login


def render_login_page() -> None:
    """Render the full-page login UI. Returns only after a successful login."""
    st.set_page_config(
        page_title=f"Login — {APP_NAME}",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    # Apply dark theme styling inline (no dependency on theme module)
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] { display: none; }
        [data-testid="collapsedControl"] { display: none; }
        .stApp { background-color: #1E2028; color: #FFFFFF; }
        .login-card {
            background: #2C2E39;
            border: 1px solid #454753;
            border-radius: 12px;
            padding: 28px 32px;
            margin-top: 32px;
            margin-bottom: 16px;
        }
        .login-title {
            color: #FFFFFF;
            font-size: 22px;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .login-sub {
            color: #D8125B;
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="login-card">
          <div class="login-title">🔐 {APP_NAME}</div>
          <div class="login-sub">Forex &amp; Gold Terminal · v{APP_VERSION}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Warn once if password hash is not configured
    if not os.environ.get("APP_PASSWORD_HASH"):
        st.warning(
            "⚠️ **Password not configured.** "
            "Run `python setup_password.py` to set your password, then restart the server."
        )

    with st.form("login_form", clear_on_submit=False):
        st.markdown("#### Sign In")
        user_id = st.text_input(
            "User ID",
            placeholder="Enter your User ID",
            autocomplete="username",
        )
        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password",
            autocomplete="current-password",
        )
        submit = st.form_submit_button("Sign In", width="stretch", type="primary")

    if submit:
        if not user_id or not password:
            st.error("Please enter your User ID and password.")
            return
        success, error_msg = attempt_login(user_id, password)
        if success:
            st.rerun()
        else:
            st.error(f"🚫 {error_msg}")
