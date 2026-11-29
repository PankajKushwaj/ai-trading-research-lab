from __future__ import annotations

import streamlit as st

from config.settings import THEME


def apply_terminal_theme() -> None:
    """Inject the mandatory Dark Grey (#2C2E39) + Fuchsia (#D8125B) terminal CSS."""
    p = THEME["primary_fuchsia"]
    bg = THEME["dark_grey"]
    card = THEME["secondary_grey"]
    white = THEME["white"]
    muted = THEME["muted_text"]
    border = THEME["border_grey"]
    green = THEME["profit_green"]
    red = THEME["loss_red"]

    css = f"""
    <style>
        .stApp {{
            background-color: {bg};
            color: {white};
        }}
        section[data-testid="stSidebar"] {{
            background-color: #23252E;
            border-right: 1px solid {border};
        }}
        section[data-testid="stSidebar"] * {{
            color: {white};
        }}
        div[data-testid="stMetric"] {{
            background-color: {card};
            border: 1px solid {border};
            border-radius: 8px;
            padding: 14px 16px;
        }}
        div[data-testid="stMetric"] label {{
            color: {muted} !important;
            font-size: 0.85rem;
        }}
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
            color: {white};
        }}
        .stButton > button[kind="primary"],
        .stDownloadButton > button {{
            background-color: {p} !important;
            color: {white} !important;
            border: none !important;
            border-radius: 6px;
            font-weight: 600;
        }}
        .stButton > button[kind="secondary"] {{
            background-color: {card} !important;
            color: {white} !important;
            border: 1px solid {border} !important;
            border-radius: 6px;
        }}
        .stTabs [aria-selected="true"] {{
            color: {white} !important;
            border-bottom: 2px solid {p} !important;
        }}
        .terminal-card {{
            background-color: {card};
            border: 1px solid {border};
            border-radius: 8px;
            padding: 16px;
            margin-bottom: 12px;
        }}
        .badge-clean {{
            background-color: {green};
            color: {white};
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .badge-warn {{
            background-color: {p};
            color: {white};
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .badge-issue {{
            background-color: {red};
            color: {white};
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 600;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
