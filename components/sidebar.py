"""Sidebar navigation and branding component for HealthTrack AI."""

from __future__ import annotations

import html
from typing import List

import streamlit as st

from src.config import APP_TAGLINE, APP_TITLE, MODEL_VERSION, SIDEBAR_DISCLAIMER

NAV_PAGES: List[str] = [
    "Dashboard",
    "Symptom Checker",
    "About the Model",
    "How It Works",
]


def render_sidebar() -> str:
    """Render the HealthTrack AI sidebar navigation and educational disclaimer.

    Returns:
        The currently selected page name.
    """
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Dashboard"

    with st.sidebar:
        st.markdown(
            f"""
            <div class="ht-brand-card">
                <div class="ht-brand-icon" aria-hidden="true">+</div>
                <div>
                    <div class="ht-brand-title">{html.escape(APP_TITLE)}</div>
                    <div class="ht-brand-subtitle">Symptom Intelligence Demo</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(APP_TAGLINE)
        st.markdown("### Navigation")

        selected = st.radio(
            label="Go to",
            options=NAV_PAGES,
            key="current_page",
            label_visibility="collapsed",
        )

        st.markdown(
            f"""
            <div class="ht-sidebar-disclaimer">
                <strong>Disclaimer:</strong> {html.escape(SIDEBAR_DISCLAIMER)}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.caption(f"Model v{MODEL_VERSION} • Synthetic ML Demo")

    return str(selected)
