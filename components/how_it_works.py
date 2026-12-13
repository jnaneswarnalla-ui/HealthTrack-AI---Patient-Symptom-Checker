"""How It Works educational overview page for HealthTrack AI."""

from __future__ import annotations

import html

import streamlit as st

from src.config import EMERGENCY_DISCLAIMER, MAIN_DISCLAIMER


def render_how_it_works() -> None:
    """Render step-by-step explanation of the prediction pipeline and privacy model."""
    st.markdown("## How It Works")
    st.markdown(
        "HealthTrack AI follows a transparent, modular machine learning pipeline "
        "from symptom selection to ranked educational suggestions."
    )

    stages = [
        (
            "Step 1 — Symptom Selection & Validation",
            "You choose one or more symptoms from five organized categories. Before any "
            "prediction runs, the validation layer checks that at least one valid symptom "
            "is selected and rejects unsupported inputs.",
        ),
        (
            "Step 2 — Binary Multi-Hot Feature Encoding",
            "Selected symptoms are mapped to the exact 20-feature order used during model "
            "training (<code>1</code> for selected, <code>0</code> for unselected), "
            "guaranteeing zero feature mismatch between training and inference.",
        ),
        (
            "Step 3 — Random Forest Scoring & Filtering",
            "The persisted Scikit-learn Random Forest model computes experimental "
            "scores across 12 synthetic condition categories using <code>predict_proba()</code>. "
            "Predictions are sorted descending and filtered by a 20% minimum confidence "
            "threshold; up to 3 top matches are shown.",
        ),
        (
            "Step 4 — Transparent Results & Optional Export",
            "If no condition meets the threshold, the app clearly informs you instead of "
            "fabricating a match. Results stay in session state only and can be exported "
            "as JSON or CSV with full disclaimers.",
        ),
    ]

    for idx in range(0, len(stages), 2):
        cols = st.columns(2, gap="medium")
        for col, (title, body_html) in zip(cols, stages[idx : idx + 2]):
            with col:
                st.markdown(
                    f"""
                    <div class="ht-card" style="margin-bottom: 1rem; min-height: 215px;">
                        <div class="ht-card-title">{html.escape(title)}</div>
                        <p class="ht-card-text">{body_html}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("### Privacy & Data Handling")
    st.info(
        "HealthTrack AI does not require authentication, does not store personal "
        "health records in a database, and does not transmit your inputs to external APIs. "
        "All inference runs locally in Python."
    )

    st.markdown(
        f"""
        <div class="ht-disclaimer-box">
            <strong>Important Medical Disclaimer:</strong> {html.escape(MAIN_DISCLAIMER)}
        </div>
        <div class="ht-emergency-box">
            <strong>Emergency Guidance:</strong> {html.escape(EMERGENCY_DISCLAIMER)}
        </div>
        """,
        unsafe_allow_html=True,
    )
