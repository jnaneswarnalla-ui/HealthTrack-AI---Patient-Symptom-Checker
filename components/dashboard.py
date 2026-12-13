"""Home / Dashboard landing page for HealthTrack AI."""

from __future__ import annotations

import html

import streamlit as st

from src.config import (
    APP_TAGLINE,
    APP_TITLE,
    EMERGENCY_DISCLAIMER,
    MAIN_DISCLAIMER,
)


def _navigate_to_symptom_checker() -> None:
    """Switch active page to Symptom Checker via button callback."""
    st.session_state["current_page"] = "Symptom Checker"


def render_dashboard() -> None:
    """Render the HealthTrack AI welcome dashboard and workflow overview."""
    st.markdown(
        f"""
        <div class="ht-hero">
            <div class="ht-hero-badge">Educational AI/ML Healthcare Demo</div>
            <h1 class="ht-hero-title">{html.escape(APP_TITLE)}</h1>
            <p class="ht-hero-tagline">{html.escape(APP_TAGLINE)}</p>
            <p class="ht-hero-desc">
                HealthTrack AI helps you explore potential associations between common
                symptoms and illustrative condition categories using a Scikit-learn
                machine learning model trained on synthetic demonstration data.
                Prepare clearer questions before speaking with a qualified clinician.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col1, cta_col2 = st.columns([1.4, 2.6])
    with cta_col1:
        st.button(
            "Check Your Symptoms",
            type="primary",
            use_container_width=True,
            key="cta_check_symptoms",
            on_click=_navigate_to_symptom_checker,
        )
    with cta_col2:
        st.info(
            "No sign-up required. Symptom selections remain strictly in your current "
            "session unless you choose to download your summary."
        )

    st.markdown("### Key Capabilities")
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown(
            """
            <div class="ht-card">
                <div class="ht-card-icon">AI</div>
                <div class="ht-card-title">AI-Powered Analysis</div>
                <p class="ht-card-text">
                    Uses a multi-class Random Forest Classifier trained on 900 synthetic
                    symptom-condition records to surface top pattern matches.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="ht-card">
                <div class="ht-card-icon teal">20</div>
                <div class="ht-card-title">Multiple Symptom Assessment</div>
                <p class="ht-card-text">
                    Combine symptoms across General, Respiratory, Digestive, Neurological,
                    and Other categories with fast search and clear visual tagging.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="ht-card">
                <div class="ht-card-icon">3x</div>
                <div class="ht-card-title">Understandable Results</div>
                <p class="ht-card-text">
                    Displays the top three ranked condition suggestions with experimental
                    confidence bars, educational notes, and downloadable JSON/CSV summaries.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Application Workflow")
    wf1, wf2, wf3, wf4 = st.columns(4, gap="small")
    steps = [
        ("1. Select Symptoms", "Search or browse categorized symptoms and check all that apply."),
        ("2. Validate & Encode", "Inputs are verified and converted into a 20-feature binary vector."),
        ("3. ML Pattern Scoring", "The trained model ranks top synthetic condition matches above threshold."),
        ("4. Review & Consult", "Export your session summary and discuss findings with a clinician."),
    ]
    for col, (title, desc) in zip([wf1, wf2, wf3, wf4], steps):
        with col:
            st.markdown(
                f"""
                <div class="ht-card" style="min-height: 210px;">
                    <div class="ht-card-title" style="font-size:0.94rem;">{html.escape(title)}</div>
                    <p class="ht-card-text" style="font-size:0.84rem;">{html.escape(desc)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        f"""
        <div class="ht-disclaimer-box">
            <strong>Healthcare Disclaimer:</strong> {html.escape(MAIN_DISCLAIMER)}
        </div>
        <div class="ht-emergency-box">
            <strong>Emergency Notice:</strong> {html.escape(EMERGENCY_DISCLAIMER)}
        </div>
        """,
        unsafe_allow_html=True,
    )
