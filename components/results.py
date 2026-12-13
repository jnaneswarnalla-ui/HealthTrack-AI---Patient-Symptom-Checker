"""Assessment results display and downloadable export component."""

from __future__ import annotations

import html
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

import plotly.graph_objects as go
import streamlit as st

from components.symptom_form import clear_all_symptoms
from src.config import EMERGENCY_DISCLAIMER, MAIN_DISCLAIMER
from src.predictor import export_results_csv, export_results_json

logger = logging.getLogger(__name__)


def _render_confidence_chart(predictions: List[Dict[str, Any]]) -> None:
    """Render a clean Plotly horizontal bar chart of experimental confidence scores."""
    ordered = list(reversed(predictions))
    conditions = [item["condition"] for item in ordered]
    scores = [item["confidence_percent"] for item in ordered]
    colors = ["#64748B", "#0F766E", "#2563EB"][-len(ordered) :]

    fig = go.Figure(
        data=[
            go.Bar(
                x=scores,
                y=conditions,
                orientation="h",
                marker=dict(color=colors, line=dict(width=0)),
                text=[f"{s:.1f}%" for s in scores],
                textposition="outside",
                hovertemplate="%{y}: %{x:.1f}% (Experimental Score)<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(
            text="Experimental Model Confidence Comparison (Not Clinical Probabilities)",
            font=dict(size=14, color="#1E293B"),
        ),
        xaxis=dict(
            title="Experimental Score (%)",
            range=[0, 110],
            gridcolor="#E2E8F0",
            zeroline=False,
        ),
        yaxis=dict(title="", automargin=True),
        height=max(210, 68 * len(ordered) + 80),
        margin=dict(l=16, r=32, t=46, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#1E293B"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_results_section() -> None:
    """Render prediction results, visualizations, disclaimers, and export buttons."""
    result = st.session_state.get("latest_result")
    if not result:
        return

    assessed_at: datetime = st.session_state.get(
        "latest_assessed_at", datetime.now(timezone.utc)
    )
    duration: str = st.session_state.get("symptom_duration", "Prefer not to say")
    selected_labels: List[str] = result.get("selected_symptom_labels", [])
    predictions: List[Dict[str, Any]] = result.get("predictions", [])

    st.markdown("---")
    st.markdown("## Assessment Results")
    st.caption(
        f"Assessed on {assessed_at.strftime('%Y-%m-%d %H:%M UTC')} • "
        f"Model v{result.get('model_version', '1.0.0')} • "
        f"Experimental threshold: {result.get('threshold_used', 0.20):.0%}"
    )

    # Selected symptoms summary
    pills_html = "".join(
        f'<span class="ht-pill">{html.escape(label)}</span>'
        for label in selected_labels
    )
    st.markdown(
        f"""
        <div class="ht-card" style="margin-bottom: 1rem;">
            <div class="ht-card-title" style="margin-bottom: 0.4rem;">Selected Symptoms</div>
            <div class="ht-pill-container">{pills_html}</div>
            <p class="ht-card-text">
                <strong>Duration (informational only):</strong> {html.escape(duration)}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Urgent-symptom notice when high-attention symptoms are selected
    selected_keys = set(result.get("selected_symptoms", []))
    if selected_keys & {"chest_pain", "shortness_of_breath"}:
        st.markdown(
            f"""
            <div class="ht-emergency-box">
                <strong>Important Safety Notice:</strong> You selected chest pain and/or
                shortness of breath. {html.escape(EMERGENCY_DISCLAIMER)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not result.get("has_predictions") or not predictions:
        st.warning(
            result.get(
                "message",
                "The model could not generate a confident result for this symptom "
                "combination. Please adjust your selections or consult a healthcare professional.",
            )
        )
    else:
        st.markdown("### Top Potential Synthetic Condition Suggestions")
        st.caption(
            "Scores below are experimental Random Forest model confidence values on "
            "synthetic patterns — not clinically validated medical probabilities."
        )

        for idx, item in enumerate(predictions, start=1):
            condition = html.escape(item["condition"])
            pct = float(item["confidence_percent"])
            desc = html.escape(item["description"])
            bar_width = max(0.0, min(100.0, pct))
            st.markdown(
                f"""
                <div class="ht-result-card rank-{idx}">
                    <div class="ht-result-header">
                        <div class="ht-result-title">#{idx} • {condition}</div>
                        <div class="ht-score-badge">
                            Experimental Model Score: {pct:.1f}%
                        </div>
                    </div>
                    <div class="ht-progress-track">
                        <div class="ht-progress-fill" style="width: {bar_width:.1f}%;"></div>
                    </div>
                    <p class="ht-card-text">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        _render_confidence_chart(predictions)

    # Clear medical disclaimer
    st.markdown(
        f"""
        <div class="ht-disclaimer-box">
            <strong>Important Medical Disclaimer:</strong> {html.escape(MAIN_DISCLAIMER)}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Save Results & Start New Assessment actions
    st.markdown("### Save Results or Start Over")
    action_col1, action_col2, action_col3 = st.columns([1.15, 1.15, 1.2])

    timestamp_slug = assessed_at.strftime("%Y%m%d_%H%M%S")
    with action_col1:
        try:
            json_payload = export_results_json(
                prediction_result=result,
                symptom_duration=duration,
                assessed_at=assessed_at,
            )
            st.download_button(
                label="Save Results (JSON)",
                data=json_payload,
                file_name=f"healthtrack_assessment_{timestamp_slug}.json",
                mime="application/json",
                use_container_width=True,
                key="download_json_btn",
            )
        except Exception:
            logger.exception("Failed to generate JSON export")
            st.error("Unable to prepare JSON download. Please try again.")

    with action_col2:
        try:
            csv_payload = export_results_csv(
                prediction_result=result,
                symptom_duration=duration,
                assessed_at=assessed_at,
            )
            st.download_button(
                label="Save Results (CSV)",
                data=csv_payload,
                file_name=f"healthtrack_assessment_{timestamp_slug}.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_csv_btn",
            )
        except Exception:
            logger.exception("Failed to generate CSV export")
            st.error("Unable to prepare CSV download. Please try again.")

    with action_col3:
        st.button(
            "Start New Assessment",
            use_container_width=True,
            key="btn_start_new_assessment",
            on_click=clear_all_symptoms,
        )
