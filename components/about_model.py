"""About the Model page displaying ML methodology, metrics, and limitations."""

from __future__ import annotations

import html
import json
import logging
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import EVALUATION_REPORT_PATH, MAIN_DISCLAIMER, SYMPTOM_DISPLAY_NAMES

logger = logging.getLogger(__name__)


def load_evaluation_report() -> Optional[Dict[str, Any]]:
    """Load the persisted model evaluation report JSON if available."""
    if not EVALUATION_REPORT_PATH.exists():
        return None
    try:
        with EVALUATION_REPORT_PATH.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        logger.exception("Failed to read evaluation report at %s", EVALUATION_REPORT_PATH)
        return None


def render_about_model() -> None:
    """Render architecture details, synthetic data methodology, and actual test metrics."""
    st.markdown("## About the Model")
    st.markdown(
        "Technical overview of the machine learning pipeline powering HealthTrack AI, "
        "including dataset generation, evaluation metrics on the held-out synthetic test split, "
        "and strict limitations."
    )

    report = load_evaluation_report()

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown(
            """
            <div class="ht-card">
                <div class="ht-card-title">Machine Learning Algorithm</div>
                <p class="ht-card-text">
                    HealthTrack AI uses a <strong>Scikit-learn Random Forest Classifier</strong>
                    (200 decision trees, max depth 12, balanced class weights, fixed seed 42)
                    for multi-class classification across 12 illustrative condition categories.
                    Inference uses <code>predict_proba()</code> to rank the top three matches
                    above a configurable confidence threshold (20%).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="ht-card">
                <div class="ht-card-title">Synthetic Dataset & Features</div>
                <p class="ht-card-text">
                    The dataset contains <strong>900 synthetic records</strong> (75 per condition)
                    represented by <strong>20 binary symptom features</strong> (multi-hot encoded
                    as 0 or 1). Records are sampled from illustrative synthetic symptom profiles
                    with controlled random background noise and split 80/20 using stratified
                    sampling to prevent data leakage.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Model Evaluation Metrics (Held-Out Synthetic Test Split)")
    if not report:
        st.warning(
            "Evaluation report not found or unreadable. Run `python -m src.train_model` "
            "to train the model and generate `reports/model_evaluation.json`."
        )
    else:
        metrics = report.get("metrics", {})
        ds_summary = report.get("dataset_summary", {})
        st.caption(
            f"Evaluated on {ds_summary.get('test_records', 0)} unseen synthetic test records "
            f"({ds_summary.get('train_records', 0)} training records) • "
            f"Model v{report.get('model_version', '1.0.0')}"
        )

        kpi1, kpi2, kpi3, kpi4 = st.columns(4, gap="medium")
        kpis = [
            ("Accuracy", metrics.get("accuracy", 0.0)),
            ("Macro Precision", metrics.get("macro_precision", 0.0)),
            ("Macro Recall", metrics.get("macro_recall", 0.0)),
            ("Macro F1-Score", metrics.get("macro_f1", 0.0)),
        ]
        for col, (label, val) in zip([kpi1, kpi2, kpi3, kpi4], kpis):
            with col:
                st.markdown(
                    f"""
                    <div class="ht-kpi-card">
                        <div class="ht-kpi-value">{val:.1%}</div>
                        <div class="ht-kpi-label">{html.escape(label)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("### Confusion Matrix & Top Predictive Features")
        cm = report.get("confusion_matrix", [])
        labels = report.get("class_labels", [])
        if cm and labels:
            fig_cm = px.imshow(
                cm,
                x=labels,
                y=labels,
                color_continuous_scale="Blues",
                text_auto=True,
                labels=dict(x="Predicted Condition", y="True Condition", color="Count"),
            )
            fig_cm.update_layout(
                title="Test Set Confusion Matrix (180 Synthetic Records)",
                height=540,
                margin=dict(l=30, r=25, t=55, b=30),
                xaxis=dict(
                    title=dict(text="Predicted Condition", standoff=14),
                    tickangle=-35,
                    automargin=True,
                ),
                yaxis=dict(
                    title=dict(text="True Condition", standoff=20),
                    automargin=True,
                ),
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        importances = report.get("feature_importances", {})
        if importances:
            top_items = list(importances.items())[:12]
            ordered_items = list(reversed(top_items))
            feat_names = [
                SYMPTOM_DISPLAY_NAMES.get(k, k) for k, _ in ordered_items
            ]
            feat_vals = [v for _, v in ordered_items]
            fig_imp = go.Figure(
                data=[
                    go.Bar(
                        x=feat_vals,
                        y=feat_names,
                        orientation="h",
                        marker_color="#0F766E",
                    )
                ]
            )
            fig_imp.update_layout(
                title="Top 12 Feature Importances (Gini)",
                xaxis_title="Relative Importance",
                yaxis=dict(automargin=True),
                height=420,
                margin=dict(l=20, r=25, t=45, b=35),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        # Per-class classification report table
        class_report = report.get("classification_report", {})
        class_rows = []
        for label in report.get("class_labels", []):
            if label in class_report:
                row = class_report[label]
                class_rows.append(
                    {
                        "Synthetic Condition": label,
                        "Precision": round(float(row["precision"]), 3),
                        "Recall": round(float(row["recall"]), 3),
                        "F1-Score": round(float(row["f1-score"]), 3),
                        "Test Support": int(row["support"]),
                    }
                )
        if class_rows:
            st.markdown("### Per-Class Evaluation Breakdown")
            st.dataframe(
                pd.DataFrame(class_rows),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("### Model Limitations")
    limitations = (
        report.get("limitations", [])
        if report
        else [
            "Trained exclusively on synthetic mock data; not clinically validated.",
            "Experimental confidence scores are not real-world medical probabilities.",
        ]
    )
    for item in limitations:
        st.markdown(f"- {item}")

    st.markdown(
        f"""
        <div class="ht-disclaimer-box">
            <strong>Disclaimer:</strong> {html.escape(MAIN_DISCLAIMER)}
        </div>
        """,
        unsafe_allow_html=True,
    )
