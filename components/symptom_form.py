"""Categorized symptom selection form with search and validation."""

from __future__ import annotations

import html
import logging
from datetime import datetime, timezone
from typing import List

import streamlit as st

from src.config import (
    DURATION_OPTIONS,
    SYMPTOM_CATEGORIES,
    SYMPTOM_DISPLAY_NAMES,
    SYMPTOM_FEATURES,
)
from src.predictor import ModelLoadError, PredictionError, SymptomPredictor
from src.preprocessing import SymptomValidationError

logger = logging.getLogger(__name__)


def _init_symptom_state() -> None:
    """Initialize symptom selection set and assessment session state."""
    if "selected_symptom_set" not in st.session_state:
        st.session_state["selected_symptom_set"] = set()
    if "symptom_duration" not in st.session_state:
        st.session_state["symptom_duration"] = "Prefer not to say"
    if "symptom_search" not in st.session_state:
        st.session_state["symptom_search"] = ""


def _toggle_symptom(symptom: str) -> None:
    """Sync checkbox toggle into the persistent selected_symptom_set."""
    selected_set = st.session_state.setdefault("selected_symptom_set", set())
    if st.session_state.get(f"chk_{symptom}", False):
        selected_set.add(symptom)
    else:
        selected_set.discard(symptom)


def clear_all_symptoms() -> None:
    """Reset all symptom selections, search query, and stored prediction results."""
    st.session_state["selected_symptom_set"] = set()
    for symptom in SYMPTOM_FEATURES:
        st.session_state[f"chk_{symptom}"] = False
    st.session_state["symptom_search"] = ""
    st.session_state["symptom_duration"] = "Prefer not to say"
    st.session_state.pop("latest_result", None)
    st.session_state.pop("latest_assessed_at", None)
    st.session_state.pop("form_error", None)


def get_selected_symptoms() -> List[str]:
    """Return canonical keys of all currently checked symptoms in canonical order."""
    selected_set = st.session_state.get("selected_symptom_set", set())
    return [symptom for symptom in SYMPTOM_FEATURES if symptom in selected_set]


def render_symptom_checker(predictor: SymptomPredictor) -> None:
    """Render the interactive Symptom Checker form and handle prediction submission."""
    _init_symptom_state()

    st.markdown("## Symptom Checker")
    st.markdown(
        "Select all symptoms you are currently experiencing. You can filter by keyword "
        "below; your checked selections are preserved across searches."
    )

    search_col, duration_col = st.columns([1.4, 1.0], gap="medium")
    with search_col:
        search_query = st.text_input(
            "Search symptoms",
            key="symptom_search",
            placeholder="Type to filter (e.g., fever, cough, headache, rash)...",
        ).strip().lower()
    with duration_col:
        st.selectbox(
            "Symptom duration (informational only)",
            options=DURATION_OPTIONS,
            key="symptom_duration",
            help=(
                "Optional context included in your downloadable summary. "
                "Not used as an input feature by the ML classifier."
            ),
        )

    st.markdown("#### Select Symptoms by Category")
    category_items = list(SYMPTOM_CATEGORIES.items())

    # Render categories in a clean 2-column responsive grid
    for idx in range(0, len(category_items), 2):
        cols = st.columns(2, gap="medium")
        for col_idx, (category_name, category_symptoms) in enumerate(
            category_items[idx : idx + 2]
        ):
            matching = [
                sym
                for sym in category_symptoms
                if not search_query
                or search_query in SYMPTOM_DISPLAY_NAMES[sym].lower()
                or search_query in category_name.lower()
            ]
            with cols[col_idx]:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="ht-category-header">{html.escape(category_name)}</div>',
                        unsafe_allow_html=True,
                    )
                    if not matching:
                        st.caption("No symptoms in this category match your search.")
                    else:
                        selected_set = st.session_state.get("selected_symptom_set", set())
                        for symptom in matching:
                            st.checkbox(
                                SYMPTOM_DISPLAY_NAMES[symptom],
                                value=(symptom in selected_set),
                                key=f"chk_{symptom}",
                                on_change=_toggle_symptom,
                                args=(symptom,),
                            )

    selected_keys = get_selected_symptoms()
    st.markdown("#### Selected Symptoms Summary")
    if selected_keys:
        pills_html = "".join(
            f'<span class="ht-pill">{html.escape(SYMPTOM_DISPLAY_NAMES[sym])}</span>'
            for sym in selected_keys
        )
        st.markdown(
            f'<div class="ht-pill-container">{pills_html}</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"{len(selected_keys)} symptom(s) selected.")
    else:
        st.info("No symptoms selected yet. Check at least one symptom above to begin.")

    btn_col1, btn_col2, _ = st.columns([1.95, 1.2, 1.35])
    with btn_col1:
        predict_clicked = st.button(
            "Predict Conditions",
            type="primary",
            use_container_width=True,
            key="btn_predict_conditions",
        )
    with btn_col2:
        st.button(
            "Clear All",
            use_container_width=True,
            key="btn_clear_all",
            on_click=clear_all_symptoms,
        )

    if predict_clicked:
        st.session_state.pop("form_error", None)
        if not selected_keys:
            st.session_state.pop("latest_result", None)
            st.error(
                "Please select at least one symptom before clicking Predict Conditions."
            )
            return

        try:
            result = predictor.predict(selected_keys)
            st.session_state["latest_result"] = result
            st.session_state["latest_assessed_at"] = datetime.now(timezone.utc)
        except SymptomValidationError as exc:
            st.session_state.pop("latest_result", None)
            st.error(f"Input validation error: {exc}")
        except ModelLoadError as exc:
            logger.error("Model loading error during prediction: %s", exc)
            st.session_state.pop("latest_result", None)
            st.error(
                "The prediction model is currently unavailable. Please verify that the "
                "trained model exists or retrain it via `python -m src.train_model`."
            )
        except PredictionError as exc:
            logger.error("Prediction pipeline error: %s", exc)
            st.session_state.pop("latest_result", None)
            st.error(
                "We could not complete the symptom evaluation safely. "
                "Please adjust your selections or try again."
            )
        except Exception:
            logger.exception("Unexpected error during symptom prediction")
            st.session_state.pop("latest_result", None)
            st.error(
                "An unexpected error occurred while processing your assessment. "
                "Please try again."
            )
