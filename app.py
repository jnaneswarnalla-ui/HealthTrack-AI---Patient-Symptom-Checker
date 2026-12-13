"""HealthTrack AI – Patient Symptom Checker Streamlit entry point."""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from components.about_model import render_about_model
from components.dashboard import render_dashboard
from components.how_it_works import render_how_it_works
from components.results import render_results_section
from components.sidebar import render_sidebar
from components.symptom_form import render_symptom_checker
from src.config import APP_TITLE, MODEL_PATH, STYLES_PATH
from src.predictor import ModelLoadError, SymptomPredictor
from src.train_model import train_and_evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_custom_css(css_path: Path = STYLES_PATH) -> None:
    """Inject custom CSS theme styling into the Streamlit app."""
    if css_path.exists():
        try:
            css_content = css_path.read_text(encoding="utf-8")
            st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
        except Exception:
            logger.exception("Unable to load stylesheet from %s", css_path)


@st.cache_resource(show_spinner=False)
def get_predictor() -> SymptomPredictor:
    """Create and cache a SymptomPredictor instance with loaded model weights."""
    predictor = SymptomPredictor(model_path=MODEL_PATH)
    predictor.load_model()
    return predictor


def main() -> None:
    """Configure page layout, load resources, and route between application views."""
    st.set_page_config(
        page_title=f"{APP_TITLE} — Patient Symptom Checker",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_custom_css()
    selected_page = render_sidebar()

    if selected_page == "Dashboard":
        render_dashboard()
    elif selected_page == "Symptom Checker":
        try:
            predictor = get_predictor()
        except ModelLoadError as exc:
            st.error(
                f"Model initialization error: {exc} "
                "Run `python -m src.train_model` in your active environment and refresh, "
                "or click the button below to retrain locally."
            )
            if st.button("Retrain Model for Current Environment", type="primary", key="btn_retrain_env"):
                try:
                    with st.spinner("Training model for your current Python environment..."):
                        train_and_evaluate(force_regenerate_data=False)
                    get_predictor.clear()
                    st.success("Model retrained successfully. Reloading...")
                    st.rerun()
                except Exception:
                    logger.exception("In-app model retraining failed")
                    st.error(
                        "Automatic retraining failed. Please run `python -m src.train_model` "
                        "in your terminal and check logs."
                    )
            return
        except Exception:
            logger.exception("Unexpected failure initializing predictor")
            st.error("Unable to initialize the symptom prediction engine.")
            return

        render_symptom_checker(predictor)
        render_results_section()
    elif selected_page == "About the Model":
        render_about_model()
    elif selected_page == "How It Works":
        render_how_it_works()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
