# HealthTrack AI — Screen-Share Presentation & Demo Script (5–7 Minutes)

**Recording Checklist (Submission Requirements):**
- **Length & Size:** Keep under **10 minutes** (target 5–7 minutes) and **under 250 MB** (1080p MP4 at moderate bitrate works well).
- **Webcam On:** Keep your camera overlay enabled so reviewers can see you presenting your own work.
- **Setup:** Keep the running Streamlit browser tab (`streamlit run app.py`), your code editor (`src/preprocessing.py`, `src/train_model.py`, `src/predictor.py`), and a terminal window open side-by-side.

---

## 1. Project Introduction & Problem Statement (~45 seconds)

> "Hi everyone, today I'm presenting **HealthTrack AI – Patient Symptom Checker**, an end-to-end AI/ML healthcare web application I built using Python, Streamlit, Scikit-learn, and Plotly.
>
> The problem this project addresses is straightforward: when people experience unfamiliar symptoms, they often struggle to organize what they're feeling before a doctor's visit, while generic web searches can be overwhelming or unstructured. HealthTrack AI provides a clean, structured way to select multiple symptoms and explore potential synthetic condition associations—while being completely transparent that this is an **educational demonstration built on synthetic data, not a clinical diagnostic tool**."

---

## 2. Technology Choices (~45 seconds)

> "Before walking through the app, here is why I chose each core technology:
> - **Python 3.11+ & Scikit-learn**: Standard, reliable ecosystem for tabular machine learning, stratified splitting, and multi-class `RandomForestClassifier` probability estimation.
> - **Pandas & NumPy**: Fast vectorized dataset generation, schema validation, and exact binary feature encoding.
> - **Joblib**: Clean serialization of the trained model alongside its exact training feature list and class labels so inference never suffers from column-order mismatches.
> - **Streamlit**: Allows building a responsive, multipage healthcare SaaS-style interface directly in Python with clean session-state handling and built-in file downloads.
> - **Plotly**: Interactive charts for comparing experimental model confidence scores and inspecting the evaluation confusion matrix.
> - **Pytest**: Lightweight, deterministic automated testing independent of the UI."

---

## 3. Application Dashboard Walkthrough (~45 seconds)

*(Show the **Dashboard** page in the browser.)*

> "Starting on the **Dashboard**, you can see the HealthTrack AI branding, our tagline *'Understand your symptoms. Take informed next steps.'*, and a healthcare SaaS color palette using soft blues, teal, and high-contrast typography.
>
> Notice the sidebar navigation on the left—**Dashboard**, **Symptom Checker**, **About the Model**, and **How It Works**—plus a persistent educational disclaimer. On the main page, we highlight the three core capabilities, a four-step workflow, and a prominent medical and emergency disclaimer banner. Clicking **Check Your Symptoms** takes us straight into the assessment form."

---

## 4. Symptom Selection & Error Handling Demo (~1 minute)

*(Switch to **Symptom Checker**.)*

> "Here on the **Symptom Checker** page, symptoms are organized into five intuitive categories: **General**, **Respiratory**, **Digestive**, **Neurological**, and **Other**, covering 20 binary symptom features total.
>
> First, let's verify **error handling** for empty inputs. If I click **Predict Conditions** without selecting any symptoms, the validation layer catches it immediately and displays a friendly error message—preventing invalid inputs from ever reaching the ML model.
>
> Now let's select a realistic combination. I can also use the **Search symptoms** bar—for example, typing `'fever'` to check **Fever**, clearing the search, and selecting **Chills**, **Cough**, and **Muscle pain**. Notice how my selections stay summarized as clean pill tags, and I can optionally record **Symptom duration**—which is clearly labeled as informational only for the summary export, not used by the model."

---

## 5. Prediction Results, Confidence Explanation & Export (~1 minute 15 seconds)

*(Click **Predict Conditions** and scroll to the **Assessment Results** section.)*

> "Once I click **Predict Conditions**, the app displays the **Assessment Results** section:
> - First, a summary of the selected symptoms and informational duration.
> - Next, the **top three predicted condition categories**, sorted in descending order by score, each with a visual progress bar and a short educational description.
> - Below that, an interactive **Plotly horizontal bar chart** comparing the scores.
>
> One super important point I want to emphasize: these percentages are **experimental Random Forest model confidence scores** derived from `predict_proba()` on synthetic data—they are **not** clinically validated medical probabilities or confirmed diagnoses. And if we ever pass an ambiguous input where no condition meets the 20% minimum confidence threshold, the app displays a clean *no-prediction* message instead of inventing a condition.
>
> At the bottom, users can click **Save Results (JSON)** or **Save Results (CSV)** to download a timestamped report containing their symptoms, scores, model version, and full healthcare disclaimer—with zero personal data stored permanently on a server. Clicking **Start New Assessment** resets the entire session cleanly."

---

## 6. ML Architecture, Dataset, Training & Evaluation (~1 minute 15 seconds)

*(Navigate to the **About the Model** page in the browser.)*

> "Switching to **About the Model**, everything here is backed by our actual training artifacts—nothing is hardcoded.
>
> Let's talk about how the ML pipeline works:
> - **Synthetic Dataset**: `src/data_generator.py` generates **900 synthetic records**—75 per class across **12 illustrative conditions** like Influenza, Common Cold, Migraine, Gastroenteritis, Bronchitis, and Dermatitis—using a fixed random seed (`42`) and controlled background noise.
> - **Training & Evaluation**: Running `python -m src.train_model` performs a **stratified 80/20 split** (720 training, 180 test records) to avoid data leakage, fits a balanced 200-tree **Random Forest Classifier**, and saves both `models/symptom_classifier.joblib` and `reports/model_evaluation.json`.
> - **Actual Metrics**: On the 180-record held-out synthetic test set, the model achieved **83.89% accuracy**, **84.32% macro precision**, **83.89% macro recall**, and **83.66% macro F1-score**. We can also inspect the **Confusion Matrix** heatmap and **Top Feature Importances** right here in the UI."

---

## 7. Core Code Walkthrough & Why It Was Built This Way (~1.5–2 minutes)

*(Switch to editor/VS Code showing `src/preprocessing.py`, `src/train_model.py`, `src/predictor.py`, and terminal.)*

> "Now let's spend a minute walking through the core backend modules and **why** I structured them this way:
> - **Decoupled Architecture (`src/` vs `components/`)**: I separated all ML and validation logic from Streamlit UI files so the pipeline can be tested deterministically with Pytest without needing a browser or Streamlit runtime.
> - **`src/preprocessing.py`**: Centralizes symptom normalization and `encode_symptoms()`, mapping display names into an exact 20-column binary `DataFrame`. Validating inputs here guarantees empty or unsupported selections fail cleanly before touching the model.
> - **`src/train_model.py`**: Uses a stratified 80/20 split with fixed seed `42` before training a balanced `RandomForestClassifier`, then saves both the model **and** `feature_names` + `class_labels` inside `symptom_classifier.joblib` so training and inference column orders can never drift apart.
> - **`src/predictor.py`**: `SymptomPredictor` safely loads the Joblib bundle (`ModelLoadError`), checks probability validity (`PredictionError`), ranks `predict_proba()` outputs descending, applies the 20% confidence threshold so weak inputs yield a clean no-prediction message instead of fabricated results, and formats JSON/CSV downloads.
> - Finally, in the terminal, running `pytest -v` executes 23 automated tests verifying all of these guarantees."

*(Run `pytest -v` or show the passing output in terminal.)*

---

## 8. Limitations, Future Improvements & Wrap-Up (~30 seconds)

> "To wrap up, while HealthTrack AI demonstrates a clean, tested ML architecture, it has clear limitations: it relies on synthetic data, doesn't account for symptom severity, vitals, or patient history, and shouldn't be used for medical decisions. In the future, this architecture could integrate probability calibration, clinical dataset validation, and SHAP explainability per prediction.
>
> Thank you for watching! All setup instructions and details are documented in `README.md`."
