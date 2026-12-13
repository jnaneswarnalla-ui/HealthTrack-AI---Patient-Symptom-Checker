# HealthTrack AI — Screen-Share Presentation & Demo Script (5–7 Minutes)

**Presenter Notes:** Speak clearly and naturally at a steady pace. Keep the terminal, VS Code/editor, and running Streamlit browser tab open side-by-side so you can transition smoothly between the live app, test output, and code walkthrough.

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

## 7. Quick Code Walkthrough & Automated Tests (~1 minute)

*(Switch to editor/VS Code showing `src/preprocessing.py`, `src/predictor.py`, and terminal.)*

> "Briefly looking at the modular codebase:
> - `src/config.py` centralizes the 20 symptoms, condition descriptions, and disclaimers.
> - `src/preprocessing.py` handles normalization, empty/unsupported symptom validation, and multi-hot binary encoding in the exact training column order.
> - `src/predictor.py` encapsulates `SymptomPredictor`, safely loads the Joblib bundle with `ModelLoadError` and `PredictionError` handling, ranks `predict_proba()` outputs, enforces the confidence threshold, and formats JSON/CSV exports.
> - Finally, in the terminal, running `pytest -v` executes 23 automated tests covering dataset reproducibility, validation edge cases, model loading/corruption handling, ranking, and no-prediction fallbacks."

*(Run `pytest -v` or show the passing output in terminal.)*

---

## 8. Limitations, Future Improvements & Wrap-Up (~30 seconds)

> "To wrap up, while HealthTrack AI demonstrates a clean, tested ML architecture, it has clear limitations: it relies on synthetic data, doesn't account for symptom severity, vitals, or patient history, and shouldn't be used for medical decisions. In the future, this architecture could integrate probability calibration, clinical dataset validation, and SHAP explainability per prediction.
>
> Thank you for watching! All setup instructions and details are documented in `README.md`."
