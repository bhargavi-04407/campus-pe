# CampusPe AI/ML Internship | Candidate–Job Suitability Evaluation System

An end-to-end, reproducible Machine Learning & NLP solution that evaluates candidate–job suitability from unstructured resumes (plain text or PDF) and job descriptions — without relying on external paid APIs or brittle pure-rule heuristics.

---

## Key Capabilities & Highlights
- **Unstructured Parsing & PDF Support (`src/parser.py`)**: Extracts text from PDFs (`pypdf`) and raw text; canonicalizes 50+ skill aliases (`py` → `python`, `k8s` → `kubernetes`, `tf` → `tensorflow`, `Postgres` → `postgresql`); merges overlapping employment timelines; and dynamically extracts **unseen/OOV skills** directly from skill/requirement sections.
- **Explicit Missing-Info vs. Confirmed-Mismatch Separation**: Missing resume fields (`experience_mentioned=False`, `education_mentioned=False`) are flagged under `missing_information` and median-imputed strictly inside training folds rather than being falsely penalized as `0 years` confirmed mismatches.
- **Leakage-Free Feature Pipeline (`src/features.py`)**: Custom `CandidateJobFeatureExtractor` (`scikit-learn` `TransformerMixin`) producing 42 domain-engineered, keyword-stuffing, lexical (`word` + `char_wb` TF-IDF cosines), and semantic (`TruncatedSVD` LSA) features fitted exclusively inside training folds.
- **Rigorous Benchmarking & Group Isolation (`src/train.py`, `src/evaluate.py`)**: Uses `GroupShuffleSplit` + 5-fold `StratifiedGroupKFold` grouped by `resume_id` (zero candidate overlap between train and test), comparing 1 rule baseline + 5 ML models, plus a separate **Out-of-Distribution (OOD)** evaluation across 3 unseen domains (`Robotics & Embedded Systems`, `Bioinformatics & Clinical AI`, `Quantitative FinTech & Risk`).
- **Calibrated Inference API & UI (`predict.py`, `app.py`)**: Exposes `predict(resume, job_description) -> dict` (strictly JSON-serializable) and a Streamlit UI supporting PDF upload, plain-text entry, sample cases, and full diagnostic output.

---

## Project Structure

```text
├── app.py                              # Streamlit Basic UI (PDF upload + plain text)
├── predict.py                          # Root-level callable predict(resume, job_description)
├── run_pipeline.py                     # Single-command runner: Data -> EDA -> Train -> Eval
├── requirements.txt                    # Pinned Python dependencies
├── data/
│   ├── raw/resumes_and_jds_raw.csv     # Raw dataset (1,848 pairs incl. injected defects)
│   └── processed/
│       ├── dataset_clean.csv           # Cleaned dataset (1,799 pairs, 450 resumes, 90 JDs)
│       ├── train_split.csv             # 80% group-isolated train split (1,439 pairs)
│       ├── test_split.csv              # 20% group-isolated test split (360 pairs)
│       └── unseen_ood_test.csv         # 216 OOD pairs across 3 unseen domains & skills
├── src/
│   ├── config.py                       # Constants, paths, score bands, skill aliases
│   ├── data_generation.py              # Dataset generator, OOD builder & quality cleaner
│   ├── parser.py                       # PDF/text parser, unseen-skill & timeline extractor
│   ├── eda.py                          # Statistical tests & 6 EDA figures
│   ├── features.py                     # Leakage-free feature extractor (42 features)
│   ├── train.py                        # 5-fold GroupCV tuning, benchmarking & calibration
│   ├── evaluate.py                     # Multi-metric test/OOD eval, learning curves & RCA
│   └── predict.py                      # Inference logic & explanation builder
├── models/best_pipeline.joblib         # Trained RandomForest pipeline + score regressor
├── experiments/experiment_log.json     # 5-fold CV benchmark results
├── reports/
│   ├── data_quality_report.json        # Raw vs clean quality audit
│   ├── eda_findings.json               # Statistical test metrics
│   ├── evaluation_results.json         # Test, OOD, CIs, slices, permutation importance & errors
│   └── figures/                        # 11 PNG diagnostic plots
├── docs/
│   ├── DATASET_METHODOLOGY.md          # Req 2A: Sources, ground-truth, assumptions, biases
│   ├── EDA_AND_STATISTICAL_FINDINGS.md # Req 2B: 6 statistical findings + charts
│   ├── PREPROCESSING_AND_FEATURES.md   # Req 2C: Parsing, OOV support & anti-leakage design
│   ├── MODEL_EXPERIMENT_LOG.md         # Req 2D: Model comparison & selection rationale
│   ├── ERROR_ANALYSIS.md               # Req 2E: Overfitting, slices & 7 error cases
│   ├── CRITICAL_THINKING.md            # Section 4: Evidence-backed answers to Q1–Q6
│   └── MASTER_PROMPT_AND_ARCHITECTURE.md
└── tests/                              # Automated pytest suite
```

---

## Setup & Reproducible Execution

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

### 2. Reproduce Dataset Generation, EDA, Training & Evaluation
```powershell
.venv\Scripts\python.exe run_pipeline.py
```
This regenerates all datasets, EDA plots, trained `models/best_pipeline.joblib`, experiment logs, and evaluation reports deterministically (`RANDOM_SEED = 42`).

### 3. Run Automated Tests
```powershell
.venv\Scripts\python.exe run_tests.py
```
*(Or `.venv\Scripts\pytest.exe -v` on standard Python setups without a conflicting global `py.py`.)*

### 4. Launch the Basic UI Locally (Streamlit)
```powershell
.venv\Scripts\streamlit.exe run app.py
```
Open the local URL printed by Streamlit (default `http://localhost:8501`), upload a PDF resume or paste plain text + job description, and click **Evaluate Suitability**.

### 5. Deploy to Streamlit Community Cloud
1. Ensure the latest changes (including `app.py`, `requirements.txt`, `.streamlit/config.toml`, and `models/best_pipeline.joblib`) are pushed to **https://github.com/bhargavi-04407/campus-pe**.
2. Sign in to **https://share.streamlit.io/** with your GitHub account (`bhargavi-04407`) and click **Create app** -> **Deploy a public app from GitHub**.
3. Configure:
   - **Repository**: `bhargavi-04407/campus-pe`
   - **Branch**: `main`
   - **Main file path**: `app.py`
   - **Advanced settings -> Python version**: `3.13` (matches `scikit-learn==1.9.1` and `models/best_pipeline.joblib`)
4. Click **Deploy** — Streamlit Cloud installs `requirements.txt` and launches the live public app automatically.

---

## Python Inference API (`predict`)

```python
from predict import predict

result = predict(resume_text, job_description_text)
```

Returns a JSON-serializable dictionary with:
- `matching_score` (`float`, `0–100`)
- `suitability` (`"Suitable"` | `"Partially Suitable"` | `"Unsuitable"`)
- `score_interpretation` (band range and meaning)
- `class_probabilities` (`Unsuitable`, `Partially Suitable`, `Suitable`)
- `matched_skills` (`list[str]`)
- `missing_mandatory_requirements` (`list[str]`)
- `missing_information` (`list[str]` — unstated resume fields, e.g., omitted years or degree)
- `confirmed_mismatches` (`list[str]` — explicitly verified deficits)
- `experience_and_qualification_assessment` (`dict` with status, extracted evidence, and summary)
- `prediction_explanation` (`str`) & `explanation_details` (`dict`)

### Score Band Meaning
| Score Band | Suitability Label | Meaning |
|---|---|---|
| `0 – 44` | **Unsuitable** | Significant confirmed gaps in mandatory technical skills, experience, qualifications, or domain alignment. |
| `45 – 74` | **Partially Suitable** | Meaningful partial alignment or transferable foundation, with moderate gaps or missing resume details requiring screening. |
| `75 – 100` | **Suitable** | Strong alignment across mandatory skills, experience level, qualifications, and contextual role relevance. |

---

## Experimental Summary (Verified Outputs)

| Model | 5-Fold CV Macro-F1 | Held-Out Test Macro-F1 (95% CI) | Test Accuracy | Test ROC-AUC | Unseen OOD Macro-F1 |
|---|---:|---|---:|---:|---:|
| `RuleCosineBaseline` | 0.4775 | 0.5067 `[0.4553, 0.5573]` | 0.5972 | 0.7193 | 0.4958 |
| `SimpleCosineMLBaseline` | 0.7429 | 0.7140 `[0.6666, 0.7570]` | 0.7417 | 0.8700 | 0.6978 |
| `RegularizedLogReg` | 0.8386 | 0.8255 `[0.7886, 0.8630]` | 0.8278 | 0.9453 | 0.5928 |
| `MLPNeuralNet` | 0.8362 | 0.8347 `[0.7954, 0.8696]` | 0.8417 | 0.9512 | 0.5780 |
| `HistGradientBoosting` | 0.8748 | 0.8563 `[0.8207, 0.8898]` | 0.8583 | 0.9694 | **0.8135** |
| **`RandomForest` (Selected)** | **0.8789** | **0.8873 `[0.8536, 0.9183]`** | **0.8917** | **0.9685** | 0.7886 |

- **Continuous Score Quality (`RandomForest` + `HistGradientBoostingRegressor`)**:
  - In-Distribution Test: `MAE = 5.37`, `RMSE = 7.31`, `R² = 0.9125`, `Spearman ρ = 0.8996`
  - Unseen OOD Test: `MAE = 7.81`, `RMSE = 10.40`, `R² = 0.8443`, `Spearman ρ = 0.8760`

---

## Key Assumptions, Limitations & AI Usage Disclosure
- **Assumptions**: Mandatory vs. preferred requirements can be inferred from JD headings/lines; resumes express experience via duration statements or `YYYY - YYYY` intervals; English text inputs.
- **Limitations**:
  1. Adversarial keyword-stuffed resumes reduce Macro-F1 to `0.7111` (vs. `0.9009` on complete normal profiles).
  2. Out-of-distribution semantic shift reduces `RandomForest` Macro-F1 from `0.8873` to `0.7886`.
  3. Training pairs are synthetically generated rather than proprietary historical hiring outcomes (`docs/DATASET_METHODOLOGY.md`, `docs/CRITICAL_THINKING.md`).
- **AI Usage Disclosure**: AI coding assistance was used to scaffold modular Python boilerplate, unit test templates, and documentation structure. All dataset assumptions, feature engineering logic, statistical hypothesis tests, leakage-prevention assertions, hyperparameter benchmarks, OOD evaluations, and error analyses were executed and independently verified via `run_pipeline.py` and `pytest`.
