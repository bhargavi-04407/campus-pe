# Detailed Project Structure, Dataset Training Blueprint & Master Prompt

## 1. End-to-End Project Architecture

```text
campuspe-candidate-job-matcher/
├── app.py                              # Streamlit Basic UI (PDF upload + plain text + structured output)
├── predict.py                          # Root-level callable predict(resume, job_description) -> dict
├── run_pipeline.py                     # Reproducible single-command runner (Data -> EDA -> Train -> Eval)
├── requirements.txt                    # Pinned Python dependencies
├── README.md                           # Full setup, usage, API spec, assumptions, limitations, AI disclosure
├── data/
│   ├── raw/resumes_and_jds_raw.csv     # Raw generated dataset with intentional noise/duplicates/defects
│   └── processed/
│       ├── dataset_clean.csv           # Cleaned, deduplicated in-distribution dataset
│       ├── train_split.csv             # 80% group-isolated training split (disjoint resume_id)
│       ├── test_split.csv              # 20% group-isolated held-out test split
│       └── unseen_ood_test.csv         # Strictly unseen OOD domains & skills test set
├── src/
│   ├── config.py                       # Seeds, labels, score bands, skill aliases, domains
│   ├── data_generation.py              # Synthetic + adversarial dataset builder & quality cleaner
│   ├── parser.py                       # PDF/text parser, unseen-skill extraction, missing-vs-mismatch logic
│   ├── eda.py                          # Statistical hypothesis tests & 6 EDA visualizations
│   ├── features.py                     # Leakage-free scikit-learn CandidateJobFeatureExtractor
│   ├── train.py                        # GroupCV benchmarking (1 rule + 5 ML models) & score calibration
│   ├── evaluate.py                     # Multi-metric eval, learning curves, slice & error analysis
│   └── predict.py                      # Core inference engine & explanation generator
├── models/best_pipeline.joblib         # Trained classifier + continuous score regressor + feature pipeline
├── experiments/experiment_log.json     # Structured CV benchmarks & hyperparameters
├── reports/
│   ├── data_quality_report.json        # Raw vs clean audit metrics
│   ├── eda_findings.json               # Statistical test evidence
│   ├── evaluation_results.json         # Test, OOD, bootstrap CIs, slice metrics, error cases
│   └── figures/                        # 11 publication-quality diagnostic PNG figures
├── docs/
│   ├── DATASET_METHODOLOGY.md          # Req 2A
│   ├── EDA_AND_STATISTICAL_FINDINGS.md # Req 2B
│   ├── PREPROCESSING_AND_FEATURES.md   # Req 2C
│   ├── MODEL_EXPERIMENT_LOG.md         # Req 2D
│   ├── ERROR_ANALYSIS.md               # Req 2E
│   ├── CRITICAL_THINKING.md            # Section 4 (all 6 questions)
│   └── MASTER_PROMPT_AND_ARCHITECTURE.md
└── tests/
    ├── test_parser.py
    ├── test_features_leakage.py
    └── test_predict_contract.py
```

---

## 2. Master Prompt (Reusable Blueprint)

```markdown
You are a Senior Applied ML Engineer & Data Scientist building an end-to-end, reproducible Candidate–Job Suitability Evaluation System in Python for the CampusPe AI/ML Internship Technical Assignment.

### Objective
Build a modular, production-grade ML/NLP system that evaluates candidate–job suitability from unstructured resumes (plain text or PDF) and job descriptions without relying on paid external LLM APIs or pure deterministic rules.

### Strict Engineering & Scientific Requirements
1. **Dataset Preparation & Quality Audit (`src/data_generation.py`)**:
   - Generate a multi-domain dataset (~1,800 in-distribution pairs across 6 tech/analytics domains) with ground-truth `suitability` (`Unsuitable`, `Partially Suitable`, `Suitable`) and `ground_truth_score` (0–100) derived from latent candidate/job profiles plus realistic boundary noise.
   - Inject realistic raw defects (duplicates, corrupted/short texts, skill aliases like `py`/`k8s`/`tf`/`Postgres`, PDF line-break noise, missing experience/education fields, keyword-stuffed resumes, and cross-domain generic-skill traps), then clean and log exact counts in `reports/data_quality_report.json`.
   - Build a separate Out-of-Distribution (OOD) test set (`unseen_ood_test.csv`) covering 3 unseen domains and unseen skills never present in training.

2. **Exploratory Data Analysis (`src/eda.py`)**:
   - Run non-parametric statistical tests (Spearman, Kruskal-Wallis, Mann-Whitney U) and generate 6 diagnostic visualizations in `reports/figures/`.
   - Document at least 5 quantitative findings covering core skill coverage thresholds, keyword-stuffing false-positive traps, missing-information vs. confirmed-mismatch separation, experience-gap asymmetry, cross-domain confounding, and data quality cleanup.

3. **Unstructured Parsing & Leakage-Free Feature Engineering (`src/parser.py`, `src/features.py`)**:
   - Parse PDF (`pypdf`) and plain text resumes/JDs; normalize aliases; dynamically extract unseen skills from skill/requirement sections; merge overlapping work-history date intervals.
   - Explicitly distinguish **Missing Information** (`exp_missing_in_resume`, `edu_missing_in_resume`) from **Confirmed Mismatches** (`exp_deficit_confirmed`, `edu_deficit_confirmed`) so missing fields are median-imputed rather than treated as zero.
   - Build a scikit-learn `TransformerMixin` fitting TF-IDF (word 1–2 + char_wb 3–5 n-grams), TruncatedSVD (LSA), `SimpleImputer`, and `StandardScaler` strictly inside training folds.

4. **Model Benchmarking, Tuning & Calibration (`src/train.py`)**:
   - Enforce strict candidate-group isolation (`GroupShuffleSplit` + `StratifiedGroupKFold` grouped by `resume_id`, verified by disjointness assertions).
   - Compare a non-ML `RuleCosineBaseline`, a `SimpleCosineMLBaseline`, and 4 full-feature ML models (`RegularizedLogReg`, `RandomForest`, `HistGradientBoosting`, `MLPNeuralNet`) tuned via `GridSearchCV` on `f1_macro`.
   - Train a continuous `0–100` score calibrator (`HistGradientBoostingRegressor` over features + OOF class probabilities) consistent with score bands (`0–44` Unsuitable, `45–74` Partially Suitable, `75–100` Suitable).

5. **Multi-Metric Evaluation & Error Analysis (`src/evaluate.py`)**:
   - Evaluate Train, Held-Out Test (with 95% bootstrap CIs), and OOD Test across Accuracy, Macro-F1, Weighted-F1, ROC-AUC (OvR), PR-AUC, Cohen's Kappa, Log-Loss, Brier Score, and Score MAE/RMSE/Spearman $\rho$.
   - Plot learning curves (overfitting/underfitting check), confusion matrices, reliability curves, slice performance, and permutation feature importance.
   - Analyze at least 5 concrete error/challenging cases with root causes and measurable improvement recommendations.

6. **Inference API, Basic UI, Documentation & Tests (`src/predict.py`, `predict.py`, `app.py`, `tests/`, `docs/`)**:
   - Expose `predict(resume, job_description) -> dict` returning a strictly JSON-serializable dictionary with `matching_score`, `suitability`, `matched_skills`, `missing_mandatory_requirements`, `missing_information`, `confirmed_mismatches`, `experience_and_qualification_assessment`, and `prediction_explanation`.
   - Build a clean Streamlit UI supporting PDF resume upload, plain-text entry, sample test cases, and full structured output display.
   - Author comprehensive markdown reports for Methodology, EDA, Preprocessing, Model Log, Error Analysis, Critical Thinking (all 6 questions backed by project metrics), and README, plus automated `pytest` tests verifying parsing, zero leakage, JSON contract, missing-vs-mismatch logic, and unseen OOD handling.
```
