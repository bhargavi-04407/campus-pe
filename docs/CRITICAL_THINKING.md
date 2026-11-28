# Critical Thinking Responses (CampusPe Section 4)

All answers below are grounded in empirical observations and experimental artifacts from this repository (`reports/eda_findings.json`, `experiments/experiment_log.json`, `reports/evaluation_results.json`).

---

## 1. How would you verify whether a model reporting 98% accuracy is reliable?
High headline accuracy alone is never sufficient to trust a hiring/suitability model. I would run a five-part verification audit:

1. **Class-Imbalance & Metric Audit**: Check class priors and evaluate **Macro-F1, per-class Precision/Recall, PR-AUC, and Cohen's Kappa**. If 95% of applications are `Unsuitable`, a trivial majority classifier gets 95% accuracy while having 0.00 recall on `Suitable` candidates.
2. **Leakage & Split Integrity Audit**:
   - Verify **group isolation** so the same candidate (`resume_id`) or identical JD never appears in both training and validation/test sets.
   - Audit **duplicate records** before splitting (in our raw dataset audit, `46` exact duplicate pairs were detected and removed prior to splitting).
   - Confirm all preprocessing (`TfidfVectorizer`, `TruncatedSVD`, `SimpleImputer`, `StandardScaler`) is fitted strictly inside training folds.
3. **Overfitting & Calibration Check**: Inspect **train vs. test generalization gap** and **learning curves**, alongside **Log-Loss, Multiclass Brier Score, and Reliability Diagrams**. For example, our `RandomForest` reaches `0.9923` Train Macro-F1 vs. `0.8873` Test Macro-F1 (gap `+0.1050`), showing why reporting only training/in-sample metrics creates an illusion of near-perfect accuracy.
4. **Slice-Based & Adversarial Stress Testing**: Evaluate performance on edge slices rather than global averages. Even with `89.17%` In-Distribution Test Accuracy, our `Keyword-Stuffed Resumes` slice drops to `0.7111` Macro-F1 and `Missing Exp/Edu Info` drops to `0.8341` Macro-F1.
5. **Out-of-Distribution (OOD) Generalization Test**: Test on completely unseen job categories and skills (`unseen_ood_test.csv`) to verify the model learned transferable matching relationships rather than memorizing training vocabulary.

---

## 2. How would you identify the root cause of incorrect predictions?
I use a structured top-down to bottom-up Root Cause Analysis (RCA) workflow:

1. **Slice Error Decomposition**: Break down confusion matrices and Macro-F1 by job domain, metadata completeness, and adversarial slices (`reports/evaluation_results.json` → `slice_metrics`). This immediately isolates whether errors cluster in one domain (`Data Science & ML`: `0.8630` F1 vs. `Product & Business Analysis`: `0.9195` F1) or one failure pattern (`Keyword-Stuffed Resumes`: `0.7111` F1).
2. **Global & Local Feature Attribution**:
   - Inspect **permutation importance** (`core_mandatory_coverage = 0.0846`, `mandatory_skill_coverage = 0.0416`, `exp_gap_years = 0.0115`, `generic_only_ratio = 0.0075`) to verify the model relies on domain-valid signals.
   - For any misclassified sample, inspect parsed intermediate outputs (`matched_skills`, `missing_information`, `confirmed_mismatches`, `verified_skill_ratio`, `word_tfidf_cosine`, `lsa_cosine`) to separate **parser extraction errors** (e.g., missed date format) from **feature/model errors** (e.g., threshold drift near 45 or 75).
3. **Case-Level Failure Clustering**: In `docs/ERROR_ANALYSIS.md`, inspecting 7 concrete errors clustered failures into three clear root causes: (a) OOD terminology lowering LSA/TF-IDF alignment, (b) omitted resume metadata diverging from median imputation, and (c) boundary ambiguity near score thresholds 45 and 75.

---

## 3. How would you improve performance without collecting additional data?
Several high-leverage improvements require zero extra labeled rows:

1. **Ensemble Complementary Model Families**: In our benchmark (`reports/evaluation_results.json`), `RandomForest` leads in-distribution (`0.8873` Test Macro-F1 vs. `0.8563` for `HistGradientBoosting`), whereas `HistGradientBoosting` generalizes best out-of-distribution (`0.8135` OOD Macro-F1 vs. `0.7886` for `RandomForest`). A calibrated probability ensemble of `RandomForest + HistGradientBoosting` combines both strengths.
2. **Richer Evidence-Grounded Feature Engineering**:
   - Add **verb-skill proximity & per-role experience extraction** (e.g., verifying skills inside bulleted `Experience` blocks rather than just whole-body substring matching) to close the gap on keyword-stuffed profiles.
   - Weight TF-IDF separately by resume section (`Experience` > `Projects` > `Skills List`).
3. **Ordinal Loss & Threshold Optimization**: Suitability (`Unsuitable < Partially Suitable < Suitable`) is ordinal. Training with ordinal objectives (e.g., binary cumulative classifiers $P(y \ge 1)$ and $P(y \ge 2)$) and tuning probability thresholds on out-of-fold CV predictions directly reduces adjacent-class boundary drift.
4. **Post-Hoc Probability Calibration**: Applying isotonic or temperature scaling on out-of-fold logits improves Brier score and score alignment without changing training data.

---

## 4. How would your solution handle unseen skills, job roles and candidate profiles?
Our architecture is explicitly designed to avoid closed-vocabulary lock-in:

1. **Dynamic Section-Aware Skill Extraction (`src/parser.py`)**: Beyond canonical aliases, `_extract_dynamic_skill_candidates()` parses comma/bullet lists under `Skills`, `Required Skills`, `Preferred`, etc., and `match_skills_with_unseen_support()` performs boundary-safe direct + multi-word token matching between JD requirements and resume text. Thus, unseen terms like `ROS2`, `Nextflow`, `QuantLib`, or `HL7 FHIR` are matched dynamically at inference time.
2. **Morphological & Subword Similarity (`src/features.py`)**: Character n-gram TF-IDF (`char_wb`, 3–4 grams) captures shared technical roots (e.g., `bioinformatic` / `genomic`, `microservic` / `servic`) even when exact words are out-of-vocabulary.
3. **Domain-Agnostic Relational Features**: Core model inputs (`mandatory_skill_coverage`, `core_mandatory_coverage`, `exp_gap_years`, `edu_gap`, `verified_skill_ratio`) measure *structural alignment* between candidate and JD rather than memorizing specific job titles.
4. **Empirical OOD Evidence**: Evaluated on **216 strictly unseen OOD pairs** across 3 domains (`Robotics & Embedded Systems`, `Bioinformatics & Clinical AI`, `Quantitative FinTech & Risk`), `RandomForest` achieves **`0.7886` Macro-F1** (`ROC-AUC = 0.9337`, Score Spearman $\\rho = 0.8760$) and `HistGradientBoosting` achieves **`0.8135` Macro-F1** (`ROC-AUC = 0.9372`) — outperforming `RegularizedLogReg` (`0.5928`) and `MLPNeuralNet` (`0.5780`), which over-rely on linear combinations of training-domain LSA dimensions.

---

## 5. How would you monitor model performance and detect degradation after deployment?
Because true hiring outcomes arrive days or weeks after scoring, monitoring must combine **immediate proxy telemetry** with **delayed label feedback**:

1. **Input & Feature Drift (Real-Time / Daily)**:
   - Compute **Population Stability Index (PSI)** and **Kolmogorov–Smirnov tests** on parsed feature distributions (`core_mandatory_coverage`, `exp_missing_in_resume`, `keyword_stuffing_risk`, `resume_word_count`).
   - Track **Unseen-Skill Rate** and **Parser Empty-Extraction Rate** (especially for uploaded PDFs, to catch broken PDF layouts or new industry jargon early).
2. **Prediction & Confidence Drift (Daily)**:
   - Monitor predicted class ratios (`Suitable` / `Partially Suitable` / `Unsuitable`), mean `matching_score`, and **borderline uncertainty rate** (`max(class_probabilities) < 0.55`). Sudden spikes in `Unsuitable` or low-confidence predictions signal domain shift.
3. **Delayed Ground-Truth Evaluation (Weekly / Monthly)**:
   - Join inference logs (anonymized IDs) with downstream recruiter actions (shortlist, technical screen pass, offer) to compute rolling **Macro-F1, Precision@K, PR-AUC, and Calibration Error** sliced by job domain.
4. **Automated Guardrails & Retraining Triggers**: Alert if PSI $> 0.20$, PDF parse failure rate $> 3\\%$, or slice Macro-F1 drops $> 5$ percentage points; trigger human-in-the-loop audit and scheduled retraining.

---

## 6. Three Most Significant Limitations & Experimental Evidence

| # | Significant Limitation | Experimental Evidence in This Project | Concrete Mitigation Strategy |
|---|---|---|---|
| **1** | **Vulnerability to Sophisticated Keyword Stuffing** | On the `Slice: Keyword-Stuffed Resumes` (`n=45`), Macro-F1 drops to **`0.7111`** (vs. **`0.9009`** on `Complete Resume Metadata` and `0.8873` overall Test Macro-F1), because superficial skill mentions partially inflate lexical similarity and skill coverage. | Replace global substring verification with **experience-block dependency parsing** (requiring skills to co-occur with action verbs and date spans inside specific job entries) and penalize ungrounded skill dumps more strongly. |
| **2** | **OOD Semantic Drop & Linear/MLP Fragility Under Domain Shift** | Moving from In-Distribution Test to Unseen OOD domains causes `RandomForest` Macro-F1 to drop from **`0.8873` → `0.7886`** (`-0.0987`) and score MAE to rise from **`5.37` → `7.81`**, while `RegularizedLogReg` (`0.8255` → `0.5928`) and `MLPNeuralNet` (`0.8347` → `0.5780`) degrade sharply due to TF-IDF/LSA vocabulary shift. | Integrate a **frozen local pretrained sentence-embedding bi-encoder** (e.g., `all-MiniLM-L6-v2`) for domain-invariant semantic similarity, and prioritize regularized tree ensembles (`HistGradientBoosting` achieved **`0.8135`** OOD F1). |
| **3** | **Synthetic Data Assumptions & Missing-Metadata Uncertainty** | `Slice: Missing Exp/Edu Info` (`n=82`) drops to **`0.8341`** Macro-F1 (vs. `0.9009` on complete resumes) because omitted fields force median imputation despite true variance; additionally, training data is synthetically generated (`dataset_clean.csv`, `n=1,799`) rather than real CampusPe recruiter decisions. | Implement **conformal prediction / uncertainty bands** that flag `Partially Suitable (Needs Clarification)` whenever `len(missing_information) >= 2` or confidence $< 0.60$, and fine-tune on anonymized real CampusPe hiring outcomes with periodic bias audits. |
