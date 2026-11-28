# Dataset Preparation Methodology, Assumptions, Limitations & Biases

## 1. Research & Data Strategy
Because CampusPe does not provide proprietary training data, we designed a **transparent, reproducible, multi-domain synthetic + structured-profile dataset generator** (`src/data_generation.py`) paired with a separate **Out-of-Distribution (OOD) unseen-domain test suite** (`data/processed/unseen_ood_test.csv`).

### Why Synthetic + Realistic Adversarial Profiles?
Public Kaggle resume dumps frequently suffer from weak or noisy job-pair ground truth (e.g., category-only labels rather than pairwise candidate–JD suitability labels, missing mandatory vs. preferred breakdowns, and no explicit missing-information ground truth). Generating controlled latent candidate–JD pairs lets us:
1. Enforce **exact ground-truth pairwise suitability** (`Suitable`, `Partially Suitable`, `Unsuitable`) and continuous scores (`0–100`) before rendering noisy unstructured text.
2. Intentionally model **real-world failure modes**:
   - Missing experience or education metadata (~10–12% of resumes)
   - Keyword-stuffed resumes (~8–10%) that list JD keywords without project/experience verification
   - Cross-domain traps sharing ubiquitous skills (`Python`, `SQL`, `Git`, `Docker`)
   - Skill alias diversity (`py`/`Python`, `k8s`/`Kubernetes`, `tf`/`TensorFlow`, `Postgres`/`PostgreSQL`)
   - PDF-extraction formatting artifacts (`•`, hyphenation, extra line breaks)
3. Maintain a **strictly disjoint Out-of-Distribution (OOD) holdout set** across 3 unseen domains (`Robotics & Embedded Systems`, `Bioinformatics & Clinical AI`, `Quantitative FinTech & Risk`) whose technical skills never appear in training.

## 2. Ground-Truth Label & Score Rubric
Latent suitability scores (`0–100`) combine weighted domain factors:
- **52% Effective Mandatory & Core Skill Alignment** (down-weighted by ~52% if keyword-stuffed without experience backing; capped at ≤43 if core skill coverage <25%)
- **22% Experience Alignment** (comparing candidate years against JD minimum years)
- **14% Qualification Alignment** (degree level & field relevance)
- **12% Functional Domain Alignment** (plus up to 4% preferred skill bonus)
- Realistic human-evaluator Gaussian noise ($\sigma = 3.2$) and ~3.5% boundary ambiguity near thresholds (`45` and `75`).

Class mapping:
- `0–44`: **Unsuitable**
- `45–74`: **Partially Suitable**
- `75–100`: **Suitable**

## 3. Data Quality Issues Identified & Addressed
In `src/data_generation.py` (`clean_dataset`), the raw dataset (`data/raw/resumes_and_jds_raw.csv`) is audited and cleaned into `data/processed/dataset_clean.csv`, with exact counts logged in `reports/data_quality_report.json`:
- **Missing Targets**: Rows lacking `suitability` or `ground_truth_score` are dropped.
- **Corrupted / Short Texts**: Blank or corrupted resume/JD streams (`< 25` chars) are detected and dropped.
- **Exact Duplicate Pairs**: ~2.5% injected duplicate resume–JD pairs are deduplicated prior to splitting to prevent silent train/test leakage.
- **Alias & Formatting Inconsistency**: Canonicalized via `SKILL_ALIASES` and `normalize_text()` in `src/parser.py`.

## 4. Assumptions, Limitations & Potential Biases
- **Assumptions**: Mandatory vs. preferred requirements are inferable from JD section phrasing; experience years appear either explicitly (`X+ years`) or via date intervals (`YYYY - YYYY/Present`).
- **Limitations**: Synthetic resumes have more regular section cues than arbitrary scanned multi-column PDFs; non-English resumes and implicit soft-skill-only roles are underrepresented.
- **Potential Biases**:
  - *Credential Bias*: Degree-level rules may underweight strong self-taught engineers if JDs specify rigid degree floors.
  - *Keyword Density Bias*: Concise senior resumes that omit granular tool lists can score lower unless semantic/contextual features compensate.
  - *Domain Distribution Bias*: Training focuses on 6 tech/analytics domains; specialized domains depend on dynamic skill extraction and character/LSA generalization.
