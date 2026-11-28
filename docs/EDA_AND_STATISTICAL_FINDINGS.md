# Exploratory Data Analysis & Statistical Findings

## Dataset Overview
- **Clean Dataset Size**: 1799 resume–JD pairs (450 unique resumes, 90 unique JDs)
- **Class Distribution**: {'Unsuitable': 909, 'Suitable': 451, 'Partially Suitable': 439}
- **Ground-Truth Score**: Mean = 53.6, Std = 24.57 (0–100 scale)

---

## Six Key Statistical Findings

### Finding 1: Core Mandatory Skill Coverage Dominates Suitability Separation
- **Observation**: Core mandatory skill coverage (excluding generic tools like Git/Agile) has a strong monotonic correlation with ground-truth suitability score (**Spearman $\rho = 0.7306$**, $p = 4.74e-300$).
- **Group Differences**: Mean coverage by class: Unsuitable = `0.1706`, Partially Suitable = `0.4541`, Suitable = `0.681` (Kruskal-Wallis $H = 881.52$, $p = 3.80e-192$).
- **Modeling Implication**: Non-linear thresholds (e.g., sharp drop below 25% core coverage) require interaction features and tree/neural/regularized boundaries rather than raw text similarity alone.

![Class Distribution and Score](../reports/figures/01_class_distribution_and_score.png)

### Finding 2: Misleading Relationship — The Keyword-Stuffing & Generic-Similarity Trap
- **Anomaly Detected**: 198 keyword-stuffed resumes exhibit high raw word TF-IDF cosine similarity (mean = `0.3292`), yet achieve a drastically lower ground-truth suitability score (mean = `46.04`) compared to normal high-cosine resumes (mean = `66.31`, Mann-Whitney $p = 1.00e-11$).
- **Root Signal**: Verified skill ratio (skills backed by experience/project descriptions rather than only dumped in a skills header) drops from `0.72` in normal resumes to `0.2576` in keyword-stuffed resumes.
- **Modeling Implication**: Relying on naive TF-IDF cosine or unverified keyword counts produces severe false positives. Engineering `verified_skill_ratio` and `keyword_stuffing_risk` directly counters this failure mode.

![Skill Overlap and Keyword Stuffing](../reports/figures/02_skill_overlap_vs_suitability.png)

### Finding 3: Missing Information Must Not Be Treated as a Confirmed Mismatch
- **Observation**: Resumes omitting explicit experience text (186 pairs) still have a mean ground-truth score of `53.99` and a Suitable rate of `30.1%`, significantly higher than resumes with a **confirmed experience deficit** (501 pairs, mean score = `43.18`, Suitable rate = `3.8%`, Mann-Whitney $p = 7.47e-04$).
- **Modeling Implication**: Imputing missing experience as `0.0` conflates incomplete resumes with junior mismatches. We instead preserve explicit missingness indicators (`exp_missing_in_resume`, `edu_missing_in_resume`) separately from `exp_deficit_confirmed` and `edu_deficit_confirmed`, and impute numeric gaps strictly using training-fold medians.

![Missing Info vs Confirmed Mismatch](../reports/figures/04_missing_info_vs_mismatch.png)

### Finding 4: Experience Gap Exhibits Asymmetric Impact
- **Observation**: Experience gap (`cand_years - req_years`) correlates positively with suitability (**Spearman $\rho = 0.2622$**, $p = 9.00e-27$). Mean gaps by class: Unsuitable = `0.37 yrs`, Partially Suitable = `0.18 yrs`, Suitable = `2.26 yrs`.
- **Nuance**: Negative gaps rapidly degrade suitability, whereas excess seniority (`> +2 years`) shows diminishing returns.

![Experience Gap Analysis](../reports/figures/03_experience_gap_analysis.png)

### Finding 5: Cross-Domain Confounding via Ubiquitous Technical Tools
- **Observation**: Cross-domain applications achieve a significantly lower suitability score (mean = `33.67`) than same-domain applications (mean = `57.45`, $p = 5.42e-52$), even when sharing ubiquitous tools like Python, SQL, Git, or Docker (mean cross-domain TF-IDF cosine = `0.0308`).
- **Modeling Implication**: Separating generic support skills (`generic_only_ratio`) from domain alignment (`domain_match`, `edu_field_match`) prevents false positives across adjacent engineering roles.

![Spearman Correlation Heatmap](../reports/figures/05_feature_correlation_heatmap.png)

### Finding 6: Data Quality Audit & Alias Normalization
- **Audit Results**: From `1848` raw pairs, preprocessing detected and removed `46` exact duplicate rows, `2` corrupted/empty texts, and `1` rows with missing target labels, yielding `1799` clean pairs plus `216` OOD holdout pairs.
- **Inconsistency Handling**: Skill alias canonicalization (`py`→`python`, `k8s`→`kubernetes`, `tf`→`tensorflow`, `Postgres`→`postgresql`) and PDF bullet/line-wrap normalization eliminated lexical fragmentation before feature extraction.

![Data Quality Audit](../reports/figures/06_domain_and_quality_audit.png)
