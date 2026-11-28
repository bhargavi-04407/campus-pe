# Preprocessing & Feature Engineering Documentation

## 1. Unstructured Text & PDF Processing (`src/parser.py`)
- **PDF Extraction (`extract_text_from_pdf`)**: Uses `pypdf.PdfReader`, strips hyphenated line-wraps (`-\n`), normalizes bullets (`•`, `▪`, `\u2022`), and preserves line structure for section detection.
- **Skill Canonicalization**: Maps 50+ common aliases (`py` → `python`, `k8s` → `kubernetes`, `tf` → `tensorflow`, `postgres` → `postgresql`, `ml` → `machine learning`) using boundary-safe regex lookarounds so symbols like `C++`, `C#`, `.NET`, `Node.js`, and `CI/CD` match accurately.
- **Unseen Skill Support (`_extract_dynamic_skill_candidates` + `match_skills_with_unseen_support`)**: Extracts skills dynamically from `Skills` / `Required Skills` / `Preferred` sections plus token-level fallback matching, enabling accurate matching on unseen domains (e.g., `ROS2`, `Nextflow`, `QuantLib`, `HL7 FHIR`) without hardcoded vocabulary retraining.
- **Experience & Interval Merging**: Parses explicit duration claims (`4+ years`), entry-level markers (`fresher` → `0.5`), and non-education employment date intervals (`2020 - Present`), merging overlapping timelines so concurrent roles are not double-counted.

## 2. Separating Missing Information from Confirmed Mismatches
A core design principle is never conflating **missing resume data** with a **confirmed deficit**:
- If a resume omits years of experience, `experience_mentioned = False` and `exp_missing_in_resume = 1.0`, while `exp_deficit_confirmed = 0.0` and `cand_years_exp = NaN` (imputed strictly with the training-fold median inside `CandidateJobFeatureExtractor`).
- Conversely, if the resume states `1 year` and the JD requires `5+ years`, `exp_deficit_confirmed = 1.0` and `exp_gap_years = -4.0`.
- The identical separation applies to academic qualifications (`edu_missing_in_resume` vs. `edu_deficit_confirmed`).

## 3. Feature Selection & Anti-Leakage Architecture (`src/features.py`)
`CandidateJobFeatureExtractor` (a `scikit-learn` `TransformerMixin`) computes **42 features**:
1. **Skill Alignment (8 features)**: `mandatory_skill_coverage`, `core_mandatory_coverage` (excluding generic tools like `git`/`agile`/`excel`), `preferred_skill_coverage`, `skill_jaccard`, `matched_skill_count`, `missing_mandatory_count`, `unseen_skill_match_count`, `generic_only_ratio`.
2. **Evidence & Keyword-Stuffing Signals (2 features)**: `verified_skill_ratio` (fraction of listed skills backed by experience/project descriptions), `keyword_stuffing_risk`.
3. **Experience & Qualification Signals (12 features)**: `cand_years_exp`, `req_years_exp`, `exp_gap_years`, `exp_ratio`, `exp_deficit_confirmed`, `exp_missing_in_resume`, `cand_edu_level`, `req_edu_level`, `edu_gap`, `edu_deficit_confirmed`, `edu_missing_in_resume`, `edu_field_match`.
4. **Domain & Length Context (4 features)**: `domain_match`, `resume_word_count`, `jd_word_count`, `length_ratio`.
5. **Lexical & Semantic NLP Features (16 features)**: `word_tfidf_cosine`, `char_tfidf_cosine` (3–5 char n-grams for morphological/OOV robustness), `skills_tfidf_cosine`, `lsa_cosine`, and 12 `TruncatedSVD` absolute embedding differences (`|LSA(resume) - LSA(JD)|`).

### Leakage Prevention Guarantees
- **Group-Level Splitting**: `GroupShuffleSplit` and `StratifiedGroupKFold` group strictly by `resume_id`, ensuring no candidate profile spans train/val/test.
- **In-Pipeline Fitting**: `TfidfVectorizer`, `TruncatedSVD`, `SimpleImputer(strategy="median")`, and `StandardScaler` are fitted inside `Pipeline` exclusively on each training fold.
