"""Leakage-Free Feature Engineering Pipeline for Candidate-Job Suitability.

Combines:
1. Domain-engineered structured & relational features (skill coverage, unseen-skill
   matching, experience gap + missing-info indicators, qualification gap + missing-info
   indicators, keyword-stuffing / verified-skill density, domain alignment).
2. Lexical & semantic similarity features fitted strictly on training splits
   (word TF-IDF cosine, character n-gram TF-IDF cosine for unseen OOV robustness,
   skills-section TF-IDF cosine, and TruncatedSVD/LSA semantic features).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.config import GENERIC_SUPPORT_SKILLS, RANDOM_SEED
from src.parser import (
    match_skills_with_unseen_support,
    parse_job_description,
    parse_resume,
)

STRUCTURED_FEATURE_NAMES: list[str] = [
    "mandatory_skill_coverage",
    "core_mandatory_coverage",
    "preferred_skill_coverage",
    "skill_jaccard",
    "matched_skill_count",
    "missing_mandatory_count",
    "unseen_skill_match_count",
    "generic_only_ratio",
    "verified_skill_ratio",
    "keyword_stuffing_risk",
    "cand_years_exp",
    "req_years_exp",
    "exp_gap_years",
    "exp_ratio",
    "exp_deficit_confirmed",
    "exp_missing_in_resume",
    "cand_edu_level",
    "req_edu_level",
    "edu_gap",
    "edu_deficit_confirmed",
    "edu_missing_in_resume",
    "edu_field_match",
    "domain_match",
    "resume_word_count",
    "jd_word_count",
    "length_ratio",
    "word_tfidf_cosine",
    "char_tfidf_cosine",
    "skills_tfidf_cosine",
    "lsa_cosine",
]


def _rowwise_cosine(a: Any, b: Any) -> np.ndarray:
    """Compute row-wise cosine similarity for sparse or dense matrices."""
    if hasattr(a, "multiply"):
        num = np.asarray(a.multiply(b).sum(axis=1)).ravel()
        norm_a = np.sqrt(np.asarray(a.multiply(a).sum(axis=1)).ravel())
        norm_b = np.sqrt(np.asarray(b.multiply(b).sum(axis=1)).ravel())
    else:
        num = np.sum(a * b, axis=1)
        norm_a = np.linalg.norm(a, axis=1)
        norm_b = np.linalg.norm(b, axis=1)
    denom = np.maximum(norm_a * norm_b, 1e-9)
    return num / denom


def extract_pair_structured_dict(
    resume_text: str, jd_text: str
) -> tuple[dict[str, float], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Parse one resume-JD pair and return structured numeric features + parsed objects."""
    res = parse_resume(resume_text)
    jd = parse_job_description(jd_text)
    matches = match_skills_with_unseen_support(res, jd)

    mand_skills = jd["mandatory_skills"]
    pref_skills = jd["preferred_skills"]
    cand_skills = res["skills"]

    mand_cov = len(matches["matched_mandatory"]) / max(1, len(mand_skills))
    core_mand = [s for s in mand_skills if s not in GENERIC_SUPPORT_SKILLS]
    core_hits = [s for s in matches["matched_mandatory"] if s not in GENERIC_SUPPORT_SKILLS]
    core_cov = len(core_hits) / max(1, len(core_mand)) if core_mand else mand_cov

    pref_cov = len(matches["matched_preferred"]) / max(1, len(pref_skills)) if pref_skills else 0.0
    union_skills = set(cand_skills) | set(jd["all_skills"])
    jaccard = len(matches["matched_all"]) / max(1, len(union_skills))

    unseen_matched = [
        s for s in matches["matched_all"] if s in set(res["dynamic_skills"]) or s not in set(res["known_skills"])
    ]

    matched_generic = sum(1 for s in matches["matched_all"] if s in GENERIC_SUPPORT_SKILLS)
    generic_only_ratio = matched_generic / max(1, len(matches["matched_all"]))

    verified_ratio = len(res["verified_skills"]) / max(1, len(cand_skills))
    # High skill count with very low verification in experience bullets -> keyword-stuffing risk
    stuffing_risk = float(
        1.0 if (len(cand_skills) >= 6 and verified_ratio < 0.30) else max(0.0, 0.5 - verified_ratio)
    )

    # Experience features: distinguish missing info from confirmed mismatch!
    exp_missing = 1.0 if not res["experience_mentioned"] else 0.0
    req_years = float(jd["required_years"]) if jd["required_years"] is not None else 2.0
    if res["experience_mentioned"] and res["years_experience"] is not None:
        cand_years = float(res["years_experience"])
        exp_gap = cand_years - req_years
        exp_ratio = min(3.0, cand_years / max(0.5, req_years))
        exp_deficit_confirmed = 1.0 if (jd["required_years"] is not None and cand_years < req_years) else 0.0
    else:
        cand_years = np.nan  # Imputed strictly via training median inside pipeline
        exp_gap = np.nan
        exp_ratio = np.nan
        exp_deficit_confirmed = 0.0  # Missing info is NOT a confirmed mismatch!

    # Education features: distinguish missing info from confirmed mismatch!
    edu_missing = 1.0 if not res["education_mentioned"] else 0.0
    req_edu = float(jd["required_education_level"]) if jd["required_education_mentioned"] else 2.0
    if res["education_mentioned"]:
        cand_edu = float(res["education_level"])
        edu_gap = cand_edu - req_edu
        edu_deficit_confirmed = (
            1.0 if (jd["required_education_mentioned"] and cand_edu < req_edu) else 0.0
        )
    else:
        cand_edu = np.nan
        edu_gap = np.nan
        edu_deficit_confirmed = 0.0

    edu_field_match = (
        1.0
        if (res["education_field"] != "general" and res["education_field"] == jd["required_education_field"])
        else 0.0
    )
    domain_match = (
        1.0
        if (res["domain"] == jd["domain"] and res["domain"] != "General / Cross-Functional")
        else 0.0
    )

    r_wc = float(res["word_count"])
    j_wc = float(jd["word_count"])
    len_ratio = min(5.0, r_wc / max(10.0, j_wc))

    feat = {
        "mandatory_skill_coverage": float(mand_cov),
        "core_mandatory_coverage": float(core_cov),
        "preferred_skill_coverage": float(pref_cov),
        "skill_jaccard": float(jaccard),
        "matched_skill_count": float(len(matches["matched_all"])),
        "missing_mandatory_count": float(len(matches["missing_mandatory"])),
        "unseen_skill_match_count": float(len(unseen_matched)),
        "generic_only_ratio": float(generic_only_ratio),
        "verified_skill_ratio": float(verified_ratio),
        "keyword_stuffing_risk": float(stuffing_risk),
        "cand_years_exp": cand_years,
        "req_years_exp": req_years,
        "exp_gap_years": exp_gap,
        "exp_ratio": exp_ratio,
        "exp_deficit_confirmed": float(exp_deficit_confirmed),
        "exp_missing_in_resume": float(exp_missing),
        "cand_edu_level": cand_edu,
        "req_edu_level": req_edu,
        "edu_gap": edu_gap,
        "edu_deficit_confirmed": float(edu_deficit_confirmed),
        "edu_missing_in_resume": float(edu_missing),
        "edu_field_match": float(edu_field_match),
        "domain_match": float(domain_match),
        "resume_word_count": r_wc,
        "jd_word_count": j_wc,
        "length_ratio": float(len_ratio),
    }
    return feat, res, jd, matches


class CandidateJobFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer ensuring zero train/test leakage."""

    def __init__(self, n_lsa_components: int = 12, scale_features: bool = True):
        self.n_lsa_components = n_lsa_components
        self.scale_features = scale_features

    def _unpack_inputs(self, X: Any) -> tuple[list[str], list[str]]:
        if isinstance(X, pd.DataFrame):
            return X["resume_text"].fillna("").tolist(), X["job_description"].fillna("").tolist()
        resumes = [row[0] if row[0] is not None else "" for row in X]
        jds = [row[1] if row[1] is not None else "" for row in X]
        return resumes, jds

    def _compute_raw_matrix(
        self, resumes: list[str], jds: list[str], fit_nlp: bool = False
    ) -> np.ndarray:
        parsed_rows = [extract_pair_structured_dict(r, j) for r, j in zip(resumes, jds)]
        res_clean = [p[1]["clean_text"] for p in parsed_rows]
        jd_clean = [p[2]["clean_text"] for p in parsed_rows]
        res_skills_txt = [" ".join(p[1]["skills"]) or p[1]["skills_text"] for p in parsed_rows]
        jd_skills_txt = [" ".join(p[2]["all_skills"]) for p in parsed_rows]

        if fit_nlp:
            corpus = res_clean + jd_clean
            self.word_tfidf_ = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=2000,
                min_df=2,
                sublinear_tf=True,
                stop_words="english",
            )
            w_corpus = self.word_tfidf_.fit_transform(corpus)

            self.char_tfidf_ = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 4),
                max_features=1500,
                min_df=3,
                sublinear_tf=True,
            )
            self.char_tfidf_.fit(corpus)

            skills_corpus = res_skills_txt + jd_skills_txt
            self.skills_tfidf_ = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=1200,
                min_df=1,
                sublinear_tf=True,
            )
            self.skills_tfidf_.fit(skills_corpus)

            n_comp = min(self.n_lsa_components, max(2, w_corpus.shape[1] - 1))
            self.lsa_ = TruncatedSVD(n_components=n_comp, random_state=RANDOM_SEED)
            self.lsa_.fit(w_corpus)

        w_res = self.word_tfidf_.transform(res_clean)
        w_jd = self.word_tfidf_.transform(jd_clean)
        c_res = self.char_tfidf_.transform(res_clean)
        c_jd = self.char_tfidf_.transform(jd_clean)
        s_res = self.skills_tfidf_.transform(res_skills_txt)
        s_jd = self.skills_tfidf_.transform(jd_skills_txt)

        lsa_res = self.lsa_.transform(w_res)
        lsa_jd = self.lsa_.transform(w_jd)

        word_cos = _rowwise_cosine(w_res, w_jd)
        char_cos = _rowwise_cosine(c_res, c_jd)
        skills_cos = _rowwise_cosine(s_res, s_jd)
        lsa_cos = _rowwise_cosine(lsa_res, lsa_jd)

        base_cols = [k for k in STRUCTURED_FEATURE_NAMES if k not in {
            "word_tfidf_cosine", "char_tfidf_cosine", "skills_tfidf_cosine", "lsa_cosine"
        }]
        struct_mat = np.array(
            [[row[0][col] for col in base_cols] for row in parsed_rows],
            dtype=np.float64,
        )

        sim_mat = np.column_stack([word_cos, char_cos, skills_cos, lsa_cos])
        lsa_diff = np.abs(lsa_res - lsa_jd)
        return np.hstack([struct_mat, sim_mat, lsa_diff])

    def fit(self, X: Any, y: Any = None) -> "CandidateJobFeatureExtractor":
        resumes, jds = self._unpack_inputs(X)
        raw_mat = self._compute_raw_matrix(resumes, jds, fit_nlp=True)
        self.imputer_ = SimpleImputer(strategy="median")
        imputed = self.imputer_.fit_transform(raw_mat)
        self.scaler_ = StandardScaler()
        if self.scale_features:
            self.scaler_.fit(imputed)
        return self

    def transform(self, X: Any) -> np.ndarray:
        resumes, jds = self._unpack_inputs(X)
        raw_mat = self._compute_raw_matrix(resumes, jds, fit_nlp=False)
        imputed = self.imputer_.transform(raw_mat)
        if self.scale_features:
            return self.scaler_.transform(imputed)
        return imputed

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        n_lsa = self.lsa_.n_components if hasattr(self, "lsa_") else self.n_lsa_components
        lsa_names = [f"lsa_abs_diff_{i}" for i in range(n_lsa)]
        return np.array(STRUCTURED_FEATURE_NAMES + lsa_names)
