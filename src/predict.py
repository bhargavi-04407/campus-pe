"""Inference API exposing predict(resume, job_description) -> JSON-serializable dict.

Provides calibrated matching score (0-100), suitability label, matched skills,
missing mandatory requirements explicitly separated into MISSING INFORMATION vs.
CONFIRMED MISMATCHES, experience & qualification assessment, and prediction explanation.
"""

from __future__ import annotations

import functools
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import INT_TO_LABEL, MODELS_DIR, SCORE_BANDS, SUITABILITY_LABELS
from src.features import extract_pair_structured_dict

MODEL_ARTIFACT_PATH = MODELS_DIR / "best_pipeline.joblib"


@functools.lru_cache(maxsize=1)
def _load_artifacts() -> dict[str, Any]:
    if not MODEL_ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at {MODEL_ARTIFACT_PATH}. "
            "Run `python -m src.train` first."
        )
    return joblib.load(MODEL_ARTIFACT_PATH)


def _calibrate_band_score(pred_class_idx: int, raw_score: float) -> float:
    """Ensure predicted continuous 0-100 score aligns consistently with suitability band."""
    if pred_class_idx == 0:
        return round(float(np.clip(raw_score, 0.0, 44.0)), 1)
    if pred_class_idx == 1:
        return round(float(np.clip(raw_score, 45.0, 74.0)), 1)
    return round(float(np.clip(raw_score, 75.0, 100.0)), 1)


def predict(resume: str, job_description: str) -> dict[str, Any]:
    """Evaluate candidate-job suitability from plain-text resume and job description.

    Args:
        resume: Candidate resume text.
        job_description: Target job description text.

    Returns:
        JSON-serializable dictionary matching CampusPe evaluation specifications.
    """
    resume_str = resume if isinstance(resume, str) else ""
    jd_str = job_description if isinstance(job_description, str) else ""

    if len(resume_str.strip()) < 10 or len(jd_str.strip()) < 10:
        missing_info = []
        if len(resume_str.strip()) < 10:
            missing_info.append("Resume text is empty or too short to evaluate.")
        if len(jd_str.strip()) < 10:
            missing_info.append("Job description text is empty or too short to evaluate.")
        return {
            "matching_score": 0.0,
            "suitability": "Unsuitable",
            "score_interpretation": SCORE_BANDS["Unsuitable"],
            "class_probabilities": {
                "Unsuitable": 1.0,
                "Partially Suitable": 0.0,
                "Suitable": 0.0,
            },
            "matched_skills": [],
            "missing_mandatory_requirements": [],
            "missing_information": missing_info,
            "confirmed_mismatches": [],
            "experience_and_qualification_assessment": {
                "candidate_years_experience": None,
                "required_years_experience": None,
                "experience_status": "Missing Information",
                "experience_evidence": "Insufficient input text.",
                "candidate_education": "Not Specified",
                "required_education": "Not Specified",
                "qualification_status": "Missing Information",
                "summary": "Unable to assess experience or qualifications due to missing input text.",
            },
            "prediction_explanation": (
                "Insufficient input text provided. Missing information: " + " ".join(missing_info)
            ),
            "explanation_details": {},
            "model_used": "input_validation_guard",
        }

    artifacts = _load_artifacts()
    best_pipeline = artifacts["best_pipeline"]
    score_regressor = artifacts["score_regressor"]

    pair_df = pd.DataFrame([{"resume_text": resume_str, "job_description": jd_str}])
    probs = best_pipeline.predict_proba(pair_df)[0]
    pred_idx = int(np.argmax(probs))
    suitability = INT_TO_LABEL[pred_idx]

    feats_transformed = best_pipeline.named_steps["features"].transform(pair_df)
    raw_reg_score = float(
        score_regressor.predict(np.hstack([feats_transformed, probs.reshape(1, -1)]))[0]
    )
    matching_score = _calibrate_band_score(pred_idx, raw_reg_score)

    # Extract detailed structured parsing & matching evidence
    struct_feats, res_parsed, jd_parsed, skill_matches = extract_pair_structured_dict(
        resume_str, jd_str
    )

    # Compute raw NLP similarity cosines for explanation transparency
    feat_ext = best_pipeline.named_steps["features"]
    w_cos = float(
        feat_ext._compute_raw_matrix([resume_str], [jd_str], fit_nlp=False)[
            0, list(feat_ext.get_feature_names_out()).index("word_tfidf_cosine")
        ]
    )

    # Explicitly separate MISSING INFORMATION from CONFIRMED MISMATCHES
    missing_information: list[str] = []
    confirmed_mismatches: list[str] = []
    missing_mandatory_reqs: list[str] = []

    if not res_parsed["skills_mentioned"]:
        missing_information.append("No technical or functional skills section detected in resume.")
    if not res_parsed["experience_mentioned"]:
        missing_information.append(
            "Years of experience not explicitly stated in resume (cannot confirm seniority)."
        )
    if not res_parsed["education_mentioned"]:
        missing_information.append(
            "Academic degree / qualification not stated in resume (cannot confirm degree eligibility)."
        )

    for sk in skill_matches["missing_mandatory"]:
        msg = f"Missing mandatory skill: {sk}"
        confirmed_mismatches.append(msg)
        missing_mandatory_reqs.append(msg)

    # Experience status
    cand_yrs = res_parsed["years_experience"]
    req_yrs = jd_parsed["required_years"]
    if not jd_parsed["required_experience_mentioned"] or req_yrs is None:
        exp_status = "Not Specified in JD"
    elif not res_parsed["experience_mentioned"] or cand_yrs is None:
        exp_status = "Missing Information"
        missing_mandatory_reqs.append(
            f"Unverified experience requirement: JD requires {req_yrs:g}+ years (not stated in resume)"
        )
    elif cand_yrs >= req_yrs:
        exp_status = "Meets / Exceeds"
    else:
        exp_status = "Confirmed Mismatch"
        msg = f"Confirmed experience gap: {cand_yrs:g} yrs found vs {req_yrs:g}+ yrs required"
        confirmed_mismatches.append(msg)
        missing_mandatory_reqs.append(msg)

    # Qualification status
    cand_edu_lvl = int(res_parsed["education_level"])
    req_edu_lvl = int(jd_parsed["required_education_level"])
    if not jd_parsed["required_education_mentioned"]:
        qual_status = "Not Specified in JD"
    elif not res_parsed["education_mentioned"]:
        qual_status = "Missing Information"
        missing_mandatory_reqs.append(
            f"Unverified qualification requirement: JD specifies {jd_parsed['required_education_label']} (not stated in resume)"
        )
    elif cand_edu_lvl >= req_edu_lvl:
        qual_status = "Meets / Exceeds"
    else:
        qual_status = "Confirmed Mismatch"
        msg = (
            f"Confirmed qualification gap: {res_parsed['education_label']} found vs "
            f"{jd_parsed['required_education_label']} required"
        )
        confirmed_mismatches.append(msg)
        missing_mandatory_reqs.append(msg)

    exp_qual_assessment = {
        "candidate_years_experience": cand_yrs,
        "required_years_experience": req_yrs,
        "experience_status": exp_status,
        "experience_evidence": res_parsed["experience_evidence"],
        "candidate_education": res_parsed["education_label"],
        "required_education": jd_parsed["required_education_label"],
        "qualification_status": qual_status,
        "summary": (
            f"Experience: {exp_status} ({res_parsed['experience_evidence']}; "
            f"JD: {jd_parsed['required_experience_evidence']}). "
            f"Qualification: {qual_status} (Resume: {res_parsed['education_label']}, "
            f"JD: {jd_parsed['required_education_label']})."
        ),
    }

    # Construct clear, grounded prediction explanation
    explanation_parts = [
        f"Predicted '{suitability}' with a calibrated matching score of {matching_score}/100 "
        f"(confidence: {probs[pred_idx]*100:.1f}%).",
        f"Matched {len(skill_matches['matched_mandatory'])}/{max(1, len(jd_parsed['mandatory_skills']))} "
        f"mandatory skills (core skill coverage: {struct_feats['core_mandatory_coverage']*100:.0f}%).",
    ]
    if struct_feats["keyword_stuffing_risk"] >= 0.75:
        explanation_parts.append(
            "Caution: High keyword-stuffing risk detected (several listed skills lack supporting experience bullets)."
        )
    if confirmed_mismatches:
        explanation_parts.append(
            "Confirmed mismatches: " + "; ".join(confirmed_mismatches[:4]) + "."
        )
    if missing_information:
        explanation_parts.append(
            "Missing resume information (unverified, not treated as confirmed mismatch): "
            + "; ".join(missing_information)
            + "."
        )
    if res_parsed["domain"] != jd_parsed["domain"]:
        explanation_parts.append(
            f"Domain context note: Resume aligns with '{res_parsed['domain']}' while JD targets '{jd_parsed['domain']}'."
        )

    return {
        "matching_score": float(matching_score),
        "suitability": str(suitability),
        "score_interpretation": {
            "band": suitability,
            "band_range": list(SCORE_BANDS[suitability]["range"]),
            "meaning": SCORE_BANDS[suitability]["meaning"],
        },
        "class_probabilities": {
            SUITABILITY_LABELS[i]: round(float(probs[i]), 4) for i in range(len(SUITABILITY_LABELS))
        },
        "matched_skills": list(skill_matches["matched_all"]),
        "missing_mandatory_requirements": missing_mandatory_reqs,
        "missing_information": missing_information,
        "confirmed_mismatches": confirmed_mismatches,
        "experience_and_qualification_assessment": exp_qual_assessment,
        "prediction_explanation": " ".join(explanation_parts),
        "explanation_details": {
            "mandatory_skill_coverage": round(float(struct_feats["mandatory_skill_coverage"]), 3),
            "core_mandatory_coverage": round(float(struct_feats["core_mandatory_coverage"]), 3),
            "preferred_skill_coverage": round(float(struct_feats["preferred_skill_coverage"]), 3),
            "verified_skill_ratio": round(float(struct_feats["verified_skill_ratio"]), 3),
            "keyword_stuffing_risk": round(float(struct_feats["keyword_stuffing_risk"]), 3),
            "unseen_skill_matches": int(struct_feats["unseen_skill_match_count"]),
            "word_tfidf_cosine": round(w_cos, 3),
            "inferred_candidate_domain": res_parsed["domain"],
            "inferred_job_domain": jd_parsed["domain"],
        },
        "model_used": str(artifacts["best_model_name"]),
    }
