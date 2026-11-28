"""Independent Research & Synthetic Dataset Generation + Quality Cleaning Pipeline.

Generates realistic, domain-diverse Resume <-> Job Description pairs with:
- Ground-truth suitability labels ("Unsuitable", "Partially Suitable", "Suitable")
  and continuous suitability scores (0-100) derived from latent candidate/job specs
  plus realistic evaluator noise near boundaries.
- Intentional real-world data quality challenges in raw data:
  * Duplicate pairs
  * Inconsistent skill aliases & casing (py, k8s, tf, Postgres, etc.)
  * PDF-style line-wrap / bullet artifacts
  * Missing resume sections (~12% omit experience or education explicitly)
  * Keyword-stuffed resumes (skills listed without experience/project evidence)
  * Cross-domain traps (shared generic skills like Python/SQL/Git)
  * Corrupted / empty records (~1.5%) caught & removed in preprocessing
- Separate Out-of-Distribution (OOD) test dataset covering unseen domains & skills
  (Robotics & Embedded Systems, Bioinformatics & Clinical AI, Quant FinTech & Risk).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    GENERIC_SUPPORT_SKILLS,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    REPORTS_DIR,
)

# Domain specifications: (role_titles, core_skills, secondary_skills, preferred_skills, edu_fields)
IN_DIST_SPECS: dict[str, dict[str, Any]] = {
    "Data Science & ML": {
        "roles": [
            ("Junior Data Scientist", 1, 2, "cs_ai"),
            ("Machine Learning Engineer", 3, 2, "cs_ai"),
            ("Senior Applied AI Scientist", 5, 3, "data_stats"),
        ],
        "core": [
            "python",
            "sql",
            "pandas",
            "numpy",
            "scikit-learn",
            "machine learning",
            "feature engineering",
            "statistics",
        ],
        "advanced": [
            "deep learning",
            "pytorch",
            "tensorflow",
            "xgboost",
            "lightgbm",
            "natural language processing",
            "computer vision",
            "mlflow",
            "huggingface",
            "large language models",
            "retrieval augmented generation",
        ],
        "preferred": ["aws", "gcp", "docker", "spark", "airflow", "a/b testing", "git"],
        "edu_fields": ["Computer Science", "Data Science", "Statistics", "Applied Mathematics"],
        "field_code": "cs_ai",
    },
    "Backend Engineering": {
        "roles": [
            ("Junior Backend Developer", 1, 2, "cs_ai"),
            ("Backend Software Engineer", 3, 2, "cs_ai"),
            ("Senior Distributed Systems Engineer", 6, 2, "cs_ai"),
        ],
        "core": [
            "python",
            "java",
            "go",
            "rest apis",
            "postgresql",
            "sql",
            "microservices",
            "unit testing",
        ],
        "advanced": [
            "fastapi",
            "django",
            "spring boot",
            "node.js",
            "redis",
            "kafka",
            "system design",
            "graphql",
            "mongodb",
        ],
        "preferred": ["docker", "kubernetes", "aws", "ci/cd", "linux", "git"],
        "edu_fields": ["Computer Science", "Software Engineering", "Information Technology"],
        "field_code": "cs_ai",
    },
    "Frontend & Fullstack": {
        "roles": [
            ("Junior Frontend Engineer", 1, 2, "cs_ai"),
            ("Full Stack Web Developer", 3, 2, "cs_ai"),
            ("Senior Frontend Architect", 5, 2, "cs_ai"),
        ],
        "core": [
            "javascript",
            "typescript",
            "react",
            "html",
            "css",
            "rest apis",
            "responsive design",
        ],
        "advanced": [
            "next.js",
            "vue.js",
            "angular",
            "redux",
            "tailwind css",
            "node.js",
            "webpack",
            "jest",
            "accessibility",
        ],
        "preferred": ["git", "docker", "ci/cd", "graphql", "agile"],
        "edu_fields": ["Computer Science", "Software Engineering", "Information Technology"],
        "field_code": "cs_ai",
    },
    "Cloud & DevOps": {
        "roles": [
            ("Junior Cloud Support Engineer", 1, 2, "engineering"),
            ("DevOps / Platform Engineer", 3, 2, "cs_ai"),
            ("Senior Site Reliability Engineer", 5, 2, "cs_ai"),
        ],
        "core": [
            "aws",
            "docker",
            "kubernetes",
            "linux",
            "ci/cd",
            "terraform",
            "networking",
        ],
        "advanced": [
            "gcp",
            "azure",
            "prometheus",
            "grafana",
            "ansible",
            "helm",
            "iam security",
            "python",
        ],
        "preferred": ["git", "go", "agile", "postgresql"],
        "edu_fields": ["Computer Science", "Information Technology", "Telecommunications Engineering"],
        "field_code": "engineering",
    },
    "Data Analytics & BI": {
        "roles": [
            ("Junior Data Analyst", 0, 2, "data_stats"),
            ("Business Intelligence Analyst", 2, 2, "data_stats"),
            ("Senior Analytics Engineer", 4, 3, "data_stats"),
        ],
        "core": [
            "sql",
            "excel",
            "tableau",
            "power bi",
            "data visualization",
            "statistics",
            "etl",
        ],
        "advanced": [
            "python",
            "pandas",
            "bigquery",
            "snowflake",
            "dbt",
            "looker",
            "data modeling",
            "a/b testing",
            "r",
        ],
        "preferred": ["git", "airflow", "stakeholder management", "kpi analysis"],
        "edu_fields": ["Statistics", "Analytics", "Economics", "Data Science"],
        "field_code": "data_stats",
    },
    "Product & Business Analysis": {
        "roles": [
            ("Associate Product Analyst", 1, 2, "business_finance"),
            ("Technical Business Analyst", 3, 2, "business_finance"),
            ("Senior Product Manager", 5, 3, "business_finance"),
        ],
        "core": [
            "product strategy",
            "roadmapping",
            "stakeholder management",
            "requirements gathering",
            "kpi analysis",
            "agile",
            "scrum",
        ],
        "advanced": [
            "user research",
            "market research",
            "sql",
            "jira",
            "a/b testing",
            "data visualization",
            "tableau",
        ],
        "preferred": ["excel", "power bi", "python", "communication"],
        "edu_fields": ["Business Administration", "MBA", "Economics", "Finance"],
        "field_code": "business_finance",
    },
}

# Unseen Out-of-Distribution domains and skills NEVER present in training data
OOD_SPECS: dict[str, dict[str, Any]] = {
    "Robotics & Embedded Systems": {
        "roles": [
            ("Embedded Firmware Engineer", 2, 2, "engineering"),
            ("Senior Robotics SLAM Engineer", 5, 3, "engineering"),
        ],
        "core": ["ros2", "c++", "rtos", "stm32", "can bus", "firmware"],
        "advanced": ["gazebo", "lidar", "slam", "kalman filter", "embedded linux"],
        "preferred": ["python", "git", "ci/cd"],
        "edu_fields": ["Robotics", "Mechatronics", "Electrical Engineering"],
        "field_code": "engineering",
    },
    "Bioinformatics & Clinical AI": {
        "roles": [
            ("Bioinformatics Analyst", 2, 3, "healthcare_bio"),
            ("Senior Clinical Genomics Scientist", 4, 4, "healthcare_bio"),
        ],
        "core": ["biopython", "snakemake", "rna-seq", "gatk", "genomics", "r"],
        "advanced": ["nextflow", "hl7 fhir", "dicom", "proteomics", "python"],
        "preferred": ["sql", "docker", "aws"],
        "edu_fields": ["Bioinformatics", "Genomics", "Biotechnology"],
        "field_code": "healthcare_bio",
    },
    "Quantitative FinTech & Risk": {
        "roles": [
            ("Quantitative Risk Analyst", 2, 3, "data_stats"),
            ("Senior Quant Credit Engineer", 5, 3, "data_stats"),
        ],
        "core": ["stochastic calculus", "quantlib", "var modeling", "credit scoring", "monte carlo"],
        "advanced": ["fix protocol", "basel iii", "kdb+", "python", "sql"],
        "preferred": ["c++", "git", "linux"],
        "edu_fields": ["Quantitative Finance", "Applied Mathematics", "Econometrics"],
        "field_code": "data_stats",
    },
}

ALIAS_SURFACE_VARIANTS: dict[str, list[str]] = {
    "python": ["Python", "py", "Python 3"],
    "scikit-learn": ["scikit-learn", "sklearn", "Scikit Learn"],
    "tensorflow": ["TensorFlow", "tf"],
    "pytorch": ["PyTorch", "torch"],
    "postgresql": ["PostgreSQL", "Postgres", "psql"],
    "kubernetes": ["Kubernetes", "k8s"],
    "javascript": ["JavaScript", "JS", "ES6"],
    "typescript": ["TypeScript", "TS"],
    "react": ["React", "ReactJS", "React.js"],
    "node.js": ["Node.js", "NodeJS"],
    "power bi": ["Power BI", "PowerBI"],
    "aws": ["AWS", "Amazon Web Services"],
    "gcp": ["GCP", "Google Cloud"],
    "natural language processing": ["NLP", "Natural Language Processing"],
    "machine learning": ["Machine Learning", "ML"],
    "deep learning": ["Deep Learning", "DL"],
    "ci/cd": ["CI/CD", "CICD", "GitHub Actions"],
    "rest apis": ["REST APIs", "RESTful API"],
}

EDU_DEGREE_STRINGS: dict[int, list[str]] = {
    1: ["Diploma in", "Associate Degree in"],
    2: ["B.Tech in", "B.Sc. in", "Bachelor's in", "B.E. in"],
    3: ["M.Tech in", "M.Sc. in", "Master's in", "MBA in"],
    4: ["Ph.D. in", "Doctorate in"],
}


def _surface_skill(skill: str, rng: random.Random, use_aliases: bool = True) -> str:
    if use_aliases and skill in ALIAS_SURFACE_VARIANTS:
        return rng.choice(ALIAS_SURFACE_VARIANTS[skill])
    return skill.title() if len(skill) > 3 else skill.upper()


def _render_job_description(spec: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    role_title, min_years, min_edu, _ = rng.choice(spec["roles"])
    req_core = rng.sample(spec["core"], k=min(len(spec["core"]), rng.randint(4, min(6, len(spec["core"])))))
    req_adv = rng.sample(spec["advanced"], k=rng.randint(1, 3))
    mandatory = list(dict.fromkeys(req_core + req_adv))
    remaining_pref = [s for s in spec["preferred"] + spec["advanced"] if s not in mandatory]
    preferred = rng.sample(remaining_pref, k=min(len(remaining_pref), rng.randint(2, 3)))
    edu_field = rng.choice(spec["edu_fields"])
    deg_map = {1: "Diploma", 2: "Bachelor's degree", 3: "Master's degree", 4: "PhD"}

    exp_phrase = (
        "0-1 years (Entry-level / Fresher welcome)"
        if min_years == 0
        else f"{min_years}+ years of hands-on experience"
    )
    jd_text = (
        f"Job Title: {role_title}\n"
        f"Summary: We are seeking a {role_title} to design, build, and scale production solutions.\n"
        f"Requirements:\n"
        f"- Experience: {exp_phrase} in relevant projects or production systems.\n"
        f"- Education: {deg_map[min_edu]} in {edu_field} or related field.\n"
        f"- Required Skills: {', '.join(_surface_skill(s, rng, use_aliases=False) for s in mandatory)}\n"
        f"Responsibilities:\n"
        f"- Collaborate with cross-functional teams to deliver reliable, measurable outcomes.\n"
        f"- Build and maintain solutions using {mandatory[0]} and {mandatory[1]}.\n"
        f"Preferred / Nice to Have:\n"
        f"- {', '.join(_surface_skill(s, rng, use_aliases=False) for s in preferred)}"
    )
    return {
        "role_title": role_title,
        "min_years": float(min_years),
        "min_edu": int(min_edu),
        "edu_field": edu_field,
        "field_code": spec["field_code"],
        "mandatory_skills": mandatory,
        "preferred_skills": preferred,
        "jd_text": jd_text,
    }


def _render_resume(
    candidate_spec: dict[str, Any],
    rng: random.Random,
    inject_aliases: bool = True,
    omit_experience: bool = False,
    omit_education: bool = False,
    keyword_stuffed: bool = False,
    pdf_noise: bool = False,
) -> str:
    role_label = candidate_spec["headline"]
    years = candidate_spec["years"]
    skills = candidate_spec["skills"]
    edu_level = candidate_spec["edu_level"]
    edu_field = candidate_spec["edu_field"]

    lines: list[str] = [f"Candidate Profile | {role_label}"]

    if not omit_experience:
        if years < 1.0:
            lines.append("Summary: Recent graduate / fresher passionate about building practical solutions.")
        else:
            lines.append(
                f"Summary: {role_label} with {years:g}+ years of experience delivering production systems."
            )
    else:
        lines.append("Summary: Motivated technologist focused on clean, impactful engineering work.")

    surface_skills = [_surface_skill(s, rng, use_aliases=inject_aliases) for s in skills]
    if keyword_stuffed:
        # Dump lots of skills in the header without backing them up in experience bullets
        lines.append("Technical Skills: " + ", ".join(surface_skills))
        lines.append("Experience:")
        lines.append("- General Operations Coordinator (2022 - 2023): Coordinated meetings, maintained spreadsheets, and assisted stakeholders.")
    else:
        lines.append("Technical Skills: " + ", ".join(surface_skills))
        lines.append("Experience:")
        if not omit_experience:
            start_y = max(2010, 2026 - max(1, int(round(years))))
            lines.append(f"- {role_label} ({start_y} - Present):")
        else:
            lines.append(f"- {role_label}:")

        # Ground top skills in real action bullets
        grounded = surface_skills[: min(6, len(surface_skills))]
        if len(grounded) >= 2:
            lines.append(f"  * Designed and deployed production workflows using {grounded[0]}, {grounded[1]}.")
        if len(grounded) >= 4:
            lines.append(f"  * Built automated pipelines and evaluation suites with {grounded[2]} and {grounded[3]}.")
        if len(grounded) >= 6:
            lines.append(f"  * Optimized reliability and performance leveraging {grounded[4]} and {grounded[5]}.")

    if not omit_education and edu_level > 0:
        deg_prefix = rng.choice(EDU_DEGREE_STRINGS[edu_level])
        lines.append(f"Education: {deg_prefix} {edu_field}")

    text = "\n".join(lines)
    if pdf_noise:
        # Simulate PDF extraction artifacts: bullet symbols & extra spacing
        text = text.replace("- ", "• ").replace(": ", ":\n  ")
    return text


def _compute_latent_ground_truth(
    cand: dict[str, Any],
    jd: dict[str, Any],
    keyword_stuffed: bool,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[str, float]:
    """Compute realistic latent suitability label & score from true candidate & JD specs."""
    cand_skills = set(cand["skills"])
    mand_skills = jd["mandatory_skills"]
    pref_skills = jd["preferred_skills"]

    mand_hits = [s for s in mand_skills if s in cand_skills]
    non_generic_mand = [s for s in mand_skills if s not in GENERIC_SUPPORT_SKILLS]
    non_generic_hits = [s for s in non_generic_mand if s in cand_skills]

    mand_cov = len(mand_hits) / max(1, len(mand_skills))
    core_cov = len(non_generic_hits) / max(1, len(non_generic_mand))
    pref_cov = sum(1 for s in pref_skills if s in cand_skills) / max(1, len(pref_skills))

    # Keyword-stuffed candidates do not actually possess deep applied mastery
    effective_skill_score = (0.65 * core_cov + 0.35 * mand_cov) * (0.48 if keyword_stuffed else 1.0)

    # Experience alignment
    exp_diff = cand["years"] - jd["min_years"]
    if jd["min_years"] == 0:
        exp_score = 1.0 if cand["years"] <= 3 else 0.9
    elif exp_diff >= 0:
        exp_score = 1.0
    elif exp_diff >= -1.0:
        exp_score = 0.72
    elif exp_diff >= -2.0:
        exp_score = 0.45
    else:
        exp_score = 0.15

    # Education alignment
    if cand["edu_level"] >= jd["min_edu"]:
        edu_score = 1.0 if cand["field_code"] == jd["field_code"] else 0.82
    elif cand["edu_level"] == jd["min_edu"] - 1:
        edu_score = 0.65
    else:
        edu_score = 0.30

    # Domain relevance
    domain_score = 1.0 if cand["domain"] == jd["domain"] else (
        0.55 if cand["field_code"] == jd["field_code"] else 0.25
    )

    raw_score = 100.0 * (
        0.52 * effective_skill_score
        + 0.22 * exp_score
        + 0.14 * edu_score
        + 0.12 * domain_score
        + 0.04 * pref_cov
    )
    # Add realistic human-rater variance
    noisy_score = float(np.clip(raw_score + np_rng.normal(0.0, 3.2), 2.0, 99.0))

    # Guardrails reflecting realistic hiring bars
    if keyword_stuffed and noisy_score > 58:
        noisy_score = float(np.clip(42.0 + np_rng.normal(0, 4.0), 15.0, 56.0))
    if core_cov < 0.25 and noisy_score > 44:
        noisy_score = float(np.clip(28.0 + np_rng.normal(0, 4.5), 5.0, 43.0))

    if noisy_score >= 75.0:
        label = "Suitable"
    elif noisy_score >= 45.0:
        label = "Partially Suitable"
    else:
        label = "Unsuitable"

    # ~3.5% boundary ambiguity noise
    if rng.random() < 0.035:
        if 71.0 <= noisy_score <= 78.0:
            label = "Partially Suitable" if label == "Suitable" else "Suitable"
        elif 41.0 <= noisy_score <= 48.0:
            label = "Unsuitable" if label == "Partially Suitable" else "Partially Suitable"

    return label, round(noisy_score, 2)


def _generate_domain_pool(
    specs: dict[str, dict[str, Any]],
    n_jds_per_domain: int,
    n_resumes_per_domain: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    jds: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    jd_counter = 1
    res_counter = 1

    for domain, spec in specs.items():
        for _ in range(n_jds_per_domain):
            jd_info = _render_job_description(spec, rng)
            jd_info["jd_id"] = f"JD_{jd_counter:04d}"
            jd_info["domain"] = domain
            jds.append(jd_info)
            jd_counter += 1

        all_dom_skills = spec["core"] + spec["advanced"] + spec["preferred"]
        for _ in range(n_resumes_per_domain):
            role_title, base_years, base_edu, _ = rng.choice(spec["roles"])
            years = round(max(0.5, base_years + rng.uniform(-1.0, 3.0)), 1)
            skill_k = rng.randint(4, min(len(all_dom_skills), 11))
            chosen_skills = rng.sample(all_dom_skills, k=skill_k)
            edu_level = min(4, max(1, base_edu + rng.choice([0, 0, 0, 1, -1])))
            candidates.append(
                {
                    "resume_id": f"RES_{res_counter:04d}",
                    "domain": domain,
                    "headline": role_title,
                    "years": years,
                    "skills": chosen_skills,
                    "edu_level": edu_level,
                    "edu_field": rng.choice(spec["edu_fields"]),
                    "field_code": spec["field_code"],
                }
            )
            res_counter += 1

    return jds, candidates


def _build_pairs(
    jds: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    pairs_per_candidate: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    inject_raw_defects: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    jds_by_domain: dict[str, list[dict[str, Any]]] = {}
    for jd in jds:
        jds_by_domain.setdefault(jd["domain"], []).append(jd)

    all_domains = list(jds_by_domain.keys())

    for cand in candidates:
        same_dom_jds = jds_by_domain[cand["domain"]]
        other_doms = [d for d in all_domains if d != cand["domain"]]

        for p_idx in range(pairs_per_candidate):
            # Mix same-domain matches, partial matches, and cross-domain mismatches
            roll = rng.random()
            keyword_stuffed = False
            omit_exp = False
            omit_edu = False
            cand_copy = dict(cand)
            cand_copy["skills"] = list(cand["skills"])

            if roll < 0.42:
                # Same domain, realistic match or partial match
                jd = rng.choice(same_dom_jds)
                if rng.random() < 0.55:
                    # Boost alignment for strong suitable examples
                    extra = [s for s in jd["mandatory_skills"] if s not in cand_copy["skills"]]
                    take = rng.randint(min(2, len(extra)), len(extra)) if extra else 0
                    cand_copy["skills"].extend(extra[:take])
                    if cand_copy["years"] < jd["min_years"] and rng.random() < 0.65:
                        cand_copy["years"] = jd["min_years"] + rng.uniform(0.5, 2.0)
            elif roll < 0.72:
                # Same domain, but partial gaps (fewer skills or lower experience)
                jd = rng.choice(same_dom_jds)
                if len(cand_copy["skills"]) > 4:
                    cand_copy["skills"] = rng.sample(cand_copy["skills"], k=rng.randint(2, 4))
                if rng.random() < 0.45:
                    cand_copy["years"] = max(0.5, jd["min_years"] - rng.uniform(1.5, 3.0))
            elif roll < 0.88:
                # Cross-domain mismatch (often shares generic Python/SQL/Git!)
                other_dom = rng.choice(other_doms)
                jd = rng.choice(jds_by_domain[other_dom])
            else:
                # Keyword-stuffed adversarial resume targeting a JD
                jd = rng.choice(same_dom_jds)
                keyword_stuffed = True
                cand_copy["skills"] = list(dict.fromkeys(jd["mandatory_skills"] + ["git", "agile"]))
                cand_copy["years"] = 1.0

            if rng.random() < 0.12:
                omit_exp = True
            if rng.random() < 0.10:
                omit_edu = True

            pdf_noise = rng.random() < 0.20
            resume_text = _render_resume(
                cand_copy,
                rng=rng,
                inject_aliases=True,
                omit_experience=omit_exp,
                omit_education=omit_edu,
                keyword_stuffed=keyword_stuffed,
                pdf_noise=pdf_noise,
            )

            label, gt_score = _compute_latent_ground_truth(
                cand_copy, jd, keyword_stuffed=keyword_stuffed, rng=rng, np_rng=np_rng
            )

            rows.append(
                {
                    "pair_id": f"{cand['resume_id']}_{jd['jd_id']}_{p_idx}",
                    "resume_id": cand["resume_id"],
                    "jd_id": jd["jd_id"],
                    "candidate_domain": cand["domain"],
                    "job_domain": jd["domain"],
                    "job_role": jd["role_title"],
                    "resume_text": resume_text,
                    "job_description": jd["jd_text"],
                    "suitability": label,
                    "ground_truth_score": gt_score,
                    "is_missing_exp_in_text": omit_exp,
                    "is_missing_edu_in_text": omit_edu,
                    "is_keyword_stuffed": keyword_stuffed,
                    "latent_cand_years": round(cand_copy["years"], 2),
                    "latent_req_years": round(jd["min_years"], 2),
                }
            )

    if inject_raw_defects:
        # Inject intentional raw data defects (duplicates, empty/corrupted texts) to audit & clean
        n_dups = max(10, int(0.025 * len(rows)))
        dups = [dict(r) for r in rng.sample(rows, k=n_dups)]
        rows.extend(dups)

        # Corrupted / blank entries
        corrupted = [
            {
                "pair_id": "CORRUPT_001",
                "resume_id": "RES_CORRUPT_1",
                "jd_id": jds[0]["jd_id"],
                "candidate_domain": "Unknown",
                "job_domain": jds[0]["domain"],
                "job_role": jds[0]["role_title"],
                "resume_text": "",
                "job_description": jds[0]["jd_text"],
                "suitability": "Unsuitable",
                "ground_truth_score": 0.0,
                "is_missing_exp_in_text": True,
                "is_missing_edu_in_text": True,
                "is_keyword_stuffed": False,
                "latent_cand_years": 0.0,
                "latent_req_years": jds[0]["min_years"],
            },
            {
                "pair_id": "CORRUPT_002",
                "resume_id": "RES_CORRUPT_2",
                "jd_id": jds[1]["jd_id"],
                "candidate_domain": "Unknown",
                "job_domain": jds[1]["domain"],
                "job_role": jds[1]["role_title"],
                "resume_text": "N/A - corrupted pdf stream ###",
                "job_description": jds[1]["jd_text"],
                "suitability": None,
                "ground_truth_score": np.nan,
                "is_missing_exp_in_text": True,
                "is_missing_edu_in_text": True,
                "is_keyword_stuffed": False,
                "latent_cand_years": 0.0,
                "latent_req_years": jds[1]["min_years"],
            },
            {
                "pair_id": "CORRUPT_003",
                "resume_id": candidates[0]["resume_id"],
                "jd_id": "JD_CORRUPT_1",
                "candidate_domain": candidates[0]["domain"],
                "job_domain": "Unknown",
                "job_role": "Unknown",
                "resume_text": rows[0]["resume_text"],
                "job_description": "   ",
                "suitability": "Partially Suitable",
                "ground_truth_score": 50.0,
                "is_missing_exp_in_text": False,
                "is_missing_edu_in_text": False,
                "is_keyword_stuffed": False,
                "latent_cand_years": 2.0,
                "latent_req_years": 2.0,
            },
        ]
        rows.extend(corrupted)
        rng.shuffle(rows)

    return rows


def clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit and clean raw dataset, returning cleaned DataFrame and quality report."""
    initial_count = len(raw_df)
    missing_label_count = int(raw_df["suitability"].isna().sum())
    empty_text_mask = (
        raw_df["resume_text"].fillna("").str.strip().str.len() < 25
    ) | (raw_df["job_description"].fillna("").str.strip().str.len() < 25)
    empty_text_count = int(empty_text_mask.sum())

    df = raw_df.dropna(subset=["suitability", "ground_truth_score"]).copy()
    df = df[
        (df["resume_text"].fillna("").str.strip().str.len() >= 25)
        & (df["job_description"].fillna("").str.strip().str.len() >= 25)
    ].copy()

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["resume_text", "job_description"]).reset_index(drop=True)
    duplicate_count = before_dedup - len(df)

    report = {
        "raw_row_count": initial_count,
        "dropped_missing_target": missing_label_count,
        "dropped_corrupted_or_short_text": empty_text_count,
        "dropped_exact_duplicates": duplicate_count,
        "clean_row_count": len(df),
        "unique_resumes": int(df["resume_id"].nunique()),
        "unique_jds": int(df["jd_id"].nunique()),
        "class_distribution": df["suitability"].value_counts().to_dict(),
        "missing_exp_in_text_rate": round(float(df["is_missing_exp_in_text"].mean()), 4),
        "missing_edu_in_text_rate": round(float(df["is_missing_edu_in_text"].mean()), 4),
        "keyword_stuffed_rate": round(float(df["is_keyword_stuffed"].mean()), 4),
    }
    return df, report


def generate_datasets(seed: int = RANDOM_SEED) -> dict[str, Path]:
    """Generate raw, cleaned in-distribution, and OOD datasets plus quality report."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    in_jds, in_cands = _generate_domain_pool(
        IN_DIST_SPECS, n_jds_per_domain=15, n_resumes_per_domain=75, rng=rng
    )
    raw_rows = _build_pairs(
        in_jds, in_cands, pairs_per_candidate=4, rng=rng, np_rng=np_rng, inject_raw_defects=True
    )
    raw_df = pd.DataFrame(raw_rows)
    raw_path = RAW_DATA_DIR / "resumes_and_jds_raw.csv"
    raw_df.to_csv(raw_path, index=False)

    clean_df, quality_report = clean_dataset(raw_df)
    clean_path = PROCESSED_DATA_DIR / "dataset_clean.csv"
    clean_df.to_csv(clean_path, index=False)

    # Separate OOD dataset with unseen domains and skills
    ood_rng = random.Random(seed + 1001)
    ood_np_rng = np.random.default_rng(seed + 1001)
    ood_jds, ood_cands = _generate_domain_pool(
        OOD_SPECS, n_jds_per_domain=6, n_resumes_per_domain=24, rng=ood_rng
    )
    ood_rows = _build_pairs(
        ood_jds,
        ood_cands,
        pairs_per_candidate=3,
        rng=ood_rng,
        np_rng=ood_np_rng,
        inject_raw_defects=False,
    )
    ood_df = pd.DataFrame(ood_rows)
    ood_path = PROCESSED_DATA_DIR / "unseen_ood_test.csv"
    ood_df.to_csv(ood_path, index=False)

    quality_report["ood_row_count"] = len(ood_df)
    quality_report["ood_class_distribution"] = ood_df["suitability"].value_counts().to_dict()
    quality_report["ood_domains"] = sorted(ood_df["job_domain"].unique().tolist())

    report_path = REPORTS_DIR / "data_quality_report.json"
    report_path.write_text(json.dumps(quality_report, indent=2), encoding="utf-8")

    return {
        "raw": raw_path,
        "clean": clean_path,
        "ood": ood_path,
        "quality_report": report_path,
    }


if __name__ == "__main__":
    paths = generate_datasets()
    print("Generated datasets:")
    for k, v in paths.items():
        print(f"  {k}: {v}")
