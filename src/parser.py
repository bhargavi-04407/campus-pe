"""Unstructured Resume, Job Description, and PDF Text Parsing Utilities.

Designed to extract structured evidence (skills, years of experience, education level
and field, mandatory vs preferred requirements, domain signals) while explicitly
distinguishing MISSING INFORMATION from CONFIRMED MISMATCHES and supporting
unseen/out-of-vocabulary skills dynamically.
"""

from __future__ import annotations

import functools
import io
import re
from datetime import datetime
from typing import Any, BinaryIO

from pypdf import PdfReader

from src.config import (
    EDUCATION_FIELDS,
    EDUCATION_LEVELS,
    GENERIC_SUPPORT_SKILLS,
    KNOWN_CANONICAL_SKILLS,
    SKILL_ALIASES,
)

CURRENT_YEAR = datetime.now().year

# Pre-compile boundary-safe skill matchers for all known skills and aliases
_ALL_SKILL_FORMS: dict[str, str] = {}
for _canonical in KNOWN_CANONICAL_SKILLS:
    _ALL_SKILL_FORMS[_canonical] = _canonical
for _alias, _canonical in SKILL_ALIASES.items():
    _ALL_SKILL_FORMS[_alias.lower()] = _canonical

# Sort longest first to match multi-word phrases cleanly
_SORTED_SKILL_FORMS = sorted(_ALL_SKILL_FORMS.keys(), key=len, reverse=True)
_SKILL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"(?<![a-z0-9_+#])" + re.escape(term) + r"(?![a-z0-9_+#]|\.[a-z0-9])",
            flags=re.IGNORECASE,
        ),
        canonical,
    )
    for term, canonical in ((t, _ALL_SKILL_FORMS[t]) for t in _SORTED_SKILL_FORMS)
]

_STOP_PHRASES = {
    "and",
    "or",
    "with",
    "in",
    "for",
    "to",
    "of",
    "the",
    "a",
    "an",
    "experience",
    "years",
    "year",
    "yrs",
    "knowledge",
    "strong",
    "good",
    "excellent",
    "skills",
    "skill",
    "proficiency",
    "proficient",
    "familiarity",
    "understanding",
    "ability",
    "working",
    "hands-on",
    "hands on",
    "degree",
    "bachelor",
    "bachelor's",
    "master",
    "master's",
    "phd",
    "equivalent",
    "required",
    "mandatory",
    "must have",
    "preferred",
    "nice to have",
    "bonus",
    "plus",
    "candidates",
    "candidate",
    "role",
    "position",
    "team",
    "work",
    "using",
    "including",
    "such as",
    "etc",
    "tools",
    "frameworks",
    "technologies",
    "platforms",
    "related field",
    "minimum",
    "at least",
}

_DOMAIN_KEYWORDS: dict[str, set[str]] = {
    "Data Science & ML": {
        "machine learning",
        "deep learning",
        "scikit-learn",
        "tensorflow",
        "pytorch",
        "xgboost",
        "lightgbm",
        "natural language processing",
        "computer vision",
        "feature engineering",
        "mlflow",
        "huggingface",
        "large language models",
        "data scientist",
        "ml engineer",
        "predictive modeling",
    },
    "Backend Engineering": {
        "fastapi",
        "django",
        "flask",
        "spring boot",
        "node.js",
        "express",
        "rest apis",
        "graphql",
        "microservices",
        "postgresql",
        "redis",
        "kafka",
        "system design",
        "backend",
        "java",
        "go",
    },
    "Frontend & Fullstack": {
        "javascript",
        "typescript",
        "react",
        "next.js",
        "vue.js",
        "angular",
        "html",
        "css",
        "tailwind css",
        "redux",
        "webpack",
        "jest",
        "frontend",
        "full stack",
        "ui",
    },
    "Cloud & DevOps": {
        "aws",
        "gcp",
        "azure",
        "docker",
        "kubernetes",
        "terraform",
        "ci/cd",
        "prometheus",
        "grafana",
        "ansible",
        "helm",
        "devops",
        "sre",
        "site reliability",
        "cloud engineer",
    },
    "Data Analytics & BI": {
        "tableau",
        "power bi",
        "looker",
        "data visualization",
        "data modeling",
        "etl",
        "bigquery",
        "snowflake",
        "data analyst",
        "business intelligence",
        "dashboard",
        "kpi analysis",
    },
    "Product & Business Analysis": {
        "product strategy",
        "roadmapping",
        "stakeholder management",
        "requirements gathering",
        "user research",
        "product manager",
        "business analyst",
        "market research",
        "product owner",
        "kpi analysis",
    },
    "Robotics & Embedded Systems": {
        "ros2",
        "ros",
        "gazebo",
        "rtos",
        "embedded",
        "firmware",
        "stm32",
        "can bus",
        "lidar",
        "slam",
        "kalman filter",
        "robotics",
        "microcontroller",
    },
    "Bioinformatics & Clinical AI": {
        "biopython",
        "snakemake",
        "nextflow",
        "rna-seq",
        "gatk",
        "genomics",
        "hl7 fhir",
        "fhir",
        "dicom",
        "bioinformatics",
        "clinical",
        "proteomics",
    },
    "Quantitative FinTech & Risk": {
        "stochastic calculus",
        "quantlib",
        "fix protocol",
        "var modeling",
        "credit scoring",
        "basel iii",
        "kdb+",
        "monte carlo",
        "quantitative",
        "risk modeling",
        "algorithmic trading",
    },
}

_FIELD_KEYWORDS: dict[str, set[str]] = {
    "cs_ai": {
        "computer science",
        "artificial intelligence",
        "machine learning",
        "software engineering",
        "information technology",
        "computational",
        "informatics",
        "cs",
        "it",
    },
    "data_stats": {
        "data science",
        "statistics",
        "applied mathematics",
        "mathematics",
        "quantitative",
        "analytics",
        "econometrics",
        "operations research",
    },
    "engineering": {
        "electrical engineering",
        "electronics",
        "mechanical engineering",
        "robotics",
        "mechatronics",
        "telecommunications",
        "engineering",
    },
    "business_finance": {
        "business administration",
        "mba",
        "finance",
        "economics",
        "management",
        "commerce",
        "marketing",
        "accounting",
    },
    "healthcare_bio": {
        "bioinformatics",
        "biology",
        "biotechnology",
        "biomedical",
        "genomics",
        "public health",
        "life sciences",
        "medicine",
    },
}


def extract_text_from_pdf(source: bytes | BinaryIO | str) -> str:
    """Extract clean plain text from a PDF file path, file-like stream, or raw bytes."""
    if isinstance(source, bytes):
        stream: Any = io.BytesIO(source)
    else:
        stream = source

    reader = PdfReader(stream)
    pages_text: list[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            pages_text.append(txt)

    combined = "\n".join(pages_text)
    # Fix hyphenated line-wraps common in PDF extraction
    combined = re.sub(r"-\s*\n\s*", "", combined)
    combined = re.sub(r"[ \t]+", " ", combined)
    combined = re.sub(r"\n{3,}", "\n\n", combined)
    return combined.strip()


def normalize_text(text: str) -> str:
    """Clean raw resume or JD text while preserving punctuation relevant to tech skills."""
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u2022", "\n- ").replace("•", "\n- ").replace("▪", "\n- ")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def canonicalize_skill(token: str) -> str:
    """Map known aliases and normalize whitespace/casing for any skill phrase."""
    s = re.sub(r"\s+", " ", token.strip().lower())
    s = s.strip(".,;:()[]{}\"'`•-")
    return SKILL_ALIASES.get(s, s)


def _extract_known_skills(text: str) -> list[str]:
    """Extract canonical skills matching our known skill dictionary/aliases."""
    found: list[str] = []
    seen: set[str] = set()
    for pattern, canonical in _SKILL_PATTERNS:
        if pattern.search(text):
            if canonical not in seen:
                seen.add(canonical)
                found.append(canonical)
    return found


def _extract_dynamic_skill_candidates(text: str, section_headers: tuple[str, ...]) -> list[str]:
    """Extract unseen/novel skills dynamically from list-like skill/requirement sections.

    This enables handling unseen domains (e.g., ROS2, Nextflow, QuantLib, Polars)
    without needing them hardcoded in KNOWN_CANONICAL_SKILLS.
    """
    candidates: list[str] = []
    seen: set[str] = set()
    lines = text.split("\n")
    in_target_section = False

    header_regex = re.compile(
        r"^\s*(?:" + "|".join(re.escape(h) for h in section_headers) + r")\b[:\-]?\s*(.*)$",
        flags=re.IGNORECASE,
    )
    any_section_regex = re.compile(
        r"^\s*(?:summary|objective|about|experience|work history|employment|education|"
        r"projects|certifications|achievements|responsibilities|about us|benefits|compensation|"
        r"nice to have|preferred|bonus)\b[:\-]?",
        flags=re.IGNORECASE,
    )

    for line in lines:
        stripped = line.strip()
        if not stripped:
            in_target_section = False
            continue

        m = header_regex.match(stripped)
        if m:
            in_target_section = True
            inline_content = m.group(1).strip()
            if inline_content:
                _collect_tokens_from_fragment(inline_content, candidates, seen)
            continue

        if any_section_regex.match(stripped) and not header_regex.match(stripped):
            in_target_section = False
            continue

        if in_target_section:
            _collect_tokens_from_fragment(stripped, candidates, seen)

    return candidates


def _collect_tokens_from_fragment(
    fragment: str, candidates: list[str], seen: set[str]
) -> None:
    """Split a comma/pipe/bullet fragment into clean candidate skill tokens."""
    # Remove leading bullet markers or requirement boilerplate
    cleaned = re.sub(r"^[-*•\d.)]+\s*", "", fragment)
    # Split on delimiters commonly used in skills lists (including sentence-ending periods)
    parts = re.split(r"[,;|/•·]+|\.\s+|\band\b", cleaned, flags=re.IGNORECASE)
    for part in parts:
        token = canonicalize_skill(part)
        # Strip trailing/leading noise words
        token = re.sub(
            r"^(?:experience with|proficiency in|knowledge of|strong|hands-on|using|familiarity with)\s+",
            "",
            token,
        ).strip()
        if not token or len(token) < 2 or len(token) > 40:
            continue
        if token in _STOP_PHRASES:
            continue
        # Avoid full sentences (keep concise skill phrases <= 4 words)
        if len(token.split()) > 4:
            continue
        # Reject pure numbers or years phrases
        if re.fullmatch(r"\d+(?:\.\d+)?\+?\s*(?:years?|yrs?)?", token):
            continue
        if token not in seen:
            seen.add(token)
            candidates.append(token)


def extract_years_of_experience(text: str, is_jd: bool = False) -> tuple[float | None, bool, str]:
    """Extract years of experience and whether experience was explicitly mentioned.

    Returns:
        (years_float_or_None, is_mentioned_bool, evidence_str)
    """
    lowered = text.lower()

    # Check explicit "X+ years" or "X-Y years" mentions
    range_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*[-–to]+\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        lowered,
    )
    single_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+(?:relevant|industry|professional|hands-on|work|software|data|ml))?\s*(?:experience|exp)?",
        lowered,
    )

    if is_jd:
        # For JDs, check experience-related lines specifically to avoid picking up company age ("10 years in business")
        exp_lines = [
            ln
            for ln in lowered.split("\n")
            if any(
                kw in ln
                for kw in (
                    "experience",
                    "exp",
                    "minimum",
                    "required",
                    "years",
                    "yrs",
                    "senior",
                    "junior",
                    "mid-level",
                    "entry",
                    "fresher",
                )
            )
        ]
        search_area = "\n".join(exp_lines) if exp_lines else lowered
        jd_ranges = re.findall(
            r"(\d+(?:\.\d+)?)\s*[-–to]+\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
            search_area,
        )
        if jd_ranges:
            mins = [float(a) for a, _ in jd_ranges if float(a) <= 25]
            if mins:
                val = min(mins)
                return val, True, f"JD requires {jd_ranges[0][0]}-{jd_ranges[0][1]} years"

        jd_singles = re.findall(
            r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
            search_area,
        )
        valid_singles = [float(x) for x in jd_singles if float(x) <= 25]
        if valid_singles:
            val = max(valid_singles)
            return val, True, f"JD requires {val:g}+ years"

        if any(kw in lowered for kw in ("fresher", "entry-level", "entry level", "new grad", "intern")):
            return 0.0, True, "JD specifies entry-level / fresher"
        if "senior" in lowered or "lead" in lowered or "principal" in lowered:
            return 5.0, True, "JD specifies senior/lead role (inferred ~5 yrs)"
        return None, False, "Minimum years of experience not specified in JD"

    # Resume parsing
    # 1. Explicit summary claims ("5+ years of experience")
    explicit_claims = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:[a-z]+\s+){0,3}(?:experience|exp)\b",
        lowered,
    )
    if explicit_claims:
        vals = [float(v) for v in explicit_claims if float(v) <= 40]
        if vals:
            best = max(vals)
            return best, True, f"Resume explicitly states {best:g} years of experience"

    # 2. Employment date ranges (e.g., 2020 - 2024 or 2021 - Present)
    date_ranges = re.findall(
        r"\b(19\d{2}|20\d{2})\s*[-–to]+\s*(present|current|now|19\d{2}|20\d{2})\b",
        lowered,
    )
    intervals: list[tuple[int, int]] = []
    for start_s, end_s in date_ranges:
        start_y = int(start_s)
        end_y = CURRENT_YEAR if end_s in {"present", "current", "now"} else int(end_s)
        if 1980 <= start_y <= CURRENT_YEAR and start_y <= end_y <= CURRENT_YEAR + 1:
            # Skip obvious degree graduation ranges like 2016 - 2020 if line says B.Tech / Bachelor / University
            intervals.append((start_y, end_y))

    # Filter out education-only date lines when possible
    work_intervals: list[tuple[int, int]] = []
    for line in lowered.split("\n"):
        if any(
            edu_kw in line
            for edu_kw in ("b.tech", "b.e", "b.sc", "m.tech", "m.sc", "bachelor", "master", "university", "college", "phd", "high school")
        ):
            continue
        for start_s, end_s in re.findall(
            r"\b(19\d{2}|20\d{2})\s*[-–to]+\s*(present|current|now|19\d{2}|20\d{2})\b",
            line,
        ):
            start_y = int(start_s)
            end_y = CURRENT_YEAR if end_s in {"present", "current", "now"} else int(end_s)
            if 1980 <= start_y <= CURRENT_YEAR and start_y <= end_y <= CURRENT_YEAR + 1:
                work_intervals.append((start_y, end_y))

    chosen_intervals = work_intervals if work_intervals else intervals
    if chosen_intervals:
        # Merge overlapping intervals so concurrent jobs don't double count
        sorted_iv = sorted(chosen_intervals)
        merged: list[list[int]] = [[sorted_iv[0][0], sorted_iv[0][1]]]
        for s, e in sorted_iv[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        total_years = float(sum(max(1, e - s) for s, e in merged))
        total_years = min(total_years, 35.0)
        return total_years, True, f"Derived {total_years:g} years from timeline intervals"

    # 3. Any generic "X years" mention on resume
    if range_matches:
        vals = [float(b) for _, b in range_matches if float(b) <= 40]
        if vals:
            return max(vals), True, f"Detected {max(vals):g} years reference in resume"
    if single_matches:
        vals = [float(v) for v in single_matches if float(v) <= 40]
        if vals:
            return max(vals), True, f"Detected {max(vals):g} years in resume"

    # 4. Entry-level / internship signals
    if any(kw in lowered for kw in ("fresher", "recent graduate", "entry-level", "entry level", "intern ")):
        return 0.5, True, "Resume indicates fresher / internship-level experience"

    return None, False, "Experience duration not stated in resume"


def extract_education(text: str) -> tuple[int, bool, str, str]:
    """Extract highest education level, whether mentioned, label, and academic field."""
    lowered = text.lower()
    level = 0
    if re.search(r"\b(?:ph\.?d|doctorate|doctoral)\b", lowered):
        level = 4
    elif re.search(
        r"\b(?:master'?s|m\.?\s?sc|m\.?\s?tech|m\.?\s?s\.?|mba|m\.?\s?eng|postgraduate)\b",
        lowered,
    ):
        level = 3
    elif re.search(
        r"\b(?:bachelor'?s|b\.?\s?sc|b\.?\s?tech|b\.?\s?e\.?|b\.?\s?s\.?|b\.?\s?a\.?|undergraduate|b\.?\s?com)\b",
        lowered,
    ):
        level = 2
    elif re.search(r"\b(?:diploma|associate degree|associate's|bootcamp|certification)\b", lowered):
        level = 1

    mentioned = level > 0
    label = EDUCATION_LEVELS[level]

    best_field = "general"
    best_hits = 0
    for field_name, keywords in _FIELD_KEYWORDS.items():
        hits = sum(1 for kw in keywords if re.search(r"\b" + re.escape(kw) + r"\b", lowered))
        if hits > best_hits:
            best_hits = hits
            best_field = field_name

    return level, mentioned, label, best_field


def infer_domain(text: str, extracted_skills: list[str]) -> str:
    """Infer the primary functional domain from skills and contextual keywords."""
    lowered = text.lower()
    skill_set = set(extracted_skills)
    best_domain = "General / Cross-Functional"
    best_score = 0

    for domain, kws in _DOMAIN_KEYWORDS.items():
        score = 0
        for kw in kws:
            if kw in skill_set:
                score += 2
            elif kw in lowered:
                score += 1
        if score > best_score:
            best_score = score
            best_domain = domain

    return best_domain


@functools.lru_cache(maxsize=4096)
def parse_resume(resume_text: str) -> dict[str, Any]:
    """Parse unstructured resume text into structured features and evidence."""
    cleaned = normalize_text(resume_text)
    known_skills = _extract_known_skills(cleaned)
    dynamic_skills = _extract_dynamic_skill_candidates(
        cleaned,
        section_headers=(
            "skills",
            "technical skills",
            "core skills",
            "technologies",
            "tools",
            "tech stack",
            "competencies",
        ),
    )

    all_skills: list[str] = []
    seen: set[str] = set()
    for sk in known_skills + dynamic_skills:
        if sk not in seen:
            seen.add(sk)
            all_skills.append(sk)

    years_exp, exp_mentioned, exp_evidence = extract_years_of_experience(cleaned, is_jd=False)
    edu_level, edu_mentioned, edu_label, edu_field = extract_education(cleaned)
    domain = infer_domain(cleaned, all_skills)

    # Extract skills section text separately for targeted semantic similarity
    skills_section_lines = [
        ln
        for ln in cleaned.split("\n")
        if any(k in ln.lower() for k in ("skill", "stack", "technolog", "tool", "proficien"))
    ]
    skills_text = " ".join(skills_section_lines) if skills_section_lines else " ".join(all_skills)

    # Estimate whether skills are backed by experience/project bullets (keyword-stuffing detector)
    non_skill_lines = [
        ln
        for ln in cleaned.split("\n")
        if not ln.lower().strip().startswith(("skills", "technical skills", "keywords", "tags"))
    ]
    body_text = "\n".join(non_skill_lines).lower()
    verified_skills = [
        sk for sk in all_skills if sk in body_text
    ]

    return {
        "clean_text": cleaned,
        "skills": all_skills,
        "known_skills": known_skills,
        "dynamic_skills": [s for s in dynamic_skills if s not in set(known_skills)],
        "verified_skills": verified_skills,
        "skills_text": skills_text,
        "years_experience": years_exp,
        "experience_mentioned": exp_mentioned,
        "experience_evidence": exp_evidence,
        "education_level": edu_level,
        "education_mentioned": edu_mentioned,
        "education_label": edu_label,
        "education_field": edu_field,
        "domain": domain,
        "word_count": len(cleaned.split()),
        "skills_mentioned": len(all_skills) > 0,
    }


def _split_jd_requirements(text: str) -> tuple[str, str]:
    """Split a job description into mandatory requirement text and preferred/nice-to-have text."""
    lines = text.split("\n")
    mandatory_lines: list[str] = []
    preferred_lines: list[str] = []
    mode = "mandatory"

    for line in lines:
        low = line.lower().strip()
        if any(
            marker in low
            for marker in ("preferred", "nice to have", "nice-to-have", "bonus", "good to have", "desirable")
        ):
            mode = "preferred"
        elif any(
            marker in low
            for marker in ("required", "mandatory", "must have", "must-have", "minimum qualifications", "requirements")
        ):
            mode = "mandatory"

        if mode == "preferred":
            preferred_lines.append(line)
        else:
            mandatory_lines.append(line)

    return "\n".join(mandatory_lines), "\n".join(preferred_lines)


@functools.lru_cache(maxsize=4096)
def parse_job_description(jd_text: str) -> dict[str, Any]:
    """Parse unstructured job description text into mandatory/preferred requirements."""
    cleaned = normalize_text(jd_text)
    mandatory_text, preferred_text = _split_jd_requirements(cleaned)

    mandatory_known = _extract_known_skills(mandatory_text)
    mandatory_dynamic = _extract_dynamic_skill_candidates(
        mandatory_text,
        section_headers=(
            "required skills",
            "mandatory skills",
            "must have",
            "requirements",
            "technical requirements",
            "qualifications",
            "skills required",
        ),
    )
    preferred_known = _extract_known_skills(preferred_text)
    preferred_dynamic = _extract_dynamic_skill_candidates(
        preferred_text,
        section_headers=("preferred skills", "preferred", "nice to have", "bonus"),
    )

    mandatory_skills: list[str] = []
    seen_m: set[str] = set()
    for sk in mandatory_known + mandatory_dynamic:
        if sk not in seen_m:
            seen_m.add(sk)
            mandatory_skills.append(sk)

    preferred_skills: list[str] = []
    seen_p: set[str] = set()
    for sk in preferred_known + preferred_dynamic:
        if sk not in seen_p and sk not in seen_m:
            seen_p.add(sk)
            preferred_skills.append(sk)

    # Filter out generic soft-only tokens if domain skills exist
    core_mandatory = [s for s in mandatory_skills if s not in GENERIC_SUPPORT_SKILLS]
    if core_mandatory:
        mandatory_skills_effective = mandatory_skills
    else:
        mandatory_skills_effective = mandatory_skills

    req_years, req_exp_mentioned, req_exp_evidence = extract_years_of_experience(cleaned, is_jd=True)
    req_edu_level, req_edu_mentioned, req_edu_label, req_edu_field = extract_education(cleaned)
    all_jd_skills = mandatory_skills_effective + preferred_skills
    domain = infer_domain(cleaned, all_jd_skills)

    return {
        "clean_text": cleaned,
        "mandatory_skills": mandatory_skills_effective,
        "preferred_skills": preferred_skills,
        "all_skills": all_jd_skills,
        "required_years": req_years,
        "required_experience_mentioned": req_exp_mentioned,
        "required_experience_evidence": req_exp_evidence,
        "required_education_level": req_edu_level,
        "required_education_mentioned": req_edu_mentioned,
        "required_education_label": req_edu_label,
        "required_education_field": req_edu_field,
        "domain": domain,
        "word_count": len(cleaned.split()),
    }


def match_skills_with_unseen_support(
    resume_parsed: dict[str, Any], jd_parsed: dict[str, Any]
) -> dict[str, Any]:
    """Compare resume skills against JD mandatory/preferred skills, including unseen skills.

    Handles both canonical skill overlap AND direct text / token-level fallback matching
    for novel/unseen skills that appear in the JD and anywhere in the resume text.
    """
    res_skill_set = set(resume_parsed["skills"])
    res_text_lower = resume_parsed["clean_text"].lower()

    def _is_present_in_resume(jd_skill: str) -> bool:
        if jd_skill in res_skill_set:
            return True
        # Direct substring / boundary fallback in resume text (handles unseen skills!)
        pattern = re.compile(
            r"(?<![a-z0-9_+#.])" + re.escape(jd_skill) + r"(?![a-z0-9_+#.])",
            flags=re.IGNORECASE,
        )
        if pattern.search(res_text_lower):
            return True
        # Token-level fuzzy match for multi-word unseen phrases (e.g. "hl7 fhir" vs "fhir")
        jd_tokens = {t for t in jd_skill.split() if len(t) >= 3}
        if len(jd_tokens) >= 2:
            res_tokens = set(re.findall(r"[a-z0-9_+#.-]+", res_text_lower))
            overlap = len(jd_tokens & res_tokens) / len(jd_tokens)
            if overlap >= 0.75:
                return True
        return False

    matched_mandatory = [sk for sk in jd_parsed["mandatory_skills"] if _is_present_in_resume(sk)]
    missing_mandatory = [sk for sk in jd_parsed["mandatory_skills"] if sk not in set(matched_mandatory)]
    matched_preferred = [sk for sk in jd_parsed["preferred_skills"] if _is_present_in_resume(sk)]
    missing_preferred = [sk for sk in jd_parsed["preferred_skills"] if sk not in set(matched_preferred)]

    matched_all = matched_mandatory + matched_preferred
    return {
        "matched_mandatory": matched_mandatory,
        "missing_mandatory": missing_mandatory,
        "matched_preferred": matched_preferred,
        "missing_preferred": missing_preferred,
        "matched_all": matched_all,
    }
