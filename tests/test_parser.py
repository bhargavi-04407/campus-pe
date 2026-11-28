"""Unit tests for resume, job description, and PDF parsing."""

import io

from src.parser import (
    extract_text_from_pdf,
    match_skills_with_unseen_support,
    parse_job_description,
    parse_resume,
)


def _build_minimal_pdf(text: str) -> bytes:
    """Create a valid minimal single-page PDF containing plain ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_data)} >> stream\n".encode("latin-1")
        + stream_data
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray(header)
    for obj in objs:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    xref = [f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1")]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("latin-1"))
    trailer = (
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode("latin-1")
    body.extend(b"".join(xref))
    body.extend(trailer)
    return bytes(body)


def test_alias_normalization_and_experience_parsing():
    resume = (
        "Summary: Data Scientist with 4+ years of experience.\n"
        "Technical Skills: py, sklearn, tf, k8s, Postgres\n"
        "Education: M.Tech in Computer Science"
    )
    parsed = parse_resume(resume)
    assert "python" in parsed["skills"]
    assert "scikit-learn" in parsed["skills"]
    assert "tensorflow" in parsed["skills"]
    assert "kubernetes" in parsed["skills"]
    assert "postgresql" in parsed["skills"]
    assert parsed["experience_mentioned"] is True
    assert parsed["years_experience"] == 4.0
    assert parsed["education_mentioned"] is True
    assert parsed["education_level"] == 3


def test_missing_information_is_not_zero_years():
    resume = "Skills: Python, SQL, Pandas\nBuilt data pipelines and ML classifiers."
    parsed = parse_resume(resume)
    assert parsed["experience_mentioned"] is False
    assert parsed["years_experience"] is None
    assert parsed["education_mentioned"] is False
    assert parsed["education_level"] == 0


def test_unseen_skill_extraction_and_matching():
    resume = "Skills: ROS2, Gazebo, LiDAR, Kalman Filter, STM32\n4 years experience in robotics."
    jd = "Required Skills: ROS2, Gazebo, Kalman Filter\nPreferred: STM32\nExperience: 3+ years"
    res_p = parse_resume(resume)
    jd_p = parse_job_description(jd)
    matches = match_skills_with_unseen_support(res_p, jd_p)
    assert "ros2" in matches["matched_mandatory"]
    assert "gazebo" in matches["matched_mandatory"]
    assert "kalman filter" in matches["matched_mandatory"]
    assert matches["missing_mandatory"] == []


def test_trailing_period_skill_boundary():
    jd = parse_job_description("Required Skills: Python, SQL, PyTorch, Docker. 3+ years.")
    assert "docker" in jd["mandatory_skills"]
    assert "pytorch" in jd["mandatory_skills"]


def test_pdf_text_extraction():
    pdf_bytes = _build_minimal_pdf("Python Machine Learning Engineer 3 years experience")
    extracted = extract_text_from_pdf(io.BytesIO(pdf_bytes))
    assert "Python" in extracted
    assert "Machine Learning" in extracted
