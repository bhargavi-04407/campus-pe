"""Contract and end-to-end tests for predict(resume, job_description)."""

import json

from predict import predict


def test_predict_json_serializable_and_schema_complete():
    resume = (
        "Summary: Machine Learning Engineer with 4+ years of experience.\n"
        "Technical Skills: Python, SQL, scikit-learn, PyTorch, Docker, AWS\n"
        "Experience:\n"
        "- ML Engineer (2022 - Present): Built Python, PyTorch, and scikit-learn pipelines in Docker on AWS.\n"
        "Education: M.Tech in Computer Science"
    )
    jd = (
        "Job Title: Machine Learning Engineer\n"
        "Requirements:\n"
        "- Experience: 3+ years of experience\n"
        "- Education: Bachelor's degree in Computer Science\n"
        "- Required Skills: Python, SQL, scikit-learn, PyTorch, Docker\n"
        "Preferred:\n- AWS"
    )
    out = predict(resume, jd)

    # Must be strictly JSON-serializable
    serialized = json.dumps(out)
    assert isinstance(serialized, str)

    required_keys = {
        "matching_score",
        "suitability",
        "score_interpretation",
        "class_probabilities",
        "matched_skills",
        "missing_mandatory_requirements",
        "missing_information",
        "confirmed_mismatches",
        "experience_and_qualification_assessment",
        "prediction_explanation",
    }
    assert required_keys.issubset(set(out.keys()))
    assert 0.0 <= out["matching_score"] <= 100.0
    assert out["suitability"] in {"Suitable", "Partially Suitable", "Unsuitable"}
    assert abs(sum(out["class_probabilities"].values()) - 1.0) < 1e-2
    assert "python" in out["matched_skills"]
    assert "pytorch" in out["matched_skills"]


def test_missing_information_vs_confirmed_mismatch_distinction():
    jd = (
        "Job Title: Senior Backend Engineer\n"
        "Requirements:\n"
        "- Experience: 5+ years of experience\n"
        "- Education: Master's degree in Computer Science\n"
        "- Required Skills: Go, Kubernetes, PostgreSQL"
    )
    # Case A: Resume omits years and degree -> Missing Information (not confirmed mismatch)
    resume_missing = "Technical Skills: Go, Kubernetes, PostgreSQL\nBuilt distributed microservices in Go and Kubernetes."
    out_missing = predict(resume_missing, jd)
    assert len(out_missing["missing_information"]) >= 2
    assert out_missing["experience_and_qualification_assessment"]["experience_status"] == "Missing Information"
    assert out_missing["experience_and_qualification_assessment"]["qualification_status"] == "Missing Information"

    # Case B: Resume explicitly states 1 year and Diploma -> Confirmed Mismatch
    resume_mismatch = (
        "Summary: Junior developer with 1 year of experience.\n"
        "Technical Skills: Go, Kubernetes, PostgreSQL\n"
        "Education: Diploma in Web Design"
    )
    out_mismatch = predict(resume_mismatch, jd)
    assert out_mismatch["experience_and_qualification_assessment"]["experience_status"] == "Confirmed Mismatch"
    assert out_mismatch["experience_and_qualification_assessment"]["qualification_status"] == "Confirmed Mismatch"
    assert any("Confirmed experience gap" in m for m in out_mismatch["confirmed_mismatches"])
    assert any("Confirmed qualification gap" in m for m in out_mismatch["confirmed_mismatches"])


def test_unseen_domain_and_empty_input_safety():
    empty_out = predict("", "Required Skills: Python")
    assert empty_out["suitability"] == "Unsuitable"
    assert empty_out["matching_score"] == 0.0

    ood_resume = (
        "Summary: Bioinformatics Scientist with 4 years of experience.\n"
        "Technical Skills: BioPython, Snakemake, Nextflow, RNA-Seq, GATK, Genomics, R\n"
        "Experience:\n- Bioinformatics Analyst (2022 - Present): Built Snakemake and Nextflow RNA-Seq pipelines.\n"
        "Education: PhD in Bioinformatics"
    )
    ood_jd = (
        "Job Title: Senior Bioinformatics Scientist\n"
        "Requirements:\n- Experience: 3+ years\n- Education: Master's degree in Bioinformatics\n"
        "- Required Skills: BioPython, Snakemake, RNA-Seq, GATK, Genomics"
    )
    ood_out = predict(ood_resume, ood_jd)
    assert json.dumps(ood_out)
    assert len(ood_out["matched_skills"]) >= 4
    assert ood_out["matching_score"] >= 50.0
