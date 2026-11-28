"""Streamlit UI for CampusPe Candidate-Job Suitability Evaluation."""

from __future__ import annotations

import json
import streamlit as st

from src.config import SCORE_BANDS
from src.parser import extract_text_from_pdf
from src.predict import predict

st.set_page_config(
    page_title="CampusPe | Candidate-Job Suitability Evaluator",
    page_icon="🎯",
    layout="wide",
)

SAMPLE_CASES = {
    "Custom Input": ("", ""),
    "Strong ML Engineer Match (Suitable)": (
        """Candidate Profile | Machine Learning Engineer
Summary: Machine Learning Engineer with 4+ years of experience building NLP and tabular ML pipelines.
Technical Skills: Python, SQL, PyTorch, scikit-learn, HuggingFace, Docker, AWS, Feature Engineering, MLflow
Experience:
- ML Engineer (2022 - Present):
  * Designed and deployed production NLP & RAG pipelines using PyTorch, HuggingFace, and Docker on AWS.
  * Engineered tabular features in Python and SQL, improving scikit-learn and XGBoost F1 by 9%.
Education: M.Tech in Computer Science""",
        """Job Title: Machine Learning Engineer
Requirements:
- Experience: 3+ years of hands-on experience in ML systems.
- Education: Bachelor's degree in Computer Science or related field.
- Required Skills: Python, SQL, scikit-learn, PyTorch, Docker, Feature Engineering
Preferred / Nice to Have:
- AWS, MLflow, HuggingFace""",
    ),
    "Missing Resume Info vs. Confirmed Mismatch (Partially Suitable)": (
        """Candidate Profile | Software & Data Technologist
Technical Skills: Python, SQL, Pandas, Scikit-Learn, Git
Projects:
- Built customer churn classifier using Python, Pandas, and Scikit-Learn.
- Automated ETL SQL queries for weekly reporting.""",
        """Job Title: Data Scientist
Requirements:
- Experience: 3+ years of industry experience.
- Education: Master's degree in Data Science or Computer Science.
- Required Skills: Python, SQL, Scikit-Learn, Deep Learning, PyTorch, Statistics
Preferred / Nice to Have:
- Docker, AWS""",
    ),
    "Unseen OOD Domain: Robotics SLAM Engineer (Suitable)": (
        """Candidate Profile | Robotics & Embedded Systems Engineer
Summary: Robotics Engineer with 5 years of experience in autonomous navigation.
Technical Skills: ROS2, C++, SLAM, LiDAR, Kalman Filter, Gazebo, RTOS, Embedded Linux, Git
Experience:
- Robotics Software Engineer (2021 - Present):
  * Developed real-time LiDAR SLAM and Kalman Filter sensor fusion nodes in ROS2 and C++.
  * Validated autonomous navigation stacks in Gazebo simulations and deployed on RTOS targets.
Education: Master's in Robotics Engineering""",
        """Job Title: Senior Robotics SLAM Engineer
Requirements:
- Experience: 4+ years of hands-on experience in robotics navigation.
- Education: Master's degree in Robotics or Engineering.
- Required Skills: ROS2, C++, SLAM, LiDAR, Kalman Filter, Gazebo
Preferred / Nice to Have:
- RTOS, Git""",
    ),
}

st.title("🎯 CampusPe AI/ML Candidate–Job Suitability Evaluator")
st.caption(
    "Evaluates candidate-job suitability using calibrated ML models, structured requirement parsing, "
    "missing-information vs. confirmed-mismatch separation, and unseen-skill support."
)

with st.sidebar:
    st.header("Score Interpretation Guide")
    for label, info in SCORE_BANDS.items():
        st.markdown(f"**{label}** (`{info['range'][0]}–{info['range'][1]}`): {info['meaning']}")
    st.divider()
    selected_sample = st.selectbox("Load Sample Test Case", list(SAMPLE_CASES.keys()))

sample_res, sample_jd = SAMPLE_CASES[selected_sample]

col_in1, col_in2 = st.columns(2)
with col_in1:
    st.subheader("1. Candidate Resume")
    uploaded_pdf = st.file_uploader("Upload Resume PDF (optional)", type=["pdf"])
    extracted_pdf_text = ""
    if uploaded_pdf is not None:
        try:
            extracted_pdf_text = extract_text_from_pdf(uploaded_pdf.read())
            if not extracted_pdf_text:
                st.warning("PDF parsed but contained no extractable text (might be a scanned image).")
            else:
                st.success(f"Extracted {len(extracted_pdf_text.split())} words from PDF.")
        except Exception as exc:
            st.error(f"Failed to read PDF: {exc}")

    resume_text = st.text_area(
        "Or Paste Resume Plain Text",
        value=extracted_pdf_text if extracted_pdf_text else sample_res,
        height=260,
        placeholder="Paste candidate resume text here...",
        key=f"resume_area_{selected_sample}_{len(extracted_pdf_text)}",
    )

with col_in2:
    st.subheader("2. Job Description")
    jd_text = st.text_area(
        "Paste Job Description Plain Text",
        value=sample_jd,
        height=330,
        placeholder="Paste target job description here...",
        key=f"jd_area_{selected_sample}",
    )

if st.button("Evaluate Suitability", type="primary", width="stretch"):
    result = predict(resume_text, jd_text)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Matching Score", f"{result['matching_score']} / 100")
    m2.metric("Suitability", result["suitability"])
    m3.metric("Model Used", result.get("model_used", "N/A"))

    st.info(f"**Prediction Explanation:** {result['prediction_explanation']}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Matched Skills")
        if result["matched_skills"]:
            st.write(", ".join(f"`{s}`" for s in result["matched_skills"]))
        else:
            st.write("No matching skills detected.")

        st.subheader("Confirmed Mismatches")
        if result["confirmed_mismatches"]:
            for item in result["confirmed_mismatches"]:
                st.error(item)
        else:
            st.success("No confirmed mismatches detected.")

    with c2:
        st.subheader("Missing Mandatory Requirements")
        if result["missing_mandatory_requirements"]:
            for item in result["missing_mandatory_requirements"]:
                st.warning(item)
        else:
            st.success("All detected mandatory requirements are satisfied.")

        st.subheader("Missing Information (Unverified)")
        if result["missing_information"]:
            for item in result["missing_information"]:
                st.info(item)
        else:
            st.write("No critical resume fields appear omitted.")

    st.subheader("Experience & Qualification Assessment")
    exp_q = result["experience_and_qualification_assessment"]
    st.write(exp_q["summary"])
    st.json(exp_q)

    with st.expander("Raw JSON Output (`predict(resume, job_description)`)"):
        st.code(json.dumps(result, indent=2), language="json")
