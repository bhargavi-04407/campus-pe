"""Central configuration, taxonomy, constants, and paths for the CampusPe ML project."""

import os
from pathlib import Path

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MPL_CACHE_DIR = PROJECT_ROOT / ".cache" / "matplotlib"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DOCS_DIR = PROJECT_ROOT / "docs"

for _dir in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    EXPERIMENTS_DIR,
    DOCS_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)

SUITABILITY_LABELS = ["Unsuitable", "Partially Suitable", "Suitable"]
LABEL_TO_INT = {label: idx for idx, label in enumerate(SUITABILITY_LABELS)}
INT_TO_LABEL = {idx: label for idx, label in enumerate(SUITABILITY_LABELS)}

SCORE_BANDS = {
    "Unsuitable": {
        "range": (0, 44),
        "meaning": (
            "Significant confirmed gaps in mandatory technical skills, required experience, "
            "qualifications, or core role alignment."
        ),
    },
    "Partially Suitable": {
        "range": (45, 74),
        "meaning": (
            "Meaningful partial alignment or transferable foundation, but with moderate "
            "gaps or unverified/missing resume details requiring screening."
        ),
    },
    "Suitable": {
        "range": (75, 100),
        "meaning": (
            "Strong alignment across mandatory requirements, experience level, "
            "qualifications, and contextual role relevance."
        ),
    },
}

EDUCATION_LEVELS = {
    0: "Not Specified",
    1: "Diploma / Associate",
    2: "Bachelor's",
    3: "Master's",
    4: "PhD / Doctorate",
}

EDUCATION_FIELDS = [
    "cs_ai",
    "data_stats",
    "engineering",
    "business_finance",
    "healthcare_bio",
    "general",
]

# Canonical skill alias normalization map (lowercase keys -> canonical lowercase name)
SKILL_ALIASES = {
    "py": "python",
    "python3": "python",
    "python 3": "python",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "tf": "tensorflow",
    "tensor flow": "tensorflow",
    "torch": "pytorch",
    "py-torch": "pytorch",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mysql": "mysql",
    "ms sql": "sql server",
    "mssql": "sql server",
    "k8s": "kubernetes",
    "kube": "kubernetes",
    "js": "javascript",
    "es6": "javascript",
    "ts": "typescript",
    "reactjs": "react",
    "react.js": "react",
    "nextjs": "next.js",
    "vuejs": "vue.js",
    "nodejs": "node.js",
    "node": "node.js",
    "expressjs": "express",
    "powerbi": "power bi",
    "ms excel": "excel",
    "amazon web services": "aws",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "microsoft azure": "azure",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "ml": "machine learning",
    "dl": "deep learning",
    "genai": "generative ai",
    "llms": "large language models",
    "llm": "large language models",
    "rag": "retrieval augmented generation",
    "cicd": "ci/cd",
    "ci-cd": "ci/cd",
    "github actions": "ci/cd",
    "restful api": "rest apis",
    "rest api": "rest apis",
    "restful apis": "rest apis",
    "fastapi": "fastapi",
    "django rest framework": "django",
    "drf": "django",
    "apache spark": "spark",
    "pyspark": "spark",
    "data viz": "data visualization",
    "ab testing": "a/b testing",
    "a b testing": "a/b testing",
    "oop": "object-oriented programming",
    "dsa": "data structures and algorithms",
    "cpp": "c++",
    "c plus plus": "c++",
    "csharp": "c#",
    "golang": "go",
    "tf-idf": "nlp",
    "xgb": "xgboost",
    "lgbm": "lightgbm",
    "hugging face": "huggingface",
    "transformers": "huggingface",
    "docker compose": "docker",
    "terraform iac": "terraform",
    "k8": "kubernetes",
    "sql queries": "sql",
    "t-sql": "sql",
    "pl/sql": "sql",
}

# Known core canonical skills across in-distribution domains (used for normalization & taxonomy analysis;
# unseen skills outside this dictionary are still extracted dynamically by parser.py)
KNOWN_CANONICAL_SKILLS = sorted(
    {
        "python",
        "sql",
        "pandas",
        "numpy",
        "scikit-learn",
        "machine learning",
        "deep learning",
        "tensorflow",
        "pytorch",
        "xgboost",
        "lightgbm",
        "natural language processing",
        "computer vision",
        "feature engineering",
        "statistics",
        "a/b testing",
        "mlflow",
        "huggingface",
        "large language models",
        "retrieval augmented generation",
        "spark",
        "airflow",
        "dbt",
        "java",
        "go",
        "c++",
        "c#",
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
        "mysql",
        "mongodb",
        "redis",
        "kafka",
        "system design",
        "unit testing",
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
        "accessibility",
        "responsive design",
        "aws",
        "gcp",
        "azure",
        "docker",
        "kubernetes",
        "terraform",
        "linux",
        "ci/cd",
        "prometheus",
        "grafana",
        "ansible",
        "networking",
        "iam security",
        "helm",
        "tableau",
        "power bi",
        "excel",
        "looker",
        "data visualization",
        "data modeling",
        "etl",
        "bigquery",
        "snowflake",
        "r",
        "product strategy",
        "roadmapping",
        "stakeholder management",
        "requirements gathering",
        "jira",
        "user research",
        "agile",
        "scrum",
        "kpi analysis",
        "market research",
        "sql analytics",
        "git",
        "object-oriented programming",
        "data structures and algorithms",
    }
)

# Skills that are broadly generic / soft; useful as supporting signals but should not override missing core skills
GENERIC_SUPPORT_SKILLS = {
    "git",
    "agile",
    "scrum",
    "jira",
    "excel",
    "linux",
    "communication",
    "teamwork",
    "leadership",
    "problem solving",
    "time management",
    "microsoft office",
}

IN_DISTRIBUTION_DOMAINS = [
    "Data Science & ML",
    "Backend Engineering",
    "Frontend & Fullstack",
    "Cloud & DevOps",
    "Data Analytics & BI",
    "Product & Business Analysis",
]

# Reserved strictly for Out-of-Distribution (OOD) generalization testing
OUT_OF_DISTRIBUTION_DOMAINS = [
    "Robotics & Embedded Systems",
    "Bioinformatics & Clinical AI",
    "Quantitative FinTech & Risk",
]
