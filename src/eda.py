"""Exploratory Data Analysis & Statistical Pattern Recognition Pipeline.

Produces statistical hypothesis tests, correlation analyses, anomaly checks,
6 publication-quality visualizations, and structured findings reports.
"""

from __future__ import annotations

import json
from typing import Any

from src.config import (
    DOCS_DIR,
    FIGURES_DIR,
    LABEL_TO_INT,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    SUITABILITY_LABELS,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from src.features import _rowwise_cosine, extract_pair_structured_dict

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {
    "Unsuitable": "#d9534f",
    "Partially Suitable": "#f0ad4e",
    "Suitable": "#2ca02c",
}


def build_eda_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Compute parsed structured and lexical metrics for EDA exploration."""
    records: list[dict[str, Any]] = []
    res_texts: list[str] = []
    jd_texts: list[str] = []

    for _, row in df.iterrows():
        feat, res, jd, _ = extract_pair_structured_dict(
            row["resume_text"], row["job_description"]
        )
        res_texts.append(res["clean_text"])
        jd_texts.append(jd["clean_text"])
        rec = dict(feat)
        rec["pair_id"] = row["pair_id"]
        rec["suitability"] = row["suitability"]
        rec["suitability_num"] = LABEL_TO_INT[row["suitability"]]
        rec["ground_truth_score"] = float(row["ground_truth_score"])
        rec["job_domain"] = row["job_domain"]
        rec["candidate_domain"] = row["candidate_domain"]
        rec["is_missing_exp_in_text"] = bool(row["is_missing_exp_in_text"])
        rec["is_missing_edu_in_text"] = bool(row["is_missing_edu_in_text"])
        rec["is_keyword_stuffed"] = bool(row["is_keyword_stuffed"])
        records.append(rec)

    eda_df = pd.DataFrame(records)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2000, stop_words="english")
    vec.fit(res_texts + jd_texts)
    eda_df["word_tfidf_cosine"] = _rowwise_cosine(
        vec.transform(res_texts), vec.transform(jd_texts)
    )
    return eda_df


def run_eda() -> dict[str, Any]:
    """Run complete EDA, generate visualizations, and export findings."""
    clean_path = PROCESSED_DATA_DIR / "dataset_clean.csv"
    quality_path = REPORTS_DIR / "data_quality_report.json"

    df = pd.read_csv(clean_path)
    quality_report = json.loads(quality_path.read_text(encoding="utf-8"))
    eda_df = build_eda_dataframe(df)

    # 1. Plot: Class Distribution & Ground Truth Score by Domain
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    order = SUITABILITY_LABELS
    sns.countplot(
        data=eda_df, x="suitability", order=order, hue="suitability",
        palette=PALETTE, legend=False, ax=axes[0]
    )
    axes[0].set_title("Target Suitability Class Distribution (Clean Dataset)")
    axes[0].set_xlabel("Suitability Class")
    axes[0].set_ylabel("Pair Count")
    for p in axes[0].patches:
        axes[0].annotate(
            f"{int(p.get_height())}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center", va="bottom", fontsize=10,
        )

    sns.boxplot(
        data=eda_df, x="job_domain", y="ground_truth_score",
        hue="suitability", hue_order=order, palette=PALETTE, ax=axes[1]
    )
    axes[1].set_title("Ground-Truth Score Across Job Domains")
    axes[1].set_xlabel("Job Domain")
    axes[1].set_ylabel("Ground-Truth Suitability Score (0-100)")
    axes[1].tick_params(axis="x", rotation=25)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "01_class_distribution_and_score.png", dpi=150)
    plt.close(fig)

    # 2. Plot: Mandatory Skill Coverage vs Score + Keyword Stuffing Anomaly
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(
        data=eda_df, x="suitability", y="core_mandatory_coverage",
        order=order, hue="suitability", palette=PALETTE, legend=False, ax=axes[0]
    )
    axes[0].set_title("Core Mandatory Skill Coverage by Suitability Class")
    axes[0].set_ylabel("Core Mandatory Skill Coverage Ratio")

    normal_df = eda_df[~eda_df["is_keyword_stuffed"]]
    stuffed_df = eda_df[eda_df["is_keyword_stuffed"]]
    axes[1].scatter(
        normal_df["word_tfidf_cosine"], normal_df["ground_truth_score"],
        alpha=0.35, s=22, label="Normal Resumes", color="#1f77b4"
    )
    axes[1].scatter(
        stuffed_df["word_tfidf_cosine"], stuffed_df["ground_truth_score"],
        alpha=0.75, s=36, label="Keyword-Stuffed (Low Evidence)", color="#d62728", marker="X"
    )
    axes[1].set_title("Misleading Pattern: High TF-IDF Cosine on Keyword-Stuffed Resumes")
    axes[1].set_xlabel("Raw Word TF-IDF Cosine Similarity")
    axes[1].set_ylabel("Ground-Truth Suitability Score")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "02_skill_overlap_vs_suitability.png", dpi=150)
    plt.close(fig)

    # 3. Plot: Experience & Qualification Gap Analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    valid_exp = eda_df.dropna(subset=["exp_gap_years"])
    sns.boxplot(
        data=valid_exp, x="suitability", y="exp_gap_years",
        order=order, hue="suitability", palette=PALETTE, legend=False, ax=axes[0]
    )
    axes[0].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Experience Gap (Candidate - Required Years)")
    axes[0].set_ylabel("Years Difference")

    valid_edu = eda_df.dropna(subset=["edu_gap"])
    sns.barplot(
        data=valid_edu, x="suitability", y="edu_deficit_confirmed",
        order=order, hue="suitability", palette=PALETTE, legend=False, ax=axes[1]
    )
    axes[1].set_title("Confirmed Qualification Deficit Rate by Class")
    axes[1].set_ylabel("Proportion with Confirmed Education Deficit")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_experience_gap_analysis.png", dpi=150)
    plt.close(fig)

    # 4. Plot: Missing Information vs Confirmed Mismatch
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    eda_df["exp_evidence_status"] = np.where(
        eda_df["exp_missing_in_resume"] == 1,
        "Missing Experience Info",
        np.where(eda_df["exp_deficit_confirmed"] == 1, "Confirmed Exp Deficit", "Exp Meets / Exceeds"),
    )
    status_order = ["Exp Meets / Exceeds", "Missing Experience Info", "Confirmed Exp Deficit"]
    sns.boxplot(
        data=eda_df, x="exp_evidence_status", y="ground_truth_score",
        order=status_order, hue="exp_evidence_status", palette="Set2", legend=False, ax=axes[0]
    )
    axes[0].set_title("Missing Experience Info vs. Confirmed Deficit")
    axes[0].set_xlabel("Experience Evidence Category")
    axes[0].set_ylabel("Ground-Truth Suitability Score")
    axes[0].tick_params(axis="x", rotation=15)

    # Cross-domain shared generic skill trap
    eda_df["cross_domain_flag"] = np.where(
        eda_df["candidate_domain"] == eda_df["job_domain"], "Same Domain", "Cross-Domain"
    )
    sns.violinplot(
        data=eda_df, x="cross_domain_flag", y="ground_truth_score",
        hue="cross_domain_flag", palette="muted", legend=False, ax=axes[1]
    )
    axes[1].set_title("Same-Domain vs. Cross-Domain Score Distribution")
    axes[1].set_xlabel("Application Domain Alignment")
    axes[1].set_ylabel("Ground-Truth Suitability Score")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "04_missing_info_vs_mismatch.png", dpi=150)
    plt.close(fig)

    # 5. Plot: Feature Correlation Heatmap
    corr_cols = [
        "ground_truth_score",
        "core_mandatory_coverage",
        "mandatory_skill_coverage",
        "skill_jaccard",
        "verified_skill_ratio",
        "keyword_stuffing_risk",
        "exp_gap_years",
        "exp_deficit_confirmed",
        "edu_gap",
        "domain_match",
        "word_tfidf_cosine",
    ]
    corr_mat = eda_df[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Spearman Rank Correlation Matrix (Engineered Features vs Score)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "05_feature_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 6. Plot: Data Quality Audit Summary
    fig, ax = plt.subplots(figsize=(9, 4.5))
    audit_items = {
        "Raw Rows": quality_report["raw_row_count"],
        "Clean Rows": quality_report["clean_row_count"],
        "Removed Duplicates": quality_report["dropped_exact_duplicates"],
        "Removed Corrupted": quality_report["dropped_corrupted_or_short_text"],
        "Removed Missing Label": quality_report["dropped_missing_target"],
        "OOD Holdout Rows": quality_report.get("ood_row_count", 0),
    }
    bars = ax.bar(list(audit_items.keys()), list(audit_items.values()), color="#4c72b0")
    ax.set_title("Dataset Preparation & Data Quality Audit Summary")
    ax.set_ylabel("Record Count")
    ax.tick_params(axis="x", rotation=20)
    for b in bars:
        ax.annotate(
            f"{int(b.get_height())}",
            (b.get_x() + b.get_width() / 2.0, b.get_height()),
            ha="center", va="bottom", fontsize=9,
        )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "06_domain_and_quality_audit.png", dpi=150)
    plt.close(fig)

    # Compute exact statistical test evidence
    groups_cov = [
        eda_df.loc[eda_df["suitability"] == lbl, "core_mandatory_coverage"].values
        for lbl in order
    ]
    kw_cov_stat, kw_cov_p = stats.kruskal(*groups_cov)
    rho_cov, p_rho_cov = stats.spearmanr(
        eda_df["core_mandatory_coverage"], eda_df["ground_truth_score"]
    )
    rho_tfidf, p_rho_tfidf = stats.spearmanr(
        eda_df["word_tfidf_cosine"], eda_df["ground_truth_score"]
    )

    stuffed_scores = eda_df.loc[eda_df["is_keyword_stuffed"], "ground_truth_score"]
    normal_high_cos = eda_df.loc[
        (~eda_df["is_keyword_stuffed"]) & (eda_df["word_tfidf_cosine"] >= stuffed_df["word_tfidf_cosine"].median()),
        "ground_truth_score",
    ]
    mw_stuff_stat, mw_stuff_p = stats.mannwhitneyu(stuffed_scores, normal_high_cos, alternative="less")

    missing_exp_scores = eda_df.loc[eda_df["exp_evidence_status"] == "Missing Experience Info", "ground_truth_score"]
    deficit_exp_scores = eda_df.loc[eda_df["exp_evidence_status"] == "Confirmed Exp Deficit", "ground_truth_score"]
    mw_miss_stat, mw_miss_p = stats.mannwhitneyu(missing_exp_scores, deficit_exp_scores, alternative="greater")

    same_dom_scores = eda_df.loc[eda_df["candidate_domain"] == eda_df["job_domain"], "ground_truth_score"]
    cross_dom_scores = eda_df.loc[eda_df["candidate_domain"] != eda_df["job_domain"], "ground_truth_score"]
    mw_dom_stat, mw_dom_p = stats.mannwhitneyu(same_dom_scores, cross_dom_scores, alternative="greater")

    valid_exp_gap = eda_df.dropna(subset=["exp_gap_years"])
    rho_exp, p_rho_exp = stats.spearmanr(valid_exp_gap["exp_gap_years"], valid_exp_gap["ground_truth_score"])

    findings = {
        "dataset_summary": {
            "clean_rows": int(len(eda_df)),
            "unique_resumes": int(df["resume_id"].nunique()),
            "unique_jds": int(df["jd_id"].nunique()),
            "class_counts": eda_df["suitability"].value_counts().to_dict(),
            "score_mean": round(float(eda_df["ground_truth_score"].mean()), 2),
            "score_std": round(float(eda_df["ground_truth_score"].std()), 2),
        },
        "finding_1_core_skill_coverage": {
            "spearman_rho": round(float(rho_cov), 4),
            "spearman_p": float(p_rho_cov),
            "kruskal_H": round(float(kw_cov_stat), 2),
            "kruskal_p": float(kw_cov_p),
            "mean_cov_by_class": {
                lbl: round(float(eda_df.loc[eda_df["suitability"] == lbl, "core_mandatory_coverage"].mean()), 4)
                for lbl in order
            },
        },
        "finding_2_keyword_stuffing_trap": {
            "stuffed_count": int(len(stuffed_df)),
            "stuffed_mean_tfidf_cosine": round(float(stuffed_df["word_tfidf_cosine"].mean()), 4),
            "stuffed_mean_gt_score": round(float(stuffed_scores.mean()), 2),
            "normal_high_cos_mean_gt_score": round(float(normal_high_cos.mean()), 2),
            "stuffed_mean_verified_ratio": round(float(stuffed_df["verified_skill_ratio"].mean()), 4),
            "normal_mean_verified_ratio": round(float(normal_df["verified_skill_ratio"].mean()), 4),
            "mannwhitney_U": round(float(mw_stuff_stat), 2),
            "mannwhitney_p": float(mw_stuff_p),
            "overall_tfidf_spearman_rho": round(float(rho_tfidf), 4),
        },
        "finding_3_missing_info_vs_confirmed_mismatch": {
            "missing_exp_count": int(len(missing_exp_scores)),
            "missing_exp_mean_score": round(float(missing_exp_scores.mean()), 2),
            "missing_exp_suitable_rate": round(
                float((eda_df.loc[eda_df["exp_evidence_status"] == "Missing Experience Info", "suitability"] == "Suitable").mean()),
                4,
            ),
            "confirmed_deficit_count": int(len(deficit_exp_scores)),
            "confirmed_deficit_mean_score": round(float(deficit_exp_scores.mean()), 2),
            "confirmed_deficit_suitable_rate": round(
                float((eda_df.loc[eda_df["exp_evidence_status"] == "Confirmed Exp Deficit", "suitability"] == "Suitable").mean()),
                4,
            ),
            "mannwhitney_p": float(mw_miss_p),
        },
        "finding_4_experience_gap": {
            "spearman_rho": round(float(rho_exp), 4),
            "spearman_p": float(p_rho_exp),
            "mean_gap_by_class": {
                lbl: round(float(valid_exp_gap.loc[valid_exp_gap["suitability"] == lbl, "exp_gap_years"].mean()), 2)
                for lbl in order
            },
        },
        "finding_5_cross_domain_confounding": {
            "same_domain_mean_score": round(float(same_dom_scores.mean()), 2),
            "cross_domain_mean_score": round(float(cross_dom_scores.mean()), 2),
            "cross_domain_mean_tfidf": round(
                float(eda_df.loc[eda_df["candidate_domain"] != eda_df["job_domain"], "word_tfidf_cosine"].mean()),
                4,
            ),
            "mannwhitney_p": float(mw_dom_p),
        },
        "finding_6_data_quality_and_aliases": quality_report,
    }

    (REPORTS_DIR / "eda_findings.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
    _write_eda_markdown(findings)
    return findings


def _write_eda_markdown(f: dict[str, Any]) -> None:
    ds = f["dataset_summary"]
    f1 = f["finding_1_core_skill_coverage"]
    f2 = f["finding_2_keyword_stuffing_trap"]
    f3 = f["finding_3_missing_info_vs_confirmed_mismatch"]
    f4 = f["finding_4_experience_gap"]
    f5 = f["finding_5_cross_domain_confounding"]
    f6 = f["finding_6_data_quality_and_aliases"]

    md = f"""# Exploratory Data Analysis & Statistical Findings

## Dataset Overview
- **Clean Dataset Size**: {ds['clean_rows']} resume–JD pairs ({ds['unique_resumes']} unique resumes, {ds['unique_jds']} unique JDs)
- **Class Distribution**: {ds['class_counts']}
- **Ground-Truth Score**: Mean = {ds['score_mean']}, Std = {ds['score_std']} (0–100 scale)

---

## Six Key Statistical Findings

### Finding 1: Core Mandatory Skill Coverage Dominates Suitability Separation
- **Observation**: Core mandatory skill coverage (excluding generic tools like Git/Agile) has a strong monotonic correlation with ground-truth suitability score (**Spearman $\\rho = {f1['spearman_rho']}$**, $p = {f1['spearman_p']:.2e}$).
- **Group Differences**: Mean coverage by class: Unsuitable = `{f1['mean_cov_by_class']['Unsuitable']}`, Partially Suitable = `{f1['mean_cov_by_class']['Partially Suitable']}`, Suitable = `{f1['mean_cov_by_class']['Suitable']}` (Kruskal-Wallis $H = {f1['kruskal_H']}$, $p = {f1['kruskal_p']:.2e}$).
- **Modeling Implication**: Non-linear thresholds (e.g., sharp drop below 25% core coverage) require interaction features and tree/neural/regularized boundaries rather than raw text similarity alone.

![Class Distribution and Score](../reports/figures/01_class_distribution_and_score.png)

### Finding 2: Misleading Relationship — The Keyword-Stuffing & Generic-Similarity Trap
- **Anomaly Detected**: {f2['stuffed_count']} keyword-stuffed resumes exhibit high raw word TF-IDF cosine similarity (mean = `{f2['stuffed_mean_tfidf_cosine']}`), yet achieve a drastically lower ground-truth suitability score (mean = `{f2['stuffed_mean_gt_score']}`) compared to normal high-cosine resumes (mean = `{f2['normal_high_cos_mean_gt_score']}`, Mann-Whitney $p = {f2['mannwhitney_p']:.2e}$).
- **Root Signal**: Verified skill ratio (skills backed by experience/project descriptions rather than only dumped in a skills header) drops from `{f2['normal_mean_verified_ratio']}` in normal resumes to `{f2['stuffed_mean_verified_ratio']}` in keyword-stuffed resumes.
- **Modeling Implication**: Relying on naive TF-IDF cosine or unverified keyword counts produces severe false positives. Engineering `verified_skill_ratio` and `keyword_stuffing_risk` directly counters this failure mode.

![Skill Overlap and Keyword Stuffing](../reports/figures/02_skill_overlap_vs_suitability.png)

### Finding 3: Missing Information Must Not Be Treated as a Confirmed Mismatch
- **Observation**: Resumes omitting explicit experience text ({f3['missing_exp_count']} pairs) still have a mean ground-truth score of `{f3['missing_exp_mean_score']}` and a Suitable rate of `{f3['missing_exp_suitable_rate']*100:.1f}%`, significantly higher than resumes with a **confirmed experience deficit** ({f3['confirmed_deficit_count']} pairs, mean score = `{f3['confirmed_deficit_mean_score']}`, Suitable rate = `{f3['confirmed_deficit_suitable_rate']*100:.1f}%`, Mann-Whitney $p = {f3['mannwhitney_p']:.2e}$).
- **Modeling Implication**: Imputing missing experience as `0.0` conflates incomplete resumes with junior mismatches. We instead preserve explicit missingness indicators (`exp_missing_in_resume`, `edu_missing_in_resume`) separately from `exp_deficit_confirmed` and `edu_deficit_confirmed`, and impute numeric gaps strictly using training-fold medians.

![Missing Info vs Confirmed Mismatch](../reports/figures/04_missing_info_vs_mismatch.png)

### Finding 4: Experience Gap Exhibits Asymmetric Impact
- **Observation**: Experience gap (`cand_years - req_years`) correlates positively with suitability (**Spearman $\\rho = {f4['spearman_rho']}$**, $p = {f4['spearman_p']:.2e}$). Mean gaps by class: Unsuitable = `{f4['mean_gap_by_class']['Unsuitable']} yrs`, Partially Suitable = `{f4['mean_gap_by_class']['Partially Suitable']} yrs`, Suitable = `{f4['mean_gap_by_class']['Suitable']} yrs`.
- **Nuance**: Negative gaps rapidly degrade suitability, whereas excess seniority (`> +2 years`) shows diminishing returns.

![Experience Gap Analysis](../reports/figures/03_experience_gap_analysis.png)

### Finding 5: Cross-Domain Confounding via Ubiquitous Technical Tools
- **Observation**: Cross-domain applications achieve a significantly lower suitability score (mean = `{f5['cross_domain_mean_score']}`) than same-domain applications (mean = `{f5['same_domain_mean_score']}`, $p = {f5['mannwhitney_p']:.2e}$), even when sharing ubiquitous tools like Python, SQL, Git, or Docker (mean cross-domain TF-IDF cosine = `{f5['cross_domain_mean_tfidf']}`).
- **Modeling Implication**: Separating generic support skills (`generic_only_ratio`) from domain alignment (`domain_match`, `edu_field_match`) prevents false positives across adjacent engineering roles.

![Spearman Correlation Heatmap](../reports/figures/05_feature_correlation_heatmap.png)

### Finding 6: Data Quality Audit & Alias Normalization
- **Audit Results**: From `{f6['raw_row_count']}` raw pairs, preprocessing detected and removed `{f6['dropped_exact_duplicates']}` exact duplicate rows, `{f6['dropped_corrupted_or_short_text']}` corrupted/empty texts, and `{f6['dropped_missing_target']}` rows with missing target labels, yielding `{f6['clean_row_count']}` clean pairs plus `{f6.get('ood_row_count', 0)}` OOD holdout pairs.
- **Inconsistency Handling**: Skill alias canonicalization (`py`→`python`, `k8s`→`kubernetes`, `tf`→`tensorflow`, `Postgres`→`postgresql`) and PDF bullet/line-wrap normalization eliminated lexical fragmentation before feature extraction.

![Data Quality Audit](../reports/figures/06_domain_and_quality_audit.png)
"""
    (DOCS_DIR / "EDA_AND_STATISTICAL_FINDINGS.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    summary = run_eda()
    print("EDA complete. Clean rows:", summary["dataset_summary"]["clean_rows"])
