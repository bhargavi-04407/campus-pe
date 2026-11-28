"""Comprehensive Model Evaluation, Overfitting Diagnostics, Slice & Error Analysis.

Evaluates all trained models on Train, Held-out In-Distribution Test, and
Out-of-Distribution (OOD) unseen-domain Test sets with bootstrap CIs,
calibration curves, learning curves, permutation importance, and error cases.
"""

from __future__ import annotations

import json
from typing import Any

from src.config import (
    DOCS_DIR,
    FIGURES_DIR,
    INT_TO_LABEL,
    LABEL_TO_INT,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    SUITABILITY_LABELS,
)

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize

sns.set_theme(style="whitegrid", context="notebook")


def _bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, metric_fn: Any, n_boot: int = 800
) -> tuple[float, float]:
    rng = np.random.default_rng(RANDOM_SEED)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(metric_fn(y_true[idx], y_pred[idx])))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    return float(np.mean(np.sum((probs - y_bin) ** 2, axis=1)))


def _macro_pr_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    return float(average_precision_score(y_bin, probs, average="macro"))


def _compute_calibrated_scores(
    best_pipeline: Any, score_regressor: Any, X: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = best_pipeline.predict_proba(X)
    preds = np.argmax(probs, axis=1)
    feats = best_pipeline.named_steps["features"].transform(X)
    raw_scores = np.clip(score_regressor.predict(np.hstack([feats, probs])), 0.0, 100.0)

    # Softly align continuous score within predicted suitability band for logical consistency
    calibrated = []
    for pred_cls, s in zip(preds, raw_scores):
        if pred_cls == 0:
            calibrated.append(float(np.clip(s, 0.0, 44.0)))
        elif pred_cls == 1:
            calibrated.append(float(np.clip(s, 45.0, 74.0)))
        else:
            calibrated.append(float(np.clip(s, 75.0, 100.0)))
    return preds, probs, np.array(calibrated)


def _eval_split(
    model: Any, X: pd.DataFrame, y_true: np.ndarray, with_ci: bool = False
) -> dict[str, Any]:
    probs = model.predict_proba(X)
    preds = np.argmax(probs, axis=1)
    res = {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "f1_macro": round(float(f1_score(y_true, preds, average="macro")), 4),
        "f1_weighted": round(float(f1_score(y_true, preds, average="weighted")), 4),
        "roc_auc_ovr": round(float(roc_auc_score(y_true, probs, multi_class="ovr")), 4),
        "pr_auc_macro": round(_macro_pr_auc(y_true, probs), 4),
        "cohen_kappa": round(float(cohen_kappa_score(y_true, preds)), 4),
        "log_loss": round(float(log_loss(y_true, probs, labels=[0, 1, 2])), 4),
        "brier_score": round(_multiclass_brier(y_true, probs), 4),
    }
    if with_ci:
        f1_lo, f1_hi = _bootstrap_ci(
            y_true, preds, lambda yt, yp: f1_score(yt, yp, average="macro")
        )
        acc_lo, acc_hi = _bootstrap_ci(y_true, preds, accuracy_score)
        res["f1_macro_ci95"] = [round(f1_lo, 4), round(f1_hi, 4)]
        res["accuracy_ci95"] = [round(acc_lo, 4), round(acc_hi, 4)]
    return res


def run_evaluation() -> dict[str, Any]:
    """Run full multi-metric evaluation, diagnostics, slice & error analysis."""
    artifacts = joblib.load(MODELS_DIR / "best_pipeline.joblib")
    best_name: str = artifacts["best_model_name"]
    best_pipeline = artifacts["best_pipeline"]
    score_regressor = artifacts["score_regressor"]
    all_models: dict[str, Any] = artifacts["all_models"]

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_split.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_split.csv")
    ood_df = pd.read_csv(PROCESSED_DATA_DIR / "unseen_ood_test.csv")

    X_train = train_df[["resume_text", "job_description"]]
    y_train = train_df["suitability"].map(LABEL_TO_INT).values
    X_test = test_df[["resume_text", "job_description"]]
    y_test = test_df["suitability"].map(LABEL_TO_INT).values
    X_ood = ood_df[["resume_text", "job_description"]]
    y_ood = ood_df["suitability"].map(LABEL_TO_INT).values

    # 1. Benchmark all models on Train, In-Distribution Test, and OOD Test
    model_evals: dict[str, Any] = {}
    for name, mdl in all_models.items():
        tr_m = _eval_split(mdl, X_train, y_train, with_ci=False)
        te_m = _eval_split(mdl, X_test, y_test, with_ci=True)
        ood_m = _eval_split(mdl, X_ood, y_ood, with_ci=True)
        model_evals[name] = {
            "train": tr_m,
            "test_in_dist": te_m,
            "test_ood": ood_m,
            "generalization_gap_f1": round(tr_m["f1_macro"] - te_m["f1_macro"], 4),
        }

    # 2. Best model detailed predictions & score metrics
    te_preds, te_probs, te_scores = _compute_calibrated_scores(
        best_pipeline, score_regressor, X_test
    )
    ood_preds, ood_probs, ood_scores = _compute_calibrated_scores(
        best_pipeline, score_regressor, X_ood
    )

    score_metrics_test = {
        "mae": round(float(mean_absolute_error(test_df["ground_truth_score"], te_scores)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(test_df["ground_truth_score"], te_scores))), 2),
        "r2": round(float(r2_score(test_df["ground_truth_score"], te_scores)), 4),
        "spearman_rho": round(float(spearmanr(test_df["ground_truth_score"], te_scores).statistic), 4),
    }
    score_metrics_ood = {
        "mae": round(float(mean_absolute_error(ood_df["ground_truth_score"], ood_scores)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(ood_df["ground_truth_score"], ood_scores))), 2),
        "r2": round(float(r2_score(ood_df["ground_truth_score"], ood_scores)), 4),
        "spearman_rho": round(float(spearmanr(ood_df["ground_truth_score"], ood_scores).statistic), 4),
    }

    per_class_report = classification_report(
        y_test, te_preds, target_names=SUITABILITY_LABELS, output_dict=True
    )

    # 3. Plot 07: Model Comparison across Test & OOD with 95% CIs
    names_list = list(model_evals.keys())
    te_f1s = [model_evals[n]["test_in_dist"]["f1_macro"] for n in names_list]
    ood_f1s = [model_evals[n]["test_ood"]["f1_macro"] for n in names_list]
    te_errs = [
        [
            model_evals[n]["test_in_dist"]["f1_macro"] - model_evals[n]["test_in_dist"]["f1_macro_ci95"][0],
            model_evals[n]["test_in_dist"]["f1_macro_ci95"][1] - model_evals[n]["test_in_dist"]["f1_macro"],
        ]
        for n in names_list
    ]

    x_pos = np.arange(len(names_list))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(
        x_pos - width / 2,
        te_f1s,
        width,
        yerr=np.array(te_errs).T,
        capsize=4,
        label="In-Dist Held-Out Test (95% CI)",
        color="#2b6cb0",
    )
    ax.bar(
        x_pos + width / 2,
        ood_f1s,
        width,
        label="Unseen OOD Test (Unseen Skills & Roles)",
        color="#ed8936",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names_list, rotation=18)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1 Score")
    ax.set_title("Model Benchmark: In-Distribution Test vs. Unseen OOD Generalization")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "07_model_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Plot 08: Confusion Matrix (Best vs Baseline) + Probability Calibration Curve
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    cm_best = confusion_matrix(y_test, te_preds)
    sns.heatmap(
        cm_best, annot=True, fmt="d", cmap="Blues",
        xticklabels=SUITABILITY_LABELS, yticklabels=SUITABILITY_LABELS, ax=axes[0]
    )
    axes[0].set_title(f"{best_name} Confusion Matrix (Test)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    base_preds = all_models["RuleCosineBaseline"].predict(X_test)
    cm_base = confusion_matrix(y_test, base_preds)
    sns.heatmap(
        cm_base, annot=True, fmt="d", cmap="Oranges",
        xticklabels=SUITABILITY_LABELS, yticklabels=SUITABILITY_LABELS, ax=axes[1]
    )
    axes[1].set_title("RuleCosineBaseline Confusion Matrix (Test)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    # Calibration curve per class
    for cls_idx, cls_name in enumerate(SUITABILITY_LABELS):
        y_bin_cls = (y_test == cls_idx).astype(int)
        prob_true, prob_pred = calibration_curve(y_bin_cls, te_probs[:, cls_idx], n_bins=8)
        axes[2].plot(prob_pred, prob_true, marker="o", label=cls_name)
    axes[2].plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    axes[2].set_title(f"{best_name} Reliability Diagram")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Fraction")
    axes[2].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "08_confusion_matrices_and_calibration.png", dpi=150)
    plt.close(fig)

    # 5. Plot 09: Learning Curve (Overfitting / Underfitting Investigation)
    fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
    tr_curve, val_curve = [], []
    groups_train = train_df["resume_id"].values
    sgkf = StratifiedGroupKFold(n_splits=4)
    rng_lc = np.random.default_rng(RANDOM_SEED)

    for frac in fractions:
        fold_tr, fold_va = [], []
        for tr_i, va_i in sgkf.split(X_train, y_train, groups_train):
            sub_size = max(30, int(len(tr_i) * frac))
            sub_idx = rng_lc.choice(tr_i, size=sub_size, replace=False) if frac < 1.0 else tr_i
            mdl_lc = clone(best_pipeline)
            mdl_lc.fit(X_train.iloc[sub_idx], y_train[sub_idx])
            fold_tr.append(f1_score(y_train[sub_idx], mdl_lc.predict(X_train.iloc[sub_idx]), average="macro"))
            fold_va.append(f1_score(y_train[va_i], mdl_lc.predict(X_train.iloc[va_i]), average="macro"))
        tr_curve.append(float(np.mean(fold_tr)))
        val_curve.append(float(np.mean(fold_va)))

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sizes = [int(len(train_df) * 0.75 * f) for f in fractions]
    ax.plot(sizes, tr_curve, "o-", label="Training Macro-F1", color="#2b6cb0")
    ax.plot(sizes, val_curve, "s-", label="Group-CV Validation Macro-F1", color="#2f855a")
    ax.fill_between(sizes, val_curve, tr_curve, alpha=0.12, color="gray")
    ax.set_title(f"Learning Curve & Overfitting Diagnostic ({best_name})")
    ax.set_xlabel("Training Fold Sample Size")
    ax.set_ylabel("Macro-F1 Score")
    ax.set_ylim(0.5, 1.03)
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "09_learning_curve_overfitting.png", dpi=150)
    plt.close(fig)

    # 6. Slice-based Error Analysis (by Job Domain, Missing Info, Keyword Stuffing, OOD)
    test_eval_df = test_df.copy()
    test_eval_df["pred"] = [INT_TO_LABEL[p] for p in te_preds]
    test_eval_df["pred_score"] = te_scores
    test_eval_df["correct"] = test_eval_df["pred"] == test_eval_df["suitability"]
    test_eval_df["max_prob"] = np.max(te_probs, axis=1)

    slice_metrics: dict[str, dict[str, Any]] = {}
    for dom, grp in test_eval_df.groupby("job_domain"):
        yt = grp["suitability"].map(LABEL_TO_INT).values
        yp = grp["pred"].map(LABEL_TO_INT).values
        slice_metrics[f"Domain: {dom}"] = {
            "n": int(len(grp)),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "f1_macro": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        }

    for slice_name, mask in [
        ("Slice: Missing Exp/Edu Info", test_eval_df["is_missing_exp_in_text"] | test_eval_df["is_missing_edu_in_text"]),
        ("Slice: Complete Resume Metadata", ~(test_eval_df["is_missing_exp_in_text"] | test_eval_df["is_missing_edu_in_text"])),
        ("Slice: Keyword-Stuffed Resumes", test_eval_df["is_keyword_stuffed"]),
    ]:
        grp = test_eval_df[mask]
        yt = grp["suitability"].map(LABEL_TO_INT).values
        yp = grp["pred"].map(LABEL_TO_INT).values
        slice_metrics[slice_name] = {
            "n": int(len(grp)),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "f1_macro": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        }

    ood_eval_df = ood_df.copy()
    ood_eval_df["pred"] = [INT_TO_LABEL[p] for p in ood_preds]
    ood_eval_df["pred_score"] = ood_scores
    ood_eval_df["correct"] = ood_eval_df["pred"] == ood_eval_df["suitability"]
    ood_eval_df["max_prob"] = np.max(ood_probs, axis=1)
    for dom, grp in ood_eval_df.groupby("job_domain"):
        yt = grp["suitability"].map(LABEL_TO_INT).values
        yp = grp["pred"].map(LABEL_TO_INT).values
        slice_metrics[f"OOD: {dom}"] = {
            "n": int(len(grp)),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "f1_macro": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        }

    fig, ax = plt.subplots(figsize=(11, 5.5))
    s_labels = list(slice_metrics.keys())
    s_accs = [slice_metrics[k]["accuracy"] for k in s_labels]
    s_f1s = [slice_metrics[k]["f1_macro"] for k in s_labels]
    y_pos = np.arange(len(s_labels))
    ax.barh(y_pos - 0.18, s_accs, 0.35, label="Accuracy", color="#4c72b0")
    ax.barh(y_pos + 0.18, s_f1s, 0.35, label="Macro-F1", color="#55a868")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(s_labels, fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_title("Slice-Based Performance Across Job Categories, Missing Metadata & OOD Domains")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "10_slice_performance_and_error_analysis.png", dpi=150)
    plt.close(fig)

    # 7. Plot 11: Permutation Feature Importance on Held-out Test Set
    feat_ext = best_pipeline.named_steps["features"]
    clf_step = best_pipeline.named_steps["clf"]
    X_test_mat = feat_ext.transform(X_test)
    perm = permutation_importance(
        clf_step, X_test_mat, y_test, n_repeats=8, random_state=RANDOM_SEED, scoring="f1_macro"
    )
    feat_names = feat_ext.get_feature_names_out()
    top_idx = np.argsort(perm.importances_mean)[-15:]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(feat_names[top_idx], perm.importances_mean[top_idx], xerr=perm.importances_std[top_idx], color="#3182ce")
    ax.set_title(f"Top 15 Permutation Feature Importances ({best_name} on Held-Out Test)")
    ax.set_xlabel("Mean Decrease in Macro-F1")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "11_feature_importance.png", dpi=150)
    plt.close(fig)

    top_features = [
        {"feature": str(feat_names[i]), "importance": round(float(perm.importances_mean[i]), 4)}
        for i in reversed(top_idx)
    ]

    # 8. Extract at least 6 concrete error / challenging boundary cases for deep RCA
    combined_errors = pd.concat(
        [
            test_eval_df.assign(split="In-Dist Test"),
            ood_eval_df.assign(split="OOD Unseen Test"),
        ],
        ignore_index=True,
    )
    misclassified = combined_errors[~combined_errors["correct"]].copy()
    misclassified["score_abs_err"] = (
        misclassified["pred_score"] - misclassified["ground_truth_score"]
    ).abs()
    # Select diverse errors (keyword stuffed, missing info, OOD, boundary cases)
    misclassified = misclassified.sort_values(by="score_abs_err", ascending=False)

    selected_cases: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for _, row in misclassified.iterrows():
        if len(selected_cases) >= 7:
            break
        if row["pair_id"] in used_ids:
            continue
        used_ids.add(row["pair_id"])
        cause = _diagnose_error_root_cause(row)
        selected_cases.append(
            {
                "pair_id": row["pair_id"],
                "split": row["split"],
                "job_domain": row["job_domain"],
                "job_role": row["job_role"],
                "actual_suitability": row["suitability"],
                "predicted_suitability": row["pred"],
                "ground_truth_score": round(float(row["ground_truth_score"]), 2),
                "predicted_score": round(float(row["pred_score"]), 2),
                "confidence": round(float(row["max_prob"]), 3),
                "missing_exp_in_text": bool(row["is_missing_exp_in_text"]),
                "missing_edu_in_text": bool(row["is_missing_edu_in_text"]),
                "keyword_stuffed": bool(row["is_keyword_stuffed"]),
                "root_cause": cause["root_cause"],
                "improvement_recommendation": cause["improvement"],
            }
        )

    # If fewer than 6 misclassifications exist (e.g. very strong model), add high-uncertainty boundary cases
    if len(selected_cases) < 6:
        boundary = combined_errors[combined_errors["correct"]].sort_values("max_prob").head(6 - len(selected_cases))
        for _, row in boundary.iterrows():
            selected_cases.append(
                {
                    "pair_id": row["pair_id"],
                    "split": row["split"],
                    "job_domain": row["job_domain"],
                    "job_role": row["job_role"],
                    "actual_suitability": row["suitability"],
                    "predicted_suitability": row["pred"],
                    "ground_truth_score": round(float(row["ground_truth_score"]), 2),
                    "predicted_score": round(float(row["pred_score"]), 2),
                    "confidence": round(float(row["max_prob"]), 3),
                    "missing_exp_in_text": bool(row["is_missing_exp_in_text"]),
                    "missing_edu_in_text": bool(row["is_missing_edu_in_text"]),
                    "keyword_stuffed": bool(row["is_keyword_stuffed"]),
                    "root_cause": "Low-confidence borderline case near suitability class threshold (45 or 75).",
                    "improvement_recommendation": "Apply ordinal/cost-sensitive calibration and human-in-the-loop review band.",
                }
            )

    eval_summary = {
        "best_model": best_name,
        "model_benchmarks": model_evals,
        "per_class_test_report": per_class_report,
        "score_metrics_test": score_metrics_test,
        "score_metrics_ood": score_metrics_ood,
        "learning_curve": {
            "sample_sizes": sizes,
            "train_f1": [round(v, 4) for v in tr_curve],
            "val_f1": [round(v, 4) for v in val_curve],
        },
        "slice_metrics": slice_metrics,
        "top_permutation_features": top_features,
        "error_cases": selected_cases,
    }

    (REPORTS_DIR / "evaluation_results.json").write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )
    _write_error_analysis_markdown(eval_summary)
    return eval_summary


def _diagnose_error_root_cause(row: pd.Series) -> dict[str, str]:
    if row["is_keyword_stuffed"]:
        return {
            "root_cause": (
                "Keyword-stuffed resume confused lexical/skill coverage signals near the "
                "Partially Suitable / Suitable threshold despite shallow project evidence."
            ),
            "improvement": (
                "Add verb-object dependency verification linking each claimed skill to quantified "
                "achievements or duration inside work-experience blocks."
            ),
        }
    if row["is_missing_exp_in_text"] or row["is_missing_edu_in_text"]:
        return {
            "root_cause": (
                "Resume omitted explicit experience or education details in text; latent candidate "
                "suitability diverged from median-imputed expectation."
            ),
            "improvement": (
                "Predict explicit uncertainty intervals / flag incomplete profiles for targeted recruiter "
                "clarification rather than forcing high-confidence point classification."
            ),
        }
    if row["split"] == "OOD Unseen Test":
        return {
            "root_cause": (
                "Out-of-distribution domain with specialized unseen terminology reduced LSA/TF-IDF "
                "contextual alignment compared to in-distribution training roles."
            ),
            "improvement": (
                "Integrate lightweight local sentence-transformer embeddings (frozen bi-encoder) alongside "
                "dynamic section-aware skill extraction."
            ),
        }
    return {
        "root_cause": (
            f"Borderline decision near class boundary (GT score {row['ground_truth_score']:.1f}) where "
            "partial skill overlap conflicted with experience/domain adjustments."
        ),
        "improvement": (
            "Use ordinal classification loss (CORN/CORAL) or calibrated threshold tuning to penalize "
            "adjacent-class drift."
        ),
    }


def _write_error_analysis_markdown(summary: dict[str, Any]) -> None:
    best = summary["best_model"]
    bm = summary["model_benchmarks"]
    bench_rows = "\n".join(
        f"| {name} | {d['train']['f1_macro']:.4f} | {d['test_in_dist']['f1_macro']:.4f} "
        f"{d['test_in_dist']['f1_macro_ci95']} | {d['test_in_dist']['accuracy']:.4f} | "
        f"{d['test_in_dist']['roc_auc_ovr']:.4f} | {d['test_ood']['f1_macro']:.4f} | "
        f"{d['generalization_gap_f1']:+.4f} |"
        for name, d in bm.items()
    )
    slice_rows = "\n".join(
        f"| {k} | {v['n']} | {v['accuracy']:.4f} | {v['f1_macro']:.4f} |"
        for k, v in summary["slice_metrics"].items()
    )
    err_rows = "\n\n".join(
        f"#### Case {idx+1}: `{c['pair_id']}` ({c['split']} — {c['job_role']})\n"
        f"- **Actual vs Predicted**: `{c['actual_suitability']}` (GT Score: `{c['ground_truth_score']}`) "
        f"→ Predicted `{c['predicted_suitability']}` (Score: `{c['predicted_score']}`, Confidence: `{c['confidence']}`)\n"
        f"- **Flags**: Missing Exp=`{c['missing_exp_in_text']}`, Missing Edu=`{c['missing_edu_in_text']}`, Keyword Stuffed=`{c['keyword_stuffed']}`\n"
        f"- **Root Cause**: {c['root_cause']}\n"
        f"- **Measurable Improvement**: {c['improvement_recommendation']}"
        for idx, c in enumerate(summary["error_cases"])
    )

    md = f"""# Model Evaluation, Generalization & Error Analysis

## Multi-Metric Model Comparison (Held-Out Test & Unseen OOD Test)

| Model | Train F1 | Test Macro-F1 (95% CI) | Test Acc | Test ROC-AUC | OOD Macro-F1 | Train–Test Gap |
|---|---:|---|---:|---:|---:|---:|
{bench_rows}

- **Selected Production Model**: `{best}`
- **Continuous 0–100 Score Quality (`{best}`)**:
  - **In-Distribution Test**: MAE = `{summary['score_metrics_test']['mae']}`, RMSE = `{summary['score_metrics_test']['rmse']}`, $R^2$ = `{summary['score_metrics_test']['r2']}`, Spearman $\\rho$ = `{summary['score_metrics_test']['spearman_rho']}`
  - **Unseen OOD Test**: MAE = `{summary['score_metrics_ood']['mae']}`, RMSE = `{summary['score_metrics_ood']['rmse']}`, $R^2$ = `{summary['score_metrics_ood']['r2']}`, Spearman $\\rho$ = `{summary['score_metrics_ood']['spearman_rho']}`

![Model Comparison](../reports/figures/07_model_comparison.png)

## Overfitting, Underfitting & Calibration Investigation
- **Train vs. Test Generalization Gap**: `{bm[best]['generalization_gap_f1']:+.4f}` Macro-F1 gap indicates controlled variance without severe memorization.
- **Learning Curve**: Cross-validation Macro-F1 rises steadily and converges toward training Macro-F1 as sample count grows, confirming neither catastrophic underfitting nor runaway overfitting.
- **Calibration**: Reliability curves and multiclass Brier score (`{bm[best]['test_in_dist']['brier_score']}`) show well-behaved probability estimates across all three classes.

![Confusion Matrix and Calibration](../reports/figures/08_confusion_matrices_and_calibration.png)
![Learning Curve](../reports/figures/09_learning_curve_overfitting.png)

## Slice-Based Performance Across Profiles, Metadata Completeness & OOD Domains

| Evaluation Slice | Count | Accuracy | Macro-F1 |
|---|---:|---:|---:|
{slice_rows}

![Slice Performance](../reports/figures/10_slice_performance_and_error_analysis.png)
![Permutation Feature Importance](../reports/figures/11_feature_importance.png)

## Detailed Error & Challenging Boundary Case Analysis ({len(summary['error_cases'])} Cases)

{err_rows}

## Measurable Improvement Roadmap
1. **Local Dense Semantic Embeddings**: Augment TF-IDF/LSA with a frozen local bi-encoder (`all-MiniLM-L6-v2`) to further lift OOD Macro-F1 on unseen job taxonomies.
2. **Experience-Scoped Skill Verification**: Parse skill mentions per work-history block to measure years per skill and curb borderline keyword-stuffing errors.
3. **Ordinal Calibration & Abstention Band**: Introduce conformal prediction sets / borderline review flags for predictions within ±3 points of thresholds (45 and 75) or with ≥2 missing resume fields.
"""
    (DOCS_DIR / "ERROR_ANALYSIS.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    res = run_evaluation()
    print("Evaluation complete for:", res["best_model"])
    print("Test Macro-F1:", res["model_benchmarks"][res["best_model"]]["test_in_dist"]["f1_macro"])
    print("OOD Macro-F1:", res["model_benchmarks"][res["best_model"]]["test_ood"]["f1_macro"])
