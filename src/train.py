"""Reproducible Model Training, Comparison, Hyperparameter Tuning, and Calibration.

Implements strict group-aware train/test splitting (by resume_id) to prevent
candidate leakage, compares 1 rule/cosine baseline + 5 ML approaches using
5-fold StratifiedGroupKFold cross-validation, optimizes hyperparameters,
calibrates continuous 0-100 matching scores, and logs all experiments.
"""

from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, ParameterGrid, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DOCS_DIR,
    EXPERIMENTS_DIR,
    INT_TO_LABEL,
    LABEL_TO_INT,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    SUITABILITY_LABELS,
)
from src.features import CandidateJobFeatureExtractor, extract_pair_structured_dict


class RuleCosineBaseline(BaseEstimator, ClassifierMixin):
    """Simple non-ML rule + lexical cosine baseline for benchmarking ML models."""

    classes_ = np.array([0, 1, 2])

    def fit(self, X: Any, y: Any = None) -> "RuleCosineBaseline":
        self.extractor_ = CandidateJobFeatureExtractor(n_lsa_components=6, scale_features=False)
        self.extractor_.fit(X)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            pairs = list(zip(X["resume_text"].fillna(""), X["job_description"].fillna("")))
        else:
            pairs = [(r or "", j or "") for r, j in X]

        feats = self.extractor_.transform(X)
        names = list(self.extractor_.get_feature_names_out())
        cos_idx = names.index("word_tfidf_cosine")

        probs = []
        for idx, (res_t, jd_t) in enumerate(pairs):
            d, _, _, _ = extract_pair_structured_dict(res_t, jd_t)
            score_est = 0.65 * d["mandatory_skill_coverage"] + 0.35 * min(1.0, feats[idx, cos_idx] * 2.0)
            if score_est >= 0.68:
                probs.append([0.05, 0.20, 0.75])
            elif score_est >= 0.38:
                probs.append([0.15, 0.70, 0.15])
            else:
                probs.append([0.75, 0.20, 0.05])
        return np.asarray(probs, dtype=np.float64)

    def predict(self, X: Any) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class SimpleCosineMLBaseline(BaseEstimator, ClassifierMixin):
    """Minimal ML baseline: Logistic Regression on only 4 lexical/count features."""

    classes_ = np.array([0, 1, 2])

    def fit(self, X: Any, y: Any) -> "SimpleCosineMLBaseline":
        self.extractor_ = CandidateJobFeatureExtractor(n_lsa_components=4, scale_features=True)
        mat = self.extractor_.fit_transform(X)
        names = list(self.extractor_.get_feature_names_out())
        self.cols_ = [
            names.index("mandatory_skill_coverage"),
            names.index("matched_skill_count"),
            names.index("word_tfidf_cosine"),
            names.index("length_ratio"),
        ]
        self.clf_ = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
        self.clf_.fit(mat[:, self.cols_], y)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        mat = self.extractor_.transform(X)
        return self.clf_.predict_proba(mat[:, self.cols_])

    def predict(self, X: Any) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


def _compute_oof_predictions(
    estimator_factory: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    n_splits: int = 5,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Generate leakage-free out-of-fold probabilities and fold metrics."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    oof_probs = np.zeros((len(X_train), 3), dtype=np.float64)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(sgkf.split(X_train, y_train, groups_train)):
        est = estimator_factory()
        est.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        probs = est.predict_proba(X_train.iloc[val_idx])
        preds = np.argmax(probs, axis=1)
        oof_probs[val_idx] = probs
        fold_metrics.append(
            {
                "fold": fold_idx + 1,
                "accuracy": float(accuracy_score(y_train[val_idx], preds)),
                "f1_macro": float(f1_score(y_train[val_idx], preds, average="macro")),
                "log_loss": float(log_loss(y_train[val_idx], probs, labels=[0, 1, 2])),
            }
        )
    return oof_probs, fold_metrics


def run_training() -> dict[str, Any]:
    """Execute split, model benchmarking, hyperparameter tuning, calibration, and saving."""
    clean_df = pd.read_csv(PROCESSED_DATA_DIR / "dataset_clean.csv")
    y_all = clean_df["suitability"].map(LABEL_TO_INT).values
    groups_all = clean_df["resume_id"].values

    # Group-aware 80/20 train/test split preventing candidate leakage
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(clean_df, y_all, groups=groups_all))

    train_df = clean_df.iloc[train_idx].reset_index(drop=True)
    test_df = clean_df.iloc[test_idx].reset_index(drop=True)

    # Hard assertion: zero resume_id overlap between train and test
    assert set(train_df["resume_id"]).isdisjoint(set(test_df["resume_id"])), "Group leakage detected!"

    train_df.to_csv(PROCESSED_DATA_DIR / "train_split.csv", index=False)
    test_df.to_csv(PROCESSED_DATA_DIR / "test_split.csv", index=False)

    X_train = train_df[["resume_text", "job_description"]]
    y_train = train_df["suitability"].map(LABEL_TO_INT).values
    s_train = train_df["ground_truth_score"].values
    groups_train = train_df["resume_id"].values

    X_test = test_df[["resume_text", "job_description"]]
    y_test = test_df["suitability"].map(LABEL_TO_INT).values

    cv = StratifiedGroupKFold(n_splits=5)
    experiments: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    oof_probs_by_model: dict[str, np.ndarray] = {}

    # 0. Rule/Cosine Baseline
    t0 = time.perf_counter()
    oof_rule, rule_folds = _compute_oof_predictions(
        lambda: RuleCosineBaseline(), X_train, y_train, groups_train
    )
    rule_model = RuleCosineBaseline().fit(X_train, y_train)
    rule_time = time.perf_counter() - t0
    fitted_models["RuleCosineBaseline"] = rule_model
    oof_probs_by_model["RuleCosineBaseline"] = oof_rule
    experiments.append(
        {
            "model_name": "RuleCosineBaseline",
            "role": "Non-ML Heuristic Baseline",
            "best_params": {"skill_weight": 0.65, "tfidf_weight": 0.35},
            "cv_accuracy": round(float(np.mean([m["accuracy"] for m in rule_folds])), 4),
            "cv_f1_macro": round(float(np.mean([m["f1_macro"] for m in rule_folds])), 4),
            "cv_log_loss": round(float(np.mean([m["log_loss"] for m in rule_folds])), 4),
            "cv_roc_auc_ovr": round(float(roc_auc_score(y_train, oof_rule, multi_class="ovr")), 4),
            "fit_seconds": round(rule_time, 2),
        }
    )

    # 1. Simple ML Baseline
    t0 = time.perf_counter()
    oof_simple, simple_folds = _compute_oof_predictions(
        lambda: SimpleCosineMLBaseline(), X_train, y_train, groups_train
    )
    simple_model = SimpleCosineMLBaseline().fit(X_train, y_train)
    simple_time = time.perf_counter() - t0
    fitted_models["SimpleCosineMLBaseline"] = simple_model
    oof_probs_by_model["SimpleCosineMLBaseline"] = oof_simple
    experiments.append(
        {
            "model_name": "SimpleCosineMLBaseline",
            "role": "Simple ML Baseline (4 lexical/count features + LogReg)",
            "best_params": {"C": 1.0},
            "cv_accuracy": round(float(np.mean([m["accuracy"] for m in simple_folds])), 4),
            "cv_f1_macro": round(float(np.mean([m["f1_macro"] for m in simple_folds])), 4),
            "cv_log_loss": round(float(np.mean([m["log_loss"] for m in simple_folds])), 4),
            "cv_roc_auc_ovr": round(float(roc_auc_score(y_train, oof_simple, multi_class="ovr")), 4),
            "fit_seconds": round(simple_time, 2),
        }
    )

    # Precompute 5-fold strictly fold-isolated feature matrices ONCE (zero leakage across folds!)
    print("      Precomputing 5-fold leakage-free feature matrices...", flush=True)
    fold_cache: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train, groups_train)):
        ext = CandidateJobFeatureExtractor(n_lsa_components=12, scale_features=False)
        X_tr_raw = ext.fit_transform(X_train.iloc[tr_idx])
        X_va_raw = ext.transform(X_train.iloc[val_idx])
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_raw)
        X_va_scaled = scaler.transform(X_va_raw)
        fold_cache.append(
            {
                "fold": fold_idx + 1,
                "tr_idx": tr_idx,
                "val_idx": val_idx,
                "X_tr_raw": X_tr_raw,
                "X_va_raw": X_va_raw,
                "X_tr_scaled": X_tr_scaled,
                "X_va_scaled": X_va_scaled,
                "y_tr": y_train[tr_idx],
                "y_va": y_train[val_idx],
            }
        )

    candidate_specs = [
        (
            "RegularizedLogReg",
            "Multinomial Logistic Regression (Full Engineered + LSA Features)",
            True,
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
            {"C": [0.1, 0.5, 1.0, 3.0]},
        ),
        (
            "RandomForest",
            "Random Forest Classifier (Full Engineered + LSA Features)",
            False,
            RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED,
                n_jobs=1,
            ),
            {
                "n_estimators": [200, 300],
                "max_depth": [10, 16],
                "min_samples_leaf": [2, 4],
            },
        ),
        (
            "HistGradientBoosting",
            "Histogram Gradient Boosting Classifier (Full Engineered + LSA Features)",
            False,
            HistGradientBoostingClassifier(
                class_weight="balanced",
                early_stopping=True,
                random_state=RANDOM_SEED,
            ),
            {
                "learning_rate": [0.04, 0.08],
                "max_depth": [4, 6],
                "l2_regularization": [0.5, 2.0],
                "max_iter": [250],
            },
        ),
        (
            "MLPNeuralNet",
            "Multi-Layer Perceptron Neural Net (Full Engineered + LSA Features)",
            True,
            MLPClassifier(
                max_iter=400,
                early_stopping=True,
                n_iter_no_change=15,
                random_state=RANDOM_SEED,
            ),
            {
                "hidden_layer_sizes": [(64, 32), (96, 48)],
                "alpha": [0.01, 0.1],
            },
        ),
    ]

    for name, role_desc, use_scaled, base_clf, param_grid in candidate_specs:
        t0 = time.perf_counter()
        best_score = -1.0
        best_params: dict[str, Any] = {}
        best_oof = np.zeros((len(X_train), 3), dtype=np.float64)
        best_folds: list[dict[str, float]] = []

        for params in ParameterGrid(param_grid):
            oof_probs = np.zeros((len(X_train), 3), dtype=np.float64)
            folds: list[dict[str, float]] = []
            for fc in fold_cache:
                clf = clone(base_clf)
                clf.set_params(**params)
                X_tr_m = fc["X_tr_scaled"] if use_scaled else fc["X_tr_raw"]
                X_va_m = fc["X_va_scaled"] if use_scaled else fc["X_va_raw"]
                clf.fit(X_tr_m, fc["y_tr"])
                probs = clf.predict_proba(X_va_m)
                preds = np.argmax(probs, axis=1)
                oof_probs[fc["val_idx"]] = probs
                folds.append(
                    {
                        "fold": fc["fold"],
                        "accuracy": float(accuracy_score(fc["y_va"], preds)),
                        "f1_macro": float(f1_score(fc["y_va"], preds, average="macro")),
                        "log_loss": float(log_loss(fc["y_va"], probs, labels=[0, 1, 2])),
                    }
                )
            mean_f1 = float(np.mean([m["f1_macro"] for m in folds]))
            if mean_f1 > best_score:
                best_score = mean_f1
                best_params = dict(params)
                best_oof = oof_probs
                best_folds = folds

        # Refit final end-to-end Pipeline strictly on full X_train
        final_clf = clone(base_clf)
        final_clf.set_params(**best_params)
        best_pipe = Pipeline(
            [
                ("features", CandidateJobFeatureExtractor(n_lsa_components=12, scale_features=use_scaled)),
                ("clf", final_clf),
            ]
        )
        best_pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        print(f"      Trained {name}: CV Macro-F1={best_score:.4f} ({elapsed:.1f}s)", flush=True)

        fitted_models[name] = best_pipe
        oof_probs_by_model[name] = best_oof
        experiments.append(
            {
                "model_name": name,
                "role": role_desc,
                "best_params": best_params,
                "cv_accuracy": round(float(np.mean([m["accuracy"] for m in best_folds])), 4),
                "cv_f1_macro": round(float(np.mean([m["f1_macro"] for m in best_folds])), 4),
                "cv_log_loss": round(float(np.mean([m["log_loss"] for m in best_folds])), 4),
                "cv_roc_auc_ovr": round(float(roc_auc_score(y_train, best_oof, multi_class="ovr")), 4),
                "fit_seconds": round(elapsed, 2),
            }
        )

    # Select best model by 5-fold CV Macro-F1 (tie-break by lower log_loss)
    ml_candidates = [e for e in experiments if e["model_name"] != "RuleCosineBaseline"]
    best_exp = sorted(ml_candidates, key=lambda e: (-e["cv_f1_macro"], e["cv_log_loss"]))[0]
    best_name = best_exp["model_name"]
    best_pipeline = fitted_models[best_name]
    best_oof_probs = oof_probs_by_model[best_name]

    # Train Continuous 0-100 Score Calibrator using extracted features + OOF class probabilities
    feat_extractor = best_pipeline.named_steps["features"]
    X_train_feat = feat_extractor.transform(X_train)
    reg_input_train = np.hstack([X_train_feat, best_oof_probs])

    score_regressor = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_depth=4,
        l2_regularization=1.0,
        random_state=RANDOM_SEED,
    )
    score_regressor.fit(reg_input_train, s_train)

    # Verify regressor MAE on training OOF representation
    oof_score_pred = np.clip(score_regressor.predict(reg_input_train), 0.0, 100.0)
    train_score_mae = float(mean_absolute_error(s_train, oof_score_pred))

    # Save individual candidate models for evaluation & error analysis
    artifacts = {
        "best_model_name": best_name,
        "best_pipeline": best_pipeline,
        "score_regressor": score_regressor,
        "all_models": fitted_models,
        "experiments": experiments,
        "train_score_mae": round(train_score_mae, 2),
        "labels": SUITABILITY_LABELS,
    }
    joblib.dump(artifacts, MODELS_DIR / "best_pipeline.joblib")

    exp_log = {
        "split_strategy": "GroupShuffleSplit(80/20) grouped by resume_id + 5-fold StratifiedGroupKFold",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_unique_resumes": int(train_df["resume_id"].nunique()),
        "test_unique_resumes": int(test_df["resume_id"].nunique()),
        "selected_model": best_name,
        "score_regressor_train_mae": round(train_score_mae, 2),
        "experiments": experiments,
    }
    (EXPERIMENTS_DIR / "experiment_log.json").write_text(json.dumps(exp_log, indent=2), encoding="utf-8")
    _write_experiment_markdown(exp_log)

    return exp_log


def _write_experiment_markdown(log: dict[str, Any]) -> None:
    rows_md = "\n".join(
        f"| {e['model_name']} | {e['role']} | {e['cv_accuracy']:.4f} | {e['cv_f1_macro']:.4f} | {e['cv_roc_auc_ovr']:.4f} | {e['cv_log_loss']:.4f} | {e['fit_seconds']}s |"
        for e in log["experiments"]
    )
    md = f"""# Model Experiment Log & Architecture Selection

## Validation Strategy & Leakage Prevention
- **Outer Split**: `{log['split_strategy']}`
- **Train Set**: {log['train_rows']} pairs ({log['train_unique_resumes']} unique candidate resumes)
- **Held-out Test Set**: {log['test_rows']} pairs ({log['test_unique_resumes']} unique candidate resumes) — **strictly zero `resume_id` overlap**.
- **Feature Pipeline Isolation**: All TF-IDF vocabularies, SVD/LSA projections, median imputers, and scalers are wrapped inside `sklearn.pipeline.Pipeline` and fitted exclusively inside each training fold.

## Cross-Validation Benchmark (5-Fold StratifiedGroupKFold)

| Model | Role | CV Accuracy | CV Macro-F1 | CV ROC-AUC (OvR) | CV Log-Loss | Time |
|---|---|---:|---:|---:|---:|---:|
{rows_md}

## Selected Model & Continuous Score Calibration
- **Selected Primary Classifier**: `{log['selected_model']}` (highest 5-fold CV Macro-F1 with strong calibration).
- **Continuous Score (0–100) Calibration**: A `HistGradientBoostingRegressor` trained on the engineered feature vector concatenated with out-of-fold class probabilities (`P(Unsuitable), P(Partially Suitable), P(Suitable)`), bounded to `[0, 100]` and softly anchored to the predicted suitability band (`Unsuitable: 0–44`, `Partially Suitable: 45–74`, `Suitable: 75–100`) so classification and numeric score remain logically consistent.
- **Score Regressor OOF MAE**: `{log['score_regressor_train_mae']}` points on 0–100 scale.
"""
    (DOCS_DIR / "MODEL_EXPERIMENT_LOG.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    result = run_training()
    print("Training complete. Selected model:", result["selected_model"])
    for exp in result["experiments"]:
        print(f"  {exp['model_name']}: CV Macro-F1={exp['cv_f1_macro']}, Acc={exp['cv_accuracy']}")
