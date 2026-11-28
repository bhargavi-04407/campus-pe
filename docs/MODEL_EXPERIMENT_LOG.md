# Model Experiment Log & Architecture Selection

## Validation Strategy & Leakage Prevention
- **Outer Split**: `GroupShuffleSplit(80/20) grouped by resume_id + 5-fold StratifiedGroupKFold`
- **Train Set**: 1439 pairs (360 unique candidate resumes)
- **Held-out Test Set**: 360 pairs (90 unique candidate resumes) — **strictly zero `resume_id` overlap**.
- **Feature Pipeline Isolation**: All TF-IDF vocabularies, SVD/LSA projections, median imputers, and scalers are wrapped inside `sklearn.pipeline.Pipeline` and fitted exclusively inside each training fold.

## Cross-Validation Benchmark (5-Fold StratifiedGroupKFold)

| Model | Role | CV Accuracy | CV Macro-F1 | CV ROC-AUC (OvR) | CV Log-Loss | Time |
|---|---|---:|---:|---:|---:|---:|
| RuleCosineBaseline | Non-ML Heuristic Baseline | 0.5844 | 0.4775 | 0.7104 | 0.9719 | 37.88s |
| SimpleCosineMLBaseline | Simple ML Baseline (4 lexical/count features + LogReg) | 0.7762 | 0.7429 | 0.9007 | 0.5095 | 54.43s |
| RegularizedLogReg | Multinomial Logistic Regression (Full Engineered + LSA Features) | 0.8464 | 0.8386 | 0.9555 | 0.3523 | 15.37s |
| RandomForest | Random Forest Classifier (Full Engineered + LSA Features) | 0.8909 | 0.8789 | 0.9735 | 0.2817 | 80.19s |
| HistGradientBoosting | Histogram Gradient Boosting Classifier (Full Engineered + LSA Features) | 0.8860 | 0.8748 | 0.9698 | 0.2935 | 182.97s |
| MLPNeuralNet | Multi-Layer Perceptron Neural Net (Full Engineered + LSA Features) | 0.8582 | 0.8362 | 0.9592 | 0.3236 | 22.31s |

## Selected Model & Continuous Score Calibration
- **Selected Primary Classifier**: `RandomForest` (highest 5-fold CV Macro-F1 with strong calibration).
- **Continuous Score (0–100) Calibration**: A `HistGradientBoostingRegressor` trained on the engineered feature vector concatenated with out-of-fold class probabilities (`P(Unsuitable), P(Partially Suitable), P(Suitable)`), bounded to `[0, 100]` and softly anchored to the predicted suitability band (`Unsuitable: 0–44`, `Partially Suitable: 45–74`, `Suitable: 75–100`) so classification and numeric score remain logically consistent.
- **Score Regressor OOF MAE**: `3.24` points on 0–100 scale.
