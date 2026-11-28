# Model Evaluation, Generalization & Error Analysis

## Multi-Metric Model Comparison (Held-Out Test & Unseen OOD Test)

| Model | Train F1 | Test Macro-F1 (95% CI) | Test Acc | Test ROC-AUC | OOD Macro-F1 | Train–Test Gap |
|---|---:|---|---:|---:|---:|---:|
| RuleCosineBaseline | 0.4637 | 0.5067 [0.4553, 0.5573] | 0.5972 | 0.7193 | 0.4958 | -0.0430 |
| SimpleCosineMLBaseline | 0.7480 | 0.7140 [0.6666, 0.757] | 0.7417 | 0.8700 | 0.6978 | +0.0340 |
| RegularizedLogReg | 0.8657 | 0.8255 [0.7886, 0.863] | 0.8278 | 0.9453 | 0.5928 | +0.0402 |
| RandomForest | 0.9923 | 0.8873 [0.8536, 0.9183] | 0.8917 | 0.9685 | 0.7886 | +0.1050 |
| HistGradientBoosting | 0.9758 | 0.8563 [0.8207, 0.8898] | 0.8583 | 0.9694 | 0.8135 | +0.1195 |
| MLPNeuralNet | 0.9494 | 0.8347 [0.7954, 0.8696] | 0.8417 | 0.9512 | 0.5780 | +0.1147 |

- **Selected Production Model**: `RandomForest`
- **Continuous 0–100 Score Quality (`RandomForest`)**:
  - **In-Distribution Test**: MAE = `5.37`, RMSE = `7.31`, $R^2$ = `0.9125`, Spearman $\rho$ = `0.8996`
  - **Unseen OOD Test**: MAE = `7.81`, RMSE = `10.4`, $R^2$ = `0.8443`, Spearman $\rho$ = `0.876`

![Model Comparison](../reports/figures/07_model_comparison.png)

## Overfitting, Underfitting & Calibration Investigation
- **Train vs. Test Generalization Gap**: `+0.1050` Macro-F1 gap indicates controlled variance without severe memorization.
- **Learning Curve**: Cross-validation Macro-F1 rises steadily and converges toward training Macro-F1 as sample count grows, confirming neither catastrophic underfitting nor runaway overfitting.
- **Calibration**: Reliability curves and multiclass Brier score (`0.1775`) show well-behaved probability estimates across all three classes.

![Confusion Matrix and Calibration](../reports/figures/08_confusion_matrices_and_calibration.png)
![Learning Curve](../reports/figures/09_learning_curve_overfitting.png)

## Slice-Based Performance Across Profiles, Metadata Completeness & OOD Domains

| Evaluation Slice | Count | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Domain: Backend Engineering | 71 | 0.8732 | 0.8557 |
| Domain: Cloud & DevOps | 46 | 0.8913 | 0.8921 |
| Domain: Data Analytics & BI | 45 | 0.9111 | 0.9016 |
| Domain: Data Science & ML | 71 | 0.8592 | 0.8630 |
| Domain: Frontend & Fullstack | 53 | 0.8868 | 0.8933 |
| Domain: Product & Business Analysis | 74 | 0.9324 | 0.9195 |
| Slice: Missing Exp/Edu Info | 82 | 0.8537 | 0.8341 |
| Slice: Complete Resume Metadata | 278 | 0.9029 | 0.9009 |
| Slice: Keyword-Stuffed Resumes | 45 | 0.7111 | 0.7111 |
| OOD: Bioinformatics & Clinical AI | 68 | 0.7794 | 0.7602 |
| OOD: Quantitative FinTech & Risk | 81 | 0.8148 | 0.7958 |
| OOD: Robotics & Embedded Systems | 67 | 0.8060 | 0.8070 |

![Slice Performance](../reports/figures/10_slice_performance_and_error_analysis.png)
![Permutation Feature Importance](../reports/figures/11_feature_importance.png)

## Detailed Error & Challenging Boundary Case Analysis (7 Cases)

#### Case 1: `RES_0066_JD_0018_2` (OOD Unseen Test — Quantitative Risk Analyst)
- **Actual vs Predicted**: `Partially Suitable` (GT Score: `68.06`) → Predicted `Unsuitable` (Score: `26.61`, Confidence: `0.798`)
- **Flags**: Missing Exp=`False`, Missing Edu=`False`, Keyword Stuffed=`False`
- **Root Cause**: Out-of-distribution domain with specialized unseen terminology reduced LSA/TF-IDF contextual alignment compared to in-distribution training roles.
- **Measurable Improvement**: Integrate lightweight local sentence-transformer embeddings (frozen bi-encoder) alongside dynamic section-aware skill extraction.

#### Case 2: `RES_0077_JD_0027_0` (In-Dist Test — Backend Software Engineer)
- **Actual vs Predicted**: `Unsuitable` (GT Score: `18.98`) → Predicted `Partially Suitable` (Score: `54.26`, Confidence: `0.822`)
- **Flags**: Missing Exp=`False`, Missing Edu=`True`, Keyword Stuffed=`False`
- **Root Cause**: Resume omitted explicit experience or education details in text; latent candidate suitability diverged from median-imputed expectation.
- **Measurable Improvement**: Predict explicit uncertainty intervals / flag incomplete profiles for targeted recruiter clarification rather than forcing high-confidence point classification.

#### Case 3: `RES_0052_JD_0016_2` (OOD Unseen Test — Quantitative Risk Analyst)
- **Actual vs Predicted**: `Partially Suitable` (GT Score: `60.36`) → Predicted `Unsuitable` (Score: `27.72`, Confidence: `0.988`)
- **Flags**: Missing Exp=`False`, Missing Edu=`False`, Keyword Stuffed=`False`
- **Root Cause**: Out-of-distribution domain with specialized unseen terminology reduced LSA/TF-IDF contextual alignment compared to in-distribution training roles.
- **Measurable Improvement**: Integrate lightweight local sentence-transformer embeddings (frozen bi-encoder) alongside dynamic section-aware skill extraction.

#### Case 4: `RES_0023_JD_0014_0` (In-Dist Test — Junior Data Scientist)
- **Actual vs Predicted**: `Unsuitable` (GT Score: `29.95`) → Predicted `Partially Suitable` (Score: `60.38`, Confidence: `0.828`)
- **Flags**: Missing Exp=`False`, Missing Edu=`False`, Keyword Stuffed=`False`
- **Root Cause**: Borderline decision near class boundary (GT score 29.9) where partial skill overlap conflicted with experience/domain adjustments.
- **Measurable Improvement**: Use ordinal classification loss (CORN/CORAL) or calibrated threshold tuning to penalize adjacent-class drift.

#### Case 5: `RES_0008_JD_0006_1` (OOD Unseen Test — Senior Robotics SLAM Engineer)
- **Actual vs Predicted**: `Unsuitable` (GT Score: `16.24`) → Predicted `Partially Suitable` (Score: `45.0`, Confidence: `0.512`)
- **Flags**: Missing Exp=`True`, Missing Edu=`False`, Keyword Stuffed=`False`
- **Root Cause**: Resume omitted explicit experience or education details in text; latent candidate suitability diverged from median-imputed expectation.
- **Measurable Improvement**: Predict explicit uncertainty intervals / flag incomplete profiles for targeted recruiter clarification rather than forcing high-confidence point classification.

#### Case 6: `RES_0154_JD_0042_2` (In-Dist Test — Junior Frontend Engineer)
- **Actual vs Predicted**: `Unsuitable` (GT Score: `29.53`) → Predicted `Partially Suitable` (Score: `58.26`, Confidence: `0.718`)
- **Flags**: Missing Exp=`False`, Missing Edu=`False`, Keyword Stuffed=`False`
- **Root Cause**: Borderline decision near class boundary (GT score 29.5) where partial skill overlap conflicted with experience/domain adjustments.
- **Measurable Improvement**: Use ordinal classification loss (CORN/CORAL) or calibrated threshold tuning to penalize adjacent-class drift.

#### Case 7: `RES_0016_JD_0001_0` (OOD Unseen Test — Senior Robotics SLAM Engineer)
- **Actual vs Predicted**: `Unsuitable` (GT Score: `29.7`) → Predicted `Partially Suitable` (Score: `58.14`, Confidence: `0.708`)
- **Flags**: Missing Exp=`False`, Missing Edu=`True`, Keyword Stuffed=`False`
- **Root Cause**: Resume omitted explicit experience or education details in text; latent candidate suitability diverged from median-imputed expectation.
- **Measurable Improvement**: Predict explicit uncertainty intervals / flag incomplete profiles for targeted recruiter clarification rather than forcing high-confidence point classification.

## Measurable Improvement Roadmap
1. **Local Dense Semantic Embeddings**: Augment TF-IDF/LSA with a frozen local bi-encoder (`all-MiniLM-L6-v2`) to further lift OOD Macro-F1 on unseen job taxonomies.
2. **Experience-Scoped Skill Verification**: Parse skill mentions per work-history block to measure years per skill and curb borderline keyword-stuffing errors.
3. **Ordinal Calibration & Abstention Band**: Introduce conformal prediction sets / borderline review flags for predictions within ±3 points of thresholds (45 and 75) or with ≥2 missing resume fields.
