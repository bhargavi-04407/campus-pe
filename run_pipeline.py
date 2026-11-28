"""Single-command reproducible runner for the full CampusPe ML pipeline."""

from __future__ import annotations

from src.data_generation import generate_datasets
from src.eda import run_eda
from src.evaluate import run_evaluation
from src.train import run_training


def main() -> None:
    print("[1/4] Generating datasets & running data quality audit...", flush=True)
    ds_paths = generate_datasets()
    print(f"      Clean dataset: {ds_paths['clean']}", flush=True)

    print("[2/4] Running Exploratory Data Analysis & generating visualizations...", flush=True)
    eda_summary = run_eda()
    print(f"      Clean rows analyzed: {eda_summary['dataset_summary']['clean_rows']}", flush=True)

    print("[3/4] Training & benchmarking ML models with 5-fold StratifiedGroupKFold...", flush=True)
    train_log = run_training()
    print(f"      Selected model: {train_log['selected_model']}", flush=True)

    print("[4/4] Running multi-metric evaluation, OOD tests, and error analysis...", flush=True)
    eval_summary = run_evaluation()
    best = eval_summary["best_model"]
    print(
        f"      Done! {best} -> Test Macro-F1={eval_summary['model_benchmarks'][best]['test_in_dist']['f1_macro']}, "
        f"OOD Macro-F1={eval_summary['model_benchmarks'][best]['test_ood']['f1_macro']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
