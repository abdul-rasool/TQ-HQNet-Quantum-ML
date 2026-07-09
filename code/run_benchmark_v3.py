from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.data_release import load_all_datasets, prepare_dataset
from src.model_runtime import fit_fixed_hqnet, fit_selected_tq_hqnet, run_classical_baselines


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_benchmark(
    sample_size: int = 360,
    latent_dim: int = 8,
    seed: int = 7,
    search_iters: int = 10,
    final_iters: int = 24,
) -> None:
    summary_rows: list[dict] = []
    search_rows: list[dict] = []
    selected_configs: dict[str, dict] = {}

    datasets = [prepare_dataset(bundle, latent_dim=latent_dim, sample_size=sample_size, seed=seed) for bundle in load_all_datasets()]

    for ds in datasets:
        classical_rows = run_classical_baselines(ds.X_train, ds.y_train, ds.X_test, ds.y_test, seed=seed)
        for row in classical_rows:
            summary_rows.append({"dataset": ds.name, **row})

        fixed_qubits = min(4, ds.X_train.shape[1])
        fixed_metrics, fixed_losses = fit_fixed_hqnet(
            ds.X_train,
            ds.y_train,
            ds.X_test,
            ds.y_test,
            num_qubits=fixed_qubits,
            feature_reps=2,
            ansatz_reps=2,
            maxiter=final_iters,
        )
        summary_rows.append(
            {
                "dataset": ds.name,
                "model": "Fixed-HQNet",
                "accuracy": fixed_metrics["accuracy"],
                "balanced_accuracy": fixed_metrics["balanced_accuracy"],
                "f1": fixed_metrics["f1"],
                "auc": fixed_metrics["auc"],
                "search_qubits": fixed_qubits,
                "feature_reps": 2,
                "ansatz_reps": 2,
                "loss_drop": fixed_losses[0] - fixed_losses[-1] if len(fixed_losses) >= 2 else 0.0,
            }
        )

        selected, tq_metrics, search_results, tq_losses = fit_selected_tq_hqnet(
            ds.X_train,
            ds.y_train,
            ds.X_val,
            ds.y_val,
            ds.X_test,
            ds.y_test,
            search_qubits=sorted({2, 3, fixed_qubits}),
            feature_reps_list=[1, 2],
            ansatz_reps_list=[1, 2],
            search_iters=search_iters,
            final_iters=final_iters,
        )
        selected_configs[ds.name] = asdict(selected)
        summary_rows.append(
            {
                "dataset": ds.name,
                "model": "TQ-HQNet",
                "accuracy": tq_metrics["accuracy"],
                "balanced_accuracy": tq_metrics["balanced_accuracy"],
                "f1": tq_metrics["f1"],
                "auc": tq_metrics["auc"],
                "search_qubits": selected.num_qubits,
                "feature_reps": selected.feature_reps,
                "ansatz_reps": selected.ansatz_reps,
                "loss_drop": tq_losses[0] - tq_losses[-1] if len(tq_losses) >= 2 else 0.0,
            }
        )

        for candidate in search_results:
            search_rows.append({"dataset": ds.name, **asdict(candidate)})

    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "metrics.csv", index=False)
    pd.DataFrame(search_rows).to_csv(RESULTS_DIR / "search_results.csv", index=False)
    with open(RESULTS_DIR / "selected_configs.json", "w", encoding="utf-8") as fp:
        json.dump(selected_configs, fp, indent=2)


if __name__ == "__main__":
    run_benchmark()
