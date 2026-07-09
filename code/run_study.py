from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_release import load_all_datasets, prepare_dataset
from src.model_runtime import fit_fixed_hqnet, fit_selected_tq_hqnet, run_classical_baselines


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_CAPS = {
    "EEGEyeState": 360,
    "PhishingWebsites": 360,
    "AAPLDirection": 420,
    "PubMedQA": 420,
}


def run_single_seed(seed: int, latent_dim: int, search_iters: int, final_iters: int) -> tuple[list[dict], list[dict]]:
    metric_rows: list[dict] = []
    search_rows: list[dict] = []

    for bundle in load_all_datasets():
        ds = prepare_dataset(
            bundle,
            latent_dim=latent_dim,
            sample_size=SAMPLE_CAPS[bundle.name],
            seed=seed,
        )

        for row in run_classical_baselines(ds.X_train, ds.y_train, ds.X_test, ds.y_test, seed=seed):
            metric_rows.append({"seed": seed, "dataset": ds.name, **row})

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
        metric_rows.append(
            {
                "seed": seed,
                "dataset": ds.name,
                "model": "Fixed-HQNet",
                **fixed_metrics,
                "num_qubits": fixed_qubits,
                "feature_reps": 2,
                "ansatz_reps": 2,
                "loss_drop": fixed_losses[0] - fixed_losses[-1] if len(fixed_losses) >= 2 else 0.0,
                "loss_std": float(np.std(fixed_losses)) if fixed_losses else 0.0,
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
        metric_rows.append(
            {
                "seed": seed,
                "dataset": ds.name,
                "model": "TQ-HQNet",
                **tq_metrics,
                "num_qubits": selected.num_qubits,
                "feature_reps": selected.feature_reps,
                "ansatz_reps": selected.ansatz_reps,
                "loss_drop": tq_losses[0] - tq_losses[-1] if len(tq_losses) >= 2 else 0.0,
                "loss_std": float(np.std(tq_losses)) if tq_losses else 0.0,
            }
        )

        for candidate in search_results:
            search_rows.append(
                {
                    "seed": seed,
                    "dataset": ds.name,
                    **asdict(candidate),
                }
            )

    return metric_rows, search_rows


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = ["accuracy", "balanced_accuracy", "f1", "auc", "loss_drop", "loss_std", "num_qubits"]
    summary = metrics.groupby(["dataset", "model"])[numeric_cols].agg(["mean", "std"]).reset_index()
    flat_cols = []
    for col in summary.columns.to_flat_index():
        if isinstance(col, str):
            flat_cols.append(col)
        elif col[1] == "":
            flat_cols.append(col[0])
        else:
            flat_cols.append(f"{col[0]}_{col[1]}")
    summary.columns = flat_cols
    return summary


def run_study(
    seeds: list[int] | None = None,
    latent_dim: int = 8,
    search_iters: int = 8,
    final_iters: int = 16,
) -> None:
    seeds = seeds or [7, 11, 19]
    metric_rows: list[dict] = []
    search_rows: list[dict] = []
    for seed in seeds:
        seed_metrics, seed_search = run_single_seed(
            seed=seed,
            latent_dim=latent_dim,
            search_iters=search_iters,
            final_iters=final_iters,
        )
        metric_rows.extend(seed_metrics)
        search_rows.extend(seed_search)

    metrics = pd.DataFrame(metric_rows)
    search = pd.DataFrame(search_rows)

    metrics.to_csv(RESULTS_DIR / "study_metrics.csv", index=False)
    search.to_csv(RESULTS_DIR / "study_search.csv", index=False)
    summary = summarize_metrics(metrics)
    summary.to_csv(RESULTS_DIR / "study_summary.csv", index=False)

    meta = {
        "seeds": seeds,
        "latent_dim": latent_dim,
        "search_iters": search_iters,
        "final_iters": final_iters,
        "sample_caps": SAMPLE_CAPS,
    }
    with open(RESULTS_DIR / "study_meta.json", "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)


if __name__ == "__main__":
    run_study()
