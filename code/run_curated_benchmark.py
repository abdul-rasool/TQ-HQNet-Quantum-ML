from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data_release import (
    load_arxiv_ai_vs_ne,
    load_finance,
    load_parkinsons,
    load_phishing,
    prepare_dataset,
)
from src.model_runtime import fit_fixed_hqnet, fit_fusion_tq_hqnet, run_classical_baselines


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    {
        "loader": load_parkinsons,
        "sample_size": 180,
        "latent_dim": 8,
        "fixed": {"num_qubits": 4, "feature_reps": 2, "ansatz_reps": 2, "maxiter": 12},
        "fusion": {
            "search_qubits": [2, 3, 4],
            "feature_reps_list": [1, 2],
            "ansatz_reps_list": [1, 2],
            "search_iters": 5,
            "final_iters": 10,
            "search_restarts": 2,
            "expert_restarts": 2,
            "top_k": 3,
        },
    },
    {
        "loader": load_phishing,
        "sample_size": 300,
        "latent_dim": 8,
        "fixed": {"num_qubits": 4, "feature_reps": 2, "ansatz_reps": 2, "maxiter": 12},
        "fusion": {
            "search_qubits": [2, 3, 4],
            "feature_reps_list": [1, 2],
            "ansatz_reps_list": [1, 2],
            "search_iters": 5,
            "final_iters": 10,
            "search_restarts": 2,
            "expert_restarts": 2,
            "top_k": 3,
        },
    },
    {
        "loader": load_finance,
        "sample_size": 420,
        "latent_dim": 8,
        "fixed": {"num_qubits": 4, "feature_reps": 2, "ansatz_reps": 2, "maxiter": 10},
        "fusion": {
            "search_qubits": [3, 4],
            "feature_reps_list": [1],
            "ansatz_reps_list": [1, 2],
            "search_iters": 4,
            "final_iters": 8,
            "search_restarts": 1,
            "expert_restarts": 1,
            "top_k": 2,
        },
    },
    {
        "loader": load_arxiv_ai_vs_ne,
        "sample_size": 300,
        "latent_dim": 6,
        "fixed": {"num_qubits": 4, "feature_reps": 1, "ansatz_reps": 1, "maxiter": 8},
        "fusion": {
            "search_qubits": [4],
            "feature_reps_list": [1],
            "ansatz_reps_list": [1],
            "search_iters": 3,
            "final_iters": 6,
            "search_restarts": 1,
            "expert_restarts": 1,
            "top_k": 1,
        },
    },
]


def run_curated(seed: int = 7) -> None:
    rows: list[dict] = []
    configs: dict[str, dict] = {}

    for spec in DATASETS:
        bundle = spec["loader"]()
        ds = prepare_dataset(bundle, sample_size=spec["sample_size"], latent_dim=spec["latent_dim"], seed=seed)

        for row in run_classical_baselines(ds.X_train, ds.y_train, ds.X_test, ds.y_test, seed=seed):
            rows.append({"dataset": ds.name, "seed": seed, **row})

        fixed_metrics, _ = fit_fixed_hqnet(
            ds.X_train,
            ds.y_train,
            ds.X_test,
            ds.y_test,
            **spec["fixed"],
        )
        rows.append({"dataset": ds.name, "seed": seed, "model": "Fixed-HQNet", **fixed_metrics})

        top_candidates, fusion_metrics, search_results, _ = fit_fusion_tq_hqnet(
            ds.X_train,
            ds.y_train,
            ds.X_val,
            ds.y_val,
            ds.X_test,
            ds.y_test,
            seed=seed,
            **spec["fusion"],
        )
        rows.append({"dataset": ds.name, "seed": seed, "model": "TQ-HQNet-Fusion", **fusion_metrics})
        configs[ds.name] = {
            "top_candidates": [
                {
                    "num_qubits": c.num_qubits,
                    "feature_reps": c.feature_reps,
                    "ansatz_reps": c.ansatz_reps,
                    "val_balanced_accuracy": c.val_balanced_accuracy,
                }
                for c in top_candidates
            ],
            "search_space_size": len(search_results),
        }

    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS_DIR / "curated_metrics.csv", index=False)
    with open(RESULTS_DIR / "curated_configs.json", "w", encoding="utf-8") as fp:
        json.dump(configs, fp, indent=2)


if __name__ == "__main__":
    run_curated()
