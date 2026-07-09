from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_release import (
    load_arxiv_ai_vs_ne,
    load_finance,
    load_parkinsons,
    load_phishing,
    prepare_dataset,
)
from src.model_runtime import search_tq_hqnet, select_top_candidates


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    {
        "loader": load_parkinsons,
        "sample_size": 180,
        "latent_dim": 8,
        "search_qubits": [2, 3, 4],
        "feature_reps_list": [1, 2],
        "ansatz_reps_list": [1, 2],
        "search_iters": 5,
        "search_restarts": 2,
        "top_k": 3,
    },
    {
        "loader": load_phishing,
        "sample_size": 300,
        "latent_dim": 8,
        "search_qubits": [2, 3, 4],
        "feature_reps_list": [1, 2],
        "ansatz_reps_list": [1, 2],
        "search_iters": 5,
        "search_restarts": 2,
        "top_k": 3,
    },
    {
        "loader": load_finance,
        "sample_size": 420,
        "latent_dim": 8,
        "search_qubits": [3, 4],
        "feature_reps_list": [1],
        "ansatz_reps_list": [1, 2],
        "search_iters": 4,
        "search_restarts": 1,
        "top_k": 2,
    },
    {
        "loader": load_arxiv_ai_vs_ne,
        "sample_size": 300,
        "latent_dim": 6,
        "search_qubits": [4],
        "feature_reps_list": [1],
        "ansatz_reps_list": [1],
        "search_iters": 3,
        "search_restarts": 1,
        "top_k": 1,
    },
]


def normalized_trainability(loss_drop: float, loss_std: float, complexity: int) -> float:
    return (loss_drop / max(complexity, 1)) - 0.5 * loss_std


def run_search_analysis(seed: int = 7) -> None:
    rows: list[dict] = []

    for spec in DATASETS:
        bundle = spec["loader"]()
        ds = prepare_dataset(
            bundle,
            sample_size=spec["sample_size"],
            latent_dim=spec["latent_dim"],
            seed=seed,
        )
        selected, candidates = search_tq_hqnet(
            ds.X_train,
            ds.y_train,
            ds.X_val,
            ds.y_val,
            search_qubits=spec["search_qubits"],
            feature_reps_list=spec["feature_reps_list"],
            ansatz_reps_list=spec["ansatz_reps_list"],
            search_iters=spec["search_iters"],
            restarts=spec["search_restarts"],
        )
        top_candidates = select_top_candidates(candidates, top_k=spec["top_k"])
        top_signatures = {
            (candidate.num_qubits, candidate.feature_reps, candidate.ansatz_reps): rank + 1
            for rank, candidate in enumerate(top_candidates)
        }
        selected_signature = (
            selected.num_qubits,
            selected.feature_reps,
            selected.ansatz_reps,
        )
        best_val_ba = max(candidate.val_balanced_accuracy for candidate in candidates)

        for candidate in candidates:
            signature = (
                candidate.num_qubits,
                candidate.feature_reps,
                candidate.ansatz_reps,
            )
            rows.append(
                {
                    "dataset": ds.name,
                    "num_qubits": candidate.num_qubits,
                    "feature_reps": candidate.feature_reps,
                    "ansatz_reps": candidate.ansatz_reps,
                    "complexity": candidate.complexity,
                    "val_accuracy": candidate.val_accuracy,
                    "val_balanced_accuracy": candidate.val_balanced_accuracy,
                    "val_f1": candidate.val_f1,
                    "val_auc": candidate.val_auc,
                    "loss_drop": candidate.loss_drop,
                    "loss_std": candidate.loss_std,
                    "trainability_index": normalized_trainability(
                        candidate.loss_drop,
                        candidate.loss_std,
                        candidate.complexity,
                    ),
                    "efficiency_score": candidate.val_balanced_accuracy / candidate.num_qubits,
                    "relative_to_best": best_val_ba - candidate.val_balanced_accuracy,
                    "is_selected": int(signature == selected_signature),
                    "selected_rank": top_signatures.get(signature, 0),
                }
            )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "search_analysis.csv", index=False)


if __name__ == "__main__":
    run_search_analysis()
