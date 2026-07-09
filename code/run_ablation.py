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
from src.model_runtime import (
    CandidateResult,
    fit_fixed_hqnet,
    fit_fusion_tq_hqnet,
    fit_fusion_with_candidates,
    fit_selected_tq_hqnet,
    search_tq_hqnet,
    select_top_candidates,
)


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
        "final_iters": 10,
        "top_k": 3,
        "expert_restarts": 2,
    },
    {
        "loader": load_phishing,
        "sample_size": 300,
        "latent_dim": 8,
        "search_qubits": [2, 3, 4],
        "feature_reps_list": [1, 2],
        "ansatz_reps_list": [1, 2],
        "search_iters": 5,
        "final_iters": 10,
        "top_k": 3,
        "expert_restarts": 2,
    },
    {
        "loader": load_finance,
        "sample_size": 420,
        "latent_dim": 8,
        "search_qubits": [3, 4],
        "feature_reps_list": [1],
        "ansatz_reps_list": [1, 2],
        "search_iters": 4,
        "final_iters": 8,
        "top_k": 2,
        "expert_restarts": 1,
    },
    {
        "loader": load_arxiv_ai_vs_ne,
        "sample_size": 300,
        "latent_dim": 6,
        "search_qubits": [4],
        "feature_reps_list": [1],
        "ansatz_reps_list": [1],
        "search_iters": 3,
        "final_iters": 6,
        "top_k": 1,
        "expert_restarts": 1,
    },
]


def make_fixed_candidate(num_qubits: int, feature_reps: int, ansatz_reps: int) -> CandidateResult:
    return CandidateResult(
        num_qubits=num_qubits,
        feature_reps=feature_reps,
        ansatz_reps=ansatz_reps,
        complexity=num_qubits * (feature_reps + ansatz_reps),
        val_accuracy=0.0,
        val_balanced_accuracy=0.0,
        val_f1=0.0,
        val_auc=0.0,
        loss_drop=0.0,
        loss_std=0.0,
        losses=[],
    )


def run_ablation(seed: int = 7) -> None:
    rows: list[dict] = []
    meta: dict[str, dict] = {}

    for spec in DATASETS:
        bundle = spec["loader"]()
        ds = prepare_dataset(bundle, sample_size=spec["sample_size"], latent_dim=spec["latent_dim"], seed=seed)

        fixed_metrics, _ = fit_fixed_hqnet(
            ds.X_train,
            ds.y_train,
            ds.X_test,
            ds.y_test,
            num_qubits=4,
            feature_reps=2 if ds.name != "ArxivAIvsNE" else 1,
            ansatz_reps=2 if ds.name not in ("ArxivAIvsNE",) else 1,
            maxiter=spec["final_iters"],
        )
        rows.append({"dataset": ds.name, "variant": "A0-FixedSingle", **fixed_metrics})

        selected, adaptive_single_metrics, search_results, _ = fit_selected_tq_hqnet(
            ds.X_train,
            ds.y_train,
            ds.X_val,
            ds.y_val,
            ds.X_test,
            ds.y_test,
            search_qubits=spec["search_qubits"],
            feature_reps_list=spec["feature_reps_list"],
            ansatz_reps_list=spec["ansatz_reps_list"],
            search_iters=spec["search_iters"],
            final_iters=spec["final_iters"],
            search_restarts=1,
            final_restarts=1,
        )
        rows.append({"dataset": ds.name, "variant": "A1-AdaptiveSingle", **adaptive_single_metrics})

        fixed_bank = [
            make_fixed_candidate(
                4,
                1 if ds.name == "ArxivAIvsNE" else 2,
                1 if ds.name == "ArxivAIvsNE" else 2,
            )
        ]
        _, fixed_fusion_metrics, _ = fit_fusion_with_candidates(
            ds.X_train,
            ds.y_train,
            ds.X_val,
            ds.y_val,
            ds.X_test,
            ds.y_test,
            candidates=fixed_bank,
            final_iters=spec["final_iters"],
            expert_restarts=1,
            seed=seed,
        )
        rows.append({"dataset": ds.name, "variant": "A2-FixedFusion", **fixed_fusion_metrics})

        _, full_fusion_metrics, search_results, _ = fit_fusion_tq_hqnet(
            ds.X_train,
            ds.y_train,
            ds.X_val,
            ds.y_val,
            ds.X_test,
            ds.y_test,
            search_qubits=spec["search_qubits"],
            feature_reps_list=spec["feature_reps_list"],
            ansatz_reps_list=spec["ansatz_reps_list"],
            search_iters=spec["search_iters"],
            final_iters=spec["final_iters"],
            search_restarts=1,
            expert_restarts=spec["expert_restarts"],
            top_k=spec["top_k"],
            seed=seed,
        )
        rows.append({"dataset": ds.name, "variant": "A3-AdaptiveFusion", **full_fusion_metrics})

        meta[ds.name] = {
            "search_space_size": len(search_results),
            "top_k": spec["top_k"],
            "selected_single": {
                "num_qubits": selected.num_qubits,
                "feature_reps": selected.feature_reps,
                "ansatz_reps": selected.ansatz_reps,
            },
        }

    ablation = pd.DataFrame(rows)
    ablation.to_csv(RESULTS_DIR / "ablation_metrics.csv", index=False)
    with open(RESULTS_DIR / "ablation_meta.json", "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)


if __name__ == "__main__":
    run_ablation()
