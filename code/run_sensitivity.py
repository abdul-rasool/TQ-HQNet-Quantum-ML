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
from src.model_runtime import fit_fusion_with_candidates, search_tq_hqnet, select_top_candidates


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("Parkinsons", load_parkinsons, 180, 8),
    ("PhishingWebsites", load_phishing, 300, 8),
    ("AAPLDirection", load_finance, 420, 8),
    ("ArxivAIvsNE", load_arxiv_ai_vs_ne, 300, 6),
]


def dataset_params(name: str) -> dict:
    if name == "Parkinsons":
        return dict(search_qubits=[2, 3, 4], feature_reps_list=[1, 2], ansatz_reps_list=[1, 2], search_iters=5, final_iters=10)
    if name == "PhishingWebsites":
        return dict(search_qubits=[2, 3, 4], feature_reps_list=[1, 2], ansatz_reps_list=[1, 2], search_iters=5, final_iters=10)
    if name == "AAPLDirection":
        return dict(search_qubits=[3, 4], feature_reps_list=[1], ansatz_reps_list=[1, 2], search_iters=4, final_iters=8)
    return dict(search_qubits=[4], feature_reps_list=[1], ansatz_reps_list=[1], search_iters=3, final_iters=6)


def run_sensitivity(seed: int = 7) -> None:
    rows: list[dict] = []
    for name, loader, sample_size, latent_dim in DATASETS:
        ds = prepare_dataset(loader(), sample_size=sample_size, latent_dim=latent_dim, seed=seed)
        base = dataset_params(name)
        _, search_results = search_tq_hqnet(
            ds.X_train,
            ds.y_train,
            ds.X_val,
            ds.y_val,
            search_qubits=base["search_qubits"],
            feature_reps_list=base["feature_reps_list"],
            ansatz_reps_list=base["ansatz_reps_list"],
            search_iters=base["search_iters"],
            restarts=1,
        )
        max_top_k = 3 if name != "ArxivAIvsNE" else 1
        ranked_candidates = select_top_candidates(search_results, top_k=max_top_k)
        for top_k in ([1, 2, 3] if name != "ArxivAIvsNE" else [1]):
            for expert_restarts in [1, 2]:
                _, metrics, _ = fit_fusion_with_candidates(
                    ds.X_train,
                    ds.y_train,
                    ds.X_val,
                    ds.y_val,
                    ds.X_test,
                    ds.y_test,
                    candidates=ranked_candidates[:top_k],
                    final_iters=base["final_iters"],
                    expert_restarts=expert_restarts,
                    seed=seed,
                )
                rows.append(
                    {
                        "dataset": name,
                        "top_k": top_k,
                        "expert_restarts": expert_restarts,
                        **metrics,
                    }
                )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "sensitivity_metrics.csv", index=False)


if __name__ == "__main__":
    run_sensitivity()
