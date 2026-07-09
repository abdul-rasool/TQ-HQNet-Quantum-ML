from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="talk")


def load_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(RESULTS_DIR / "study_summary.csv")
    search = pd.read_csv(RESULTS_DIR / "study_search.csv")
    return summary, search


def plot_accuracy_bars(summary: pd.DataFrame) -> None:
    order = ["LogReg", "RBF-SVM", "MLP", "Fixed-HQNet", "TQ-HQNet"]
    plt.figure(figsize=(14, 6))
    plot_df = summary.copy()
    plot_df["model"] = pd.Categorical(plot_df["model"], categories=order, ordered=True)
    sns.barplot(
        data=plot_df.sort_values("model"),
        x="dataset",
        y="accuracy_mean",
        hue="model",
        palette="Set2",
    )
    plt.ylabel("Mean Accuracy")
    plt.xlabel("")
    plt.ylim(0.35, 1.0)
    plt.legend(title="")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "accuracy_bars.png", dpi=300)
    plt.close()


def plot_trainability_tradeoff(summary: pd.DataFrame) -> None:
    plot_df = summary[summary["model"].isin(["Fixed-HQNet", "TQ-HQNet"])].copy()
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=plot_df,
        x="num_qubits_mean",
        y="balanced_accuracy_mean",
        size="loss_drop_mean",
        hue="model",
        style="dataset",
        sizes=(150, 600),
        palette={"Fixed-HQNet": "#c44e52", "TQ-HQNet": "#4c72b0"},
    )
    plt.xlabel("Average Number of Qubits")
    plt.ylabel("Mean Balanced Accuracy")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "trainability_tradeoff.png", dpi=300)
    plt.close()


def plot_search_heatmap(search: pd.DataFrame) -> None:
    tq = (
        search.groupby(["dataset", "num_qubits", "feature_reps", "ansatz_reps"], as_index=False)[
            "val_balanced_accuracy"
        ]
        .mean()
    )
    tq["config"] = tq.apply(
        lambda r: f"q{int(r['num_qubits'])}-f{int(r['feature_reps'])}-a{int(r['ansatz_reps'])}",
        axis=1,
    )
    pivot = tq.pivot(index="dataset", columns="config", values="val_balanced_accuracy")
    plt.figure(figsize=(12, 4.8))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlGnBu", cbar_kws={"label": "Val. Balanced Accuracy"})
    plt.xlabel("Candidate TQ-HQNet Configuration")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "search_heatmap.png", dpi=300)
    plt.close()


def main() -> None:
    summary, search = load_results()
    plot_accuracy_bars(summary)
    plot_trainability_tradeoff(summary)
    plot_search_heatmap(search)


if __name__ == "__main__":
    main()
