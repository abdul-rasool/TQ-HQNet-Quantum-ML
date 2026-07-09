from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
PAPER_FIGS = ROOT / "paper" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
PAPER_FIGS.mkdir(parents=True, exist_ok=True)

BG = "#ffffff"
INK = "#162033"
MUTED = "#5a657a"
GRID = "#d8dbe2"
ACCENT_GREEN = "#55a868"
ACCENT_CORAL = "#e17c5b"
ACCENT_GOLD = "#c9a33a"
ACCENT_BLUE = "#4c72b0"
ACCENT_VIOLET = "#8172b2"
ACCENT_TEAL = "#2f7f87"
ACCENT_ROSE = "#c44e52"

MODEL_COLORS = {
    "Fixed-HQNet": ACCENT_CORAL,
    "TQ-HQNet-Fusion": ACCENT_BLUE,
    "Best Classical": ACCENT_GOLD,
}
DATASET_COLORS = {
    "Parkinsons": "#4c72b0",
    "PhishingWebsites": "#55a868",
    "AAPLDirection": "#c44e52",
    "ArxivAIvsNE": "#8172b2",
}
VARIANT_LABELS = {
    "A0-FixedSingle": "A0",
    "A1-AdaptiveSingle": "A1",
    "A2-FixedFusion": "A2",
    "A3-AdaptiveFusion": "A3",
}
DATASET_MARKERS = {
    "Parkinsons": "o",
    "PhishingWebsites": "s",
    "AAPLDirection": "D",
    "ArxivAIvsNE": "^",
}
DATASET_SHORT = {
    "Parkinsons": "PD",
    "PhishingWebsites": "PHI",
    "AAPLDirection": "FIN",
    "ArxivAIvsNE": "SCI",
}

sns.set_theme(style="whitegrid")
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.facecolor": BG,
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "grid.color": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 16,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
    }
)


def save_figure(fig: plt.Figure, stem: Path, dpi: int = 300) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def add_round_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    title: str,
    lines: list[str],
    title_color: str = INK,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        linewidth=1.5,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(x + 0.02 * w, y + h - 0.18 * h, title, fontsize=14, fontweight="bold", color=title_color)
    for idx, line in enumerate(lines):
        ax.text(
            x + 0.03 * w,
            y + h - (0.36 + idx * 0.17) * h,
            line,
            fontsize=10.5,
            color=MUTED,
            va="center",
        )


def add_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = INK) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=16,
        linewidth=1.8,
        color=color,
        connectionstyle="arc3,rad=0.0",
    )
    ax.add_patch(arrow)


def draw_circuit(ax: plt.Axes, x: float, y: float, w: float, h: float, label: str, color: str) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.2,
        edgecolor=color,
        facecolor="#ffffff",
    )
    ax.add_patch(box)
    ax.text(x + 0.04 * w, y + 0.80 * h, label, fontsize=11.5, fontweight="bold", color=INK)
    line_y = [y + 0.58 * h, y + 0.41 * h, y + 0.24 * h]
    gate_x = [x + 0.22 * w, x + 0.43 * w, x + 0.66 * w]
    for ly in line_y:
        ax.plot([x + 0.09 * w, x + 0.90 * w], [ly, ly], color="#607089", linewidth=1.2)
    gates = [("Ry", gate_x[0]), ("Rz", gate_x[1]), ("CX", gate_x[2])]
    for gate, gx in gates:
        rect = FancyBboxPatch(
            (gx - 0.05 * w, y + 0.15 * h),
            0.1 * w,
            0.55 * h,
            boxstyle="round,pad=0.004,rounding_size=0.01",
            linewidth=0.8,
            edgecolor="#a8b1c3",
            facecolor="#eef2fb",
        )
        ax.add_patch(rect)
        ax.text(gx, y + 0.43 * h, gate, ha="center", va="center", fontsize=9, color=INK)
    ax.text(x + 0.06 * w, y + 0.06 * h, "p_i(y|x)", fontsize=10, color=MUTED)


def plot_architecture() -> None:
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.02,
        0.965,
        "TQ-HQNet-Fusion Architecture",
        fontsize=23,
        fontweight="bold",
        color=INK,
        va="top",
    )
    ax.text(
        0.02,
        0.925,
        "Adaptive latent routing, trainability-aware circuit search, and multi-expert hybrid fusion under strict qubit budgets",
        fontsize=11.5,
        color=MUTED,
        va="top",
    )

    add_round_box(
        ax,
        0.03,
        0.54,
        0.18,
        0.30,
        "#eef6ff",
        "#bed3f5",
        "Heterogeneous Inputs",
        ["Med: neurological voice biomarkers", "Sec: phishing security descriptors", "Fin: financial price indicators", "Sci: scientific abstract embeddings"],
    )

    add_round_box(
        ax,
        0.26,
        0.48,
        0.22,
        0.38,
        "#fff7e5",
        "#ead094",
        "Adaptive Classical Encoder",
        [
            "Domain-specific preprocessing",
            "Feature selection / TF-IDF + SVD",
            "Latent compression to k dimensions",
            "Min-max scaling for angle encoding",
        ],
    )

    latent_strip = FancyBboxPatch(
        (0.30, 0.53),
        0.14,
        0.06,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        linewidth=1.0,
        edgecolor="#d0b165",
        facecolor="#ffffff",
    )
    ax.add_patch(latent_strip)
    ax.text(0.37, 0.56, "latent vector z = [z1, ..., zk]", ha="center", va="center", fontsize=10.5)

    add_round_box(
        ax,
        0.52,
        0.48,
        0.20,
        0.38,
        "#e9f6f6",
        "#97c8cc",
        "Trainability-Aware Search",
        ["Search over q, r_f, and r_a", "Rank by val BA, val AUC, and dL/comp", "Penalize unstable optimization traces"],
    )

    score_box = FancyBboxPatch(
        (0.545, 0.53),
        0.15,
        0.07,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        linewidth=1.0,
        edgecolor="#7db2b7",
        facecolor="#ffffff",
    )
    ax.add_patch(score_box)
    ax.text(0.62, 0.565, "Score(c) = BA + AUC + dL/comp - sigma_L", ha="center", va="center", fontsize=9.2)

    bank = FancyBboxPatch(
        (0.75, 0.42),
        0.20,
        0.44,
        boxstyle="round,pad=0.018,rounding_size=0.03",
        linewidth=1.5,
        edgecolor="#c2b3e5",
        facecolor="#f5f0ff",
    )
    ax.add_patch(bank)
    ax.text(0.85, 0.83, "Qubit-Efficient Expert Bank", ha="center", va="center", fontsize=14, fontweight="bold")
    draw_circuit(ax, 0.775, 0.68, 0.15, 0.11, "Expert 1: shallow 3-qubit VQC", ACCENT_BLUE)
    draw_circuit(ax, 0.775, 0.545, 0.15, 0.11, "Expert 2: alternate re-upload depth", ACCENT_GREEN)
    draw_circuit(ax, 0.775, 0.41, 0.15, 0.11, "Expert 3: alternate ansatz depth", ACCENT_VIOLET)

    add_round_box(
        ax,
        0.30,
        0.10,
        0.27,
        0.22,
        "#ffffff",
        "#d2d8e4",
        "Hybrid Fusion Head",
        [
            "Concatenate [z, p1, p2, p3, mean(p), std(p)]",
            "Balanced logistic head aggregates complementary expert signals",
            "Final prediction preserves stability of a classical decoder",
        ],
    )

    fusion_core = FancyBboxPatch(
        (0.60, 0.12),
        0.12,
        0.16,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        linewidth=1.2,
        edgecolor="#8aa3c5",
        facecolor="#eef3ff",
    )
    ax.add_patch(fusion_core)
    for idx, width in enumerate([0.045, 0.065, 0.085]):
        ax.add_patch(
            Rectangle(
                (0.615, 0.145 + idx * 0.03),
                width,
                0.02,
                facecolor="#6f8fc1",
                edgecolor="none",
                alpha=0.82,
            )
        )
    ax.text(0.66, 0.24, "Fusion", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(0.66, 0.205, "head", ha="center", va="center", fontsize=11, fontweight="bold")

    pred = FancyBboxPatch(
        (0.79, 0.12),
        0.13,
        0.16,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        linewidth=1.2,
        edgecolor="#9ab984",
        facecolor="#eef8e7",
    )
    ax.add_patch(pred)
    ax.text(0.855, 0.22, "Output Layer", ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.text(0.855, 0.18, "P(y=1 | x)", ha="center", va="center", fontsize=12)
    ax.text(0.855, 0.145, "Balanced decision threshold", ha="center", va="center", fontsize=9.5, color=MUTED)

    ribbon = FancyBboxPatch(
        (0.03, 0.02),
        0.92,
        0.05,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=0,
        facecolor="#202a3b",
    )
    ax.add_patch(ribbon)
    ax.text(
        0.49,
        0.045,
        "Core claim: adaptive compression makes shallow circuits viable, trainability-aware search avoids brittle architectures, and expert fusion stabilizes cross-domain quantum learning.",
        ha="center",
        va="center",
        fontsize=9.5,
        color="white",
    )

    add_arrow(ax, (0.21, 0.69), (0.26, 0.69))
    add_arrow(ax, (0.48, 0.69), (0.52, 0.69))
    add_arrow(ax, (0.72, 0.69), (0.75, 0.69))
    add_arrow(ax, (0.43, 0.48), (0.43, 0.32))
    add_arrow(ax, (0.85, 0.42), (0.64, 0.28))
    add_arrow(ax, (0.72, 0.20), (0.79, 0.20))

    save_figure(fig, PAPER_FIGS / "tq_hqnet_architecture")


def plot_main_benchmark() -> None:
    df = pd.read_csv(RESULTS / "best_verified_metrics.csv")
    fixed = (
        df[df["model"] == "Fixed-HQNet"][["dataset", "balanced_accuracy"]]
        .rename(columns={"balanced_accuracy": "fixed_ba"})
        .set_index("dataset")
    )
    fusion = (
        df[df["model"] == "TQ-HQNet-Fusion"][["dataset", "balanced_accuracy"]]
        .rename(columns={"balanced_accuracy": "fusion_ba"})
        .set_index("dataset")
    )
    classical = df[df["model"].isin(["LogReg", "RBF-SVM", "MLP"])]
    best_classical = (
        classical.groupby("dataset")["balanced_accuracy"].max().rename("best_classical_ba").to_frame()
    )
    plot_df = fixed.join(fusion).join(best_classical).reset_index()
    plot_df["gain"] = plot_df["fusion_ba"] - plot_df["fixed_ba"]
    plot_df = plot_df.sort_values("gain", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    y = np.arange(len(plot_df))

    for idx, row in plot_df.iterrows():
        color = DATASET_COLORS[row["dataset"]]
        ax.plot(
            [row["fixed_ba"], row["fusion_ba"]],
            [idx, idx],
            color=color,
            linewidth=4,
            alpha=0.8,
            solid_capstyle="round",
        )
        ax.scatter(row["fixed_ba"], idx, s=58, color=MODEL_COLORS["Fixed-HQNet"], edgecolor="white", linewidth=0.9, zorder=3)
        ax.scatter(row["fusion_ba"], idx, s=68, color=MODEL_COLORS["TQ-HQNet-Fusion"], edgecolor="white", linewidth=0.9, zorder=3)
        ax.scatter(row["best_classical_ba"], idx, s=82, color=MODEL_COLORS["Best Classical"], marker="D", edgecolor="white", linewidth=0.9, zorder=3)
        ax.text(
            row["fusion_ba"] + 0.008,
            idx + 0.10,
            f"+{row['gain']:.03f}",
            fontsize=6.8,
            color=color,
            fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["dataset"])
    ax.set_xlabel("Balanced Accuracy")
    ax.set_xlim(0.42, 1.00)
    ax.grid(axis="x", linestyle="--", linewidth=0.8)
    ax.grid(axis="y", visible=False)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=MODEL_COLORS["Fixed-HQNet"], markersize=5.8, label="Fixed-HQNet"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=MODEL_COLORS["TQ-HQNet-Fusion"], markersize=5.8, label="TQ-HQNet-Fusion"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=MODEL_COLORS["Best Classical"], markersize=5.4, label="Best classical baseline"),
    ]
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.39, 0.13),
        fontsize=6.6,
        handletextpad=0.35,
        borderpad=0.15,
        labelspacing=0.2,
    )

    save_figure(fig, FIGS / "figure_main_benchmark")


def plot_ablation() -> None:
    df = pd.read_csv(RESULTS / "ablation_metrics.csv")
    order = ["A0-FixedSingle", "A1-AdaptiveSingle", "A2-FixedFusion", "A3-AdaptiveFusion"]
    pivot = df.pivot(index="dataset", columns="variant", values="balanced_accuracy")[order]
    avg_ba = pivot.mean(axis=0)
    gain_from_a0 = avg_ba - avg_ba["A0-FixedSingle"]

    fig = plt.figure(figsize=(3.4, 4.25))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.15, 0.80], hspace=0.42)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0])

    sns.heatmap(
        pivot.rename(columns=VARIANT_LABELS),
        ax=ax0,
        annot=True,
        fmt=".3f",
        cmap=sns.color_palette("blend:#fff4d6,#3f78b5", as_cmap=True),
        linewidths=0.8,
        linecolor=BG,
        cbar_kws={"label": "Balanced accuracy"},
        vmin=0.33,
        vmax=0.93,
    )
    ax0.set_xlabel("Variant")
    ax0.set_ylabel("")
    ax0.text(-0.18, 1.04, "(a)", transform=ax0.transAxes, fontsize=9.5, fontweight="bold")

    gains = gain_from_a0.loc[order[1:]]
    labels = ["A1: +adaptive search", "A2: +fusion head", "A3: full model"]
    colors = [ACCENT_TEAL, ACCENT_BLUE, ACCENT_VIOLET]
    ax1.barh(labels, gains.values, color=colors, edgecolor="none")
    for idx, value in enumerate(gains.values):
        ax1.text(value + 0.004, idx, f"{value:.03f}", va="center", fontsize=7.5, fontweight="bold")
    ax1.axvline(0.0, color=GRID, linewidth=1.2)
    ax1.set_xlabel("Mean gain over A0")
    ax1.set_ylabel("")
    ax1.grid(axis="x", linestyle="--", linewidth=0.8)
    ax1.grid(axis="y", visible=False)
    ax1.text(-0.18, 1.05, "(b)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold")

    save_figure(fig, FIGS / "figure_ablation")


def plot_trainability_and_sensitivity() -> None:
    search_df = pd.read_csv(RESULTS / "search_analysis.csv")
    sens_df = pd.read_csv(RESULTS / "sensitivity_metrics.csv")

    fig = plt.figure(figsize=(9.0, 4.45), facecolor=BG)
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.10, 1.0], wspace=0.62)

    ax_scatter = fig.add_subplot(outer[0, 0])
    norm = Normalize(vmin=search_df["trainability_index"].min(), vmax=search_df["trainability_index"].max())
    cmap = sns.color_palette("crest", as_cmap=True)

    for dataset, group in search_df.groupby("dataset"):
        sizes = 280 * (group["efficiency_score"] / group["efficiency_score"].max()) + 70
        ax_scatter.scatter(
            group["complexity"],
            group["val_balanced_accuracy"],
            s=sizes,
            c=group["trainability_index"],
            cmap=cmap,
            norm=norm,
            marker=DATASET_MARKERS[dataset],
            alpha=0.88,
            edgecolor="white",
            linewidth=1.0,
            label=dataset,
        )
        selected = group[group["selected_rank"] > 0]
        ax_scatter.scatter(
            selected["complexity"],
            selected["val_balanced_accuracy"],
            s=selected["selected_rank"].rsub(5) * 62,
            facecolors="none",
            edgecolors=DATASET_COLORS[dataset],
            linewidth=1.5,
            zorder=4,
        )
        for _, row in selected.iterrows():
            ax_scatter.text(
                row["complexity"] + 0.15,
                row["val_balanced_accuracy"] + 0.01,
                f"{DATASET_SHORT[dataset]} q={int(row['num_qubits'])}",
                fontsize=6.6,
                color=DATASET_COLORS[dataset],
            )

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax_scatter, fraction=0.046, pad=0.028)
    cbar.set_label("Trainability index", labelpad=8)

    ax_scatter.set_title("Candidate search", fontsize=16, pad=6, fontweight="bold")
    ax_scatter.set_xlabel(r"Circuit complexity $q(r_f + r_a)$", labelpad=6)
    ax_scatter.set_ylabel("Validation balanced accuracy")
    ax_scatter.set_xlim(3.0, max(search_df["complexity"]) + 1.5)
    ax_scatter.set_ylim(0.35, 0.95)
    ax_scatter.grid(linestyle="--", linewidth=0.8)
    handles, labels = ax_scatter.get_legend_handles_labels()
    legend_order = ["AAPLDirection", "Parkinsons", "ArxivAIvsNE", "PhishingWebsites"]
    ordered = [(handles[labels.index(name)], name) for name in legend_order if name in labels]
    ax_scatter.legend(
        [handle for handle, _ in ordered],
        [label for _, label in ordered],
        loc="lower right",
        ncol=2,
        fontsize=7.0,
        title="Dataset",
        title_fontsize=7.5,
        columnspacing=0.9,
        handletextpad=0.45,
        borderpad=0.15,
        labelspacing=0.35,
    )
    ax_scatter.text(-0.12, 1.03, "(a)", transform=ax_scatter.transAxes, fontsize=10, fontweight="bold")

    sens_outer = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0, 1], wspace=0.44, hspace=0.38)
    datasets = ["Parkinsons", "PhishingWebsites", "AAPLDirection", "ArxivAIvsNE"]
    heat_axes = [fig.add_subplot(sens_outer[i, j]) for i in range(2) for j in range(2)]
    vmin = sens_df["balanced_accuracy"].min()
    vmax = sens_df["balanced_accuracy"].max()

    for idx, (ax, dataset) in enumerate(zip(heat_axes, datasets)):
        subset = sens_df[sens_df["dataset"] == dataset].copy()
        pivot = subset.pivot(index="top_k", columns="expert_restarts", values="balanced_accuracy").sort_index()
        sns.heatmap(
            pivot,
            ax=ax,
            annot=True,
            fmt=".3f",
            cmap=sns.color_palette("blend:#fff4d6,#55a868", as_cmap=True),
            vmin=vmin,
            vmax=vmax,
            cbar=ax is heat_axes[-1],
            cbar_kws={"label": "Balanced accuracy", "pad": 0.03} if ax is heat_axes[-1] else None,
            linewidths=0.8,
            linecolor=BG,
        )
        ax.set_title(dataset, fontsize=10)
        ax.set_xlabel("Expert restarts")
        ax.set_ylabel("top-k experts" if idx in (0, 2) else "", labelpad=4)
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", rotation=0)

    heat_axes[0].text(-0.44, 1.08, "(b)", transform=heat_axes[0].transAxes, fontsize=10, fontweight="bold")
    save_figure(fig, FIGS / "figure_trainability_sensitivity")


def main() -> None:
    plot_architecture()
    plot_main_benchmark()
    plot_ablation()
    plot_trainability_and_sensitivity()


if __name__ == "__main__":
    main()
