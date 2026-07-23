from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_INPUT = Path("results/synthetic/raw/survival_spot_alpha_raw.csv")
DEFAULT_OUTDIR = Path("results/figures/figure2_alpha_response_recomputed")


def load_large7_alpha_grid(input_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    required = {
        "graph_id",
        "regime",
        "prior_type",
        "alpha",
        "penalty_mode",
        "pag_f1",
        "pag_fdr",
        "skl_f1",
        "skl_fdr",
        "arrowhead_f1",
        "arrowhead_fdr",
        "tail_f1",
        "tail_fdr",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    sub = df[
        (df["graph_id"] == "large_7")
        & (df["regime"] == "module_aligned")
        & (df["prior_type"] == "raw_cox_prior")
        & (df["penalty_mode"] == "weighted_l0")
    ].copy()
    if sub.empty:
        raise ValueError("No large_7 weighted_l0 raw_cox_prior rows found.")

    # Multiple recovery runs may write identical completed configurations.
    # Keep the last row per alpha/configuration so the plotted grid has one point per alpha.
    metric_cols = [
        "pag_f1",
        "pag_fdr",
        "skl_f1",
        "skl_fdr",
        "arrowhead_f1",
        "arrowhead_fdr",
        "tail_f1",
        "tail_fdr",
    ]
    sort_cols = ["alpha"]
    if "runtime_sec" in sub.columns:
        sort_cols.append("runtime_sec")
    sub = sub.sort_values(sort_cols)
    sub = sub.drop_duplicates(
        subset=["graph_id", "regime", "prior_type", "penalty_mode", "alpha"],
        keep="last",
    )
    sub = sub.sort_values("alpha")

    expected = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    available = [round(float(x), 6) for x in sub["alpha"].tolist()]
    if available != expected:
        raise ValueError(f"Unexpected alpha grid: {available}; expected {expected}")
    return sub[["alpha", *metric_cols]].reset_index(drop=True)


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_figure(df: pd.DataFrame, outdir: Path) -> None:
    setup_style()
    outdir.mkdir(parents=True, exist_ok=True)

    panels = [
        ("PAG", "pag_f1", "pag_fdr"),
        ("Skeleton", "skl_f1", "skl_fdr"),
        ("Arrowhead", "arrowhead_f1", "arrowhead_fdr"),
        ("Tail", "tail_f1", "tail_fdr"),
    ]
    letters = ["a", "b", "c", "d"]
    alpha = df["alpha"].to_numpy()
    x = list(range(len(alpha)))
    alpha_labels = ["0", ".02", ".05", ".10", ".20", ".30", ".50", ".75", "1"]
    best_idx = int(df["pag_f1"].idxmax())
    best_alpha = float(df.loc[best_idx, "alpha"])
    best_x = best_idx

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.25), sharex=True, sharey=True)
    axes = axes.ravel()
    f1_color = "#1B6CA8"
    fdr_color = "#B35C1E"
    guide_color = "#444444"

    for ax, (panel_title, f1_col, fdr_col), letter in zip(axes, panels, letters):
        ax.plot(
            x,
            df[f1_col],
            color=f1_color,
            marker="o",
            markersize=4.2,
            linewidth=1.8,
            label="F1",
            zorder=3,
        )
        ax.plot(
            x,
            df[fdr_col],
            color=fdr_color,
            marker="s",
            markersize=3.8,
            linewidth=1.6,
            linestyle=(0, (4, 2)),
            label="FDR",
            zorder=3,
        )
        ax.axvline(best_x, color=guide_color, linewidth=0.8, linestyle=(0, (2, 2)), alpha=0.75)
        ax.scatter(
            [best_x],
            [df.loc[best_idx, f1_col]],
            s=44,
            facecolor="white",
            edgecolor=f1_color,
            linewidth=1.2,
            zorder=4,
        )
        ax.set_title(f"{letter}. {panel_title}", loc="left", pad=5)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlim(-0.35, len(alpha) - 0.65)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.75)
        ax.grid(axis="x", color="#EFEFEF", linewidth=0.4, alpha=0.65)

    for ax in axes[2:]:
        ax.set_xlabel(r"Survival-prior injection strength ($\alpha$)")
    for ax in axes[::2]:
        ax.set_ylabel("Score")

    for ax in axes[2:]:
        ax.set_xticks(x)
        ax.set_xticklabels(alpha_labels)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
        handlelength=2.8,
        columnspacing=1.7,
    )
    fig.text(
        0.5,
        0.935,
        r"large_7, module-aligned prior, raw survival prior, weighted-$\ell_0$ retention",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#333333",
    )
    axes[0].annotate(
        rf"max PAG F1 at $\alpha={best_alpha:g}$",
        xy=(best_x, df.loc[best_idx, "pag_f1"]),
        xytext=(best_x + 0.35, 0.965),
        textcoords="data",
        arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.7},
        fontsize=7.8,
        color="#333333",
        ha="left",
        va="center",
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.115, wspace=0.18, hspace=0.28)

    stem = outdir / "figure2_alpha_response_large7"
    df.to_csv(stem.with_suffix(".source_data.csv"), index=False)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    df = load_large7_alpha_grid(args.input_csv)
    plot_figure(df, args.outdir)
    print(f"source_rows={len(df)}")
    print(f"best_alpha={df.loc[df['pag_f1'].idxmax(), 'alpha']}")
    print(f"outdir={args.outdir}")


if __name__ == "__main__":
    main()
