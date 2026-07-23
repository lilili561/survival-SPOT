from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[2]
TCGA_ROOT = WORKSPACE / "TCGA_real_results"
BIO_ROOT = WORKSPACE / "results" / "tcga" / "biology_recomputed"
OUT = WORKSPACE / "results" / "tcga" / "topology_recomputed"

BASELINE_DIR = "Cox-filtered_SPOT"
BASELINE_LABEL = "Cox-filtered SPOT"
SURVIVAL_DIR = "Survival-SPOT"
SURVIVAL_LABEL = "Survival-SPOT"
FOCUS_COHORTS = ["KIRC", "BRCA", "STAD"]

COLORS = {
    "common_edge": "#B8C0C8",
    "baseline_edge": "#4C78A8",
    "survival_edge": "#D97941",
    "common_node": "#D9DEE5",
    "baseline_node": "#8FB1D9",
    "survival_node": "#E7A276",
    "pathway_node": "#F2D06B",
    "text": "#1E252B",
}


def edge_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((str(a), str(b))))


def load_network(cohort: str, method_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, set[str], set[tuple[str, str]]]:
    root = TCGA_ROOT / "networks" / cohort / method_dir
    nodes = pd.read_csv(root / "network_nodes.csv")
    edges = pd.read_csv(root / "network_edges.csv")
    node_set = {str(x) for x in nodes["gene_symbol"].dropna()}
    edge_set = {edge_key(r["symbol_i"], r["symbol_j"]) for _, r in edges.iterrows()}
    return nodes, edges, node_set, edge_set


def graph_from_edges(edges: set[tuple[str, str]]) -> nx.Graph:
    g = nx.Graph()
    g.add_edges_from(edges)
    return g


def graph_from_nodes(nodes: set[str]) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(nodes)
    return g


def top_labels(nodes: pd.DataFrame, extra: set[str], limit: int = 8) -> list[str]:
    df = nodes.copy()
    df["degree_num"] = pd.to_numeric(df.get("degree", 0), errors="coerce").fillna(0)
    hubs = list(df.sort_values(["degree_num", "gene_symbol"], ascending=[False, True])["gene_symbol"].head(limit))
    ordered = []
    for x in list(extra) + hubs:
        if x not in ordered:
            ordered.append(x)
    return ordered[: limit + len(extra)]


def best_pathway_genes(cohort: str) -> tuple[str, set[str]]:
    path = BIO_ROOT / "latest_tcga_paper_biology_summary.csv"
    if not path.exists():
        return "", set()
    df = pd.read_csv(path)
    row = df[df["cohort"] == cohort]
    if row.empty:
        return "", set()
    r = row.iloc[0]
    symbols = {
        s.strip()
        for s in str(r.get("best_survival_overlap_symbols", "")).split(";")
        if s.strip()
    }
    return str(r.get("best_survival_targeted_pathway", "")), symbols


def draw_method_panel(
    ax,
    cohort: str,
    method_label: str,
    method_nodes: pd.DataFrame,
    method_edges: set[tuple[str, str]],
    common_edges: set[tuple[str, str]],
    unique_edges: set[tuple[str, str]],
    common_nodes: set[str],
    unique_nodes: set[str],
    pathway_genes: set[str],
    pos: dict[str, np.ndarray],
    edge_color: str,
):
    ax.set_axis_off()
    g_common = graph_from_edges(method_edges & common_edges)
    g_unique = graph_from_edges(method_edges & unique_edges)
    nx.draw_networkx_edges(g_common, pos, ax=ax, edge_color=COLORS["common_edge"], width=0.55, alpha=0.34)
    nx.draw_networkx_edges(g_unique, pos, ax=ax, edge_color=edge_color, width=0.85, alpha=0.72)

    present = set(method_nodes["gene_symbol"])
    deg = dict(zip(method_nodes["gene_symbol"], pd.to_numeric(method_nodes["degree"], errors="coerce").fillna(1)))
    sizes = [28 + 8.5 * np.sqrt(max(float(deg.get(n, 1)), 1)) for n in present]
    node_colors = []
    edgecolors = []
    linewidths = []
    for n in present:
        if n in pathway_genes:
            node_colors.append(COLORS["pathway_node"])
            edgecolors.append("#222222")
            linewidths.append(0.85)
        elif n in unique_nodes:
            node_colors.append(edge_color)
            edgecolors.append("#555555")
            linewidths.append(0.35)
        elif n in common_nodes:
            node_colors.append(COLORS["common_node"])
            edgecolors.append("#777777")
            linewidths.append(0.25)
        else:
            node_colors.append("#ECEFF3")
            edgecolors.append("#888888")
            linewidths.append(0.2)
    nx.draw_networkx_nodes(
        graph_from_nodes(present),
        pos,
        nodelist=list(present),
        node_size=sizes,
        node_color=node_colors,
        edgecolors=edgecolors,
        linewidths=linewidths,
        ax=ax,
        alpha=0.96,
    )

    labels = {x: x for x in top_labels(method_nodes, pathway_genes & present)}
    nx.draw_networkx_labels(
        graph_from_edges(method_edges),
        pos,
        labels=labels,
        font_size=6.0,
        font_color=COLORS["text"],
        ax=ax,
    )
    ax.set_title(method_label, fontsize=10.5, fontweight="bold", color=COLORS["text"], pad=4)
    ax.text(
        0.01,
        0.01,
        f"nodes={len(present)}  edges={len(method_edges)}  unique edges={len(unique_edges)}",
        transform=ax.transAxes,
        fontsize=7,
        color="#3B4650",
        ha="left",
        va="bottom",
    )


def make_cohort_figure(cohort: str) -> dict[str, object]:
    base_nodes, _, base_node_set, base_edges = load_network(cohort, BASELINE_DIR)
    surv_nodes, _, surv_node_set, surv_edges = load_network(cohort, SURVIVAL_DIR)
    common_edges = base_edges & surv_edges
    base_only_edges = base_edges - surv_edges
    surv_only_edges = surv_edges - base_edges
    common_nodes = base_node_set & surv_node_set
    base_only_nodes = base_node_set - surv_node_set
    surv_only_nodes = surv_node_set - base_node_set
    pathway, pathway_genes = best_pathway_genes(cohort)

    union = nx.Graph()
    union.add_edges_from(base_edges | surv_edges)
    union.add_nodes_from(base_node_set | surv_node_set)
    pos = nx.spring_layout(union, seed=19, k=0.33, iterations=250)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8))
    draw_method_panel(
        axes[0],
        cohort,
        f"{cohort}: {BASELINE_LABEL}",
        base_nodes,
        base_edges,
        common_edges,
        base_only_edges,
        common_nodes,
        base_only_nodes,
        pathway_genes,
        pos,
        COLORS["baseline_edge"],
    )
    draw_method_panel(
        axes[1],
        cohort,
        f"{cohort}: {SURVIVAL_LABEL}",
        surv_nodes,
        surv_edges,
        common_edges,
        surv_only_edges,
        common_nodes,
        surv_only_nodes,
        pathway_genes,
        pos,
        COLORS["survival_edge"],
    )
    short_pathway = pathway if len(pathway) <= 80 else pathway[:77] + "..."
    fig.suptitle(
        f"Topology shift after survival-prior injection: {cohort}",
        fontsize=12,
        fontweight="bold",
        color=COLORS["text"],
        y=0.995,
    )
    fig.text(
        0.5,
        0.02,
        f"Gray edges are shared. Blue/orange edges are method-specific. Gold nodes mark genes from the best Survival-SPOT targeted pathway: {short_pathway}",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#3B4650",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{cohort.lower()}_spot_vs_survival_topology.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)

    return {
        "cohort": cohort,
        "baseline_nodes": len(base_node_set),
        "survival_nodes": len(surv_node_set),
        "common_nodes": len(common_nodes),
        "baseline_only_nodes": len(base_only_nodes),
        "survival_only_nodes": len(surv_only_nodes),
        "baseline_edges": len(base_edges),
        "survival_edges": len(surv_edges),
        "common_edges": len(common_edges),
        "baseline_only_edges": len(base_only_edges),
        "survival_only_edges": len(surv_only_edges),
        "jaccard_edges": len(common_edges) / len(base_edges | surv_edges) if (base_edges | surv_edges) else np.nan,
        "best_survival_pathway": pathway,
        "best_survival_pathway_genes": ";".join(sorted(pathway_genes)),
        "baseline_top_hubs": ";".join(top_labels(base_nodes, set(), limit=8)[:8]),
        "survival_top_hubs": ";".join(top_labels(surv_nodes, set(), limit=8)[:8]),
    }


def make_summary_figure(summary: pd.DataFrame) -> None:
    plot = summary.copy()
    x = np.arange(len(plot))
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    width = 0.24
    ax.bar(x - width, plot["common_edges"], width, label="Shared edges", color=COLORS["common_edge"], edgecolor="#333333", linewidth=0.4)
    ax.bar(x, plot["baseline_only_edges"], width, label="SPOT-only edges", color=COLORS["baseline_edge"], edgecolor="#333333", linewidth=0.4)
    ax.bar(x + width, plot["survival_only_edges"], width, label="Survival-only edges", color=COLORS["survival_edge"], edgecolor="#333333", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(plot["cohort"])
    ax.set_ylabel("Edge count")
    ax.set_title("Network rewiring between Cox-filtered SPOT and Survival-SPOT", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"topology_rewiring_summary.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def hub_seed(nodes: pd.DataFrame, pathway_genes: set[str], limit: int = 8) -> set[str]:
    df = nodes.copy()
    df["degree_num"] = pd.to_numeric(df.get("degree", 0), errors="coerce").fillna(0)
    hubs = set(df.sort_values(["degree_num", "gene_symbol"], ascending=[False, True])["gene_symbol"].head(limit))
    return hubs | set(pathway_genes)


def select_core_edges(edges: pd.DataFrame, seeds: set[str], per_seed: int = 5, total_limit: int = 52) -> tuple[set[str], set[tuple[str, str]]]:
    ranked = edges.copy()
    ranked["score_num"] = pd.to_numeric(ranked.get("score", 0), errors="coerce").fillna(0)
    ranked["rank_num"] = pd.to_numeric(ranked.get("rank", np.arange(len(ranked)) + 1), errors="coerce")
    ranked = ranked.sort_values(["rank_num", "score_num"], ascending=[True, False])

    selected_edges: list[tuple[str, str]] = []
    selected_nodes = set(seeds)
    counts = {s: 0 for s in seeds}
    for _, r in ranked.iterrows():
        a = str(r["symbol_i"])
        b = str(r["symbol_j"])
        touches = [s for s in (a, b) if s in seeds and counts.get(s, 0) < per_seed]
        if not touches:
            continue
        e = edge_key(a, b)
        if e in selected_edges:
            continue
        selected_edges.append(e)
        selected_nodes.update([a, b])
        for s in touches:
            counts[s] += 1
        if len(selected_edges) >= total_limit:
            break
    return selected_nodes, set(selected_edges)


def draw_core_panel(
    ax,
    method_label: str,
    nodes: pd.DataFrame,
    core_nodes: set[str],
    core_edges: set[tuple[str, str]],
    unique_nodes: set[str],
    pathway_genes: set[str],
    seeds: set[str],
    pos: dict[str, np.ndarray],
    color: str,
):
    ax.set_axis_off()
    g = graph_from_edges(core_edges)
    g.add_nodes_from(core_nodes)
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color=color, width=0.9, alpha=0.62)
    deg = dict(zip(nodes["gene_symbol"], pd.to_numeric(nodes["degree"], errors="coerce").fillna(1)))
    nodelist = sorted(core_nodes)
    sizes = []
    colors = []
    edges = []
    widths = []
    for n in nodelist:
        sizes.append(34 + 12 * np.sqrt(max(float(deg.get(n, 1)), 1)))
        if n in pathway_genes:
            colors.append(COLORS["pathway_node"])
            edges.append("#1B1B1B")
            widths.append(0.9)
        elif n in seeds:
            colors.append(color)
            edges.append("#2F3941")
            widths.append(0.65)
        elif n in unique_nodes:
            colors.append(color)
            edges.append("#5B6067")
            widths.append(0.25)
        else:
            colors.append(COLORS["common_node"])
            edges.append("#7C858D")
            widths.append(0.2)
    nx.draw_networkx_nodes(
        g,
        pos,
        nodelist=nodelist,
        node_size=sizes,
        node_color=colors,
        edgecolors=edges,
        linewidths=widths,
        ax=ax,
        alpha=0.96,
    )
    label_nodes = set(seeds) | (set(pathway_genes) & set(nodelist))
    labels = {n: n for n in sorted(label_nodes) if n in pos}
    nx.draw_networkx_labels(
        g,
        pos,
        labels=labels,
        font_size=6.3,
        font_color=COLORS["text"],
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.72},
        ax=ax,
    )
    ax.set_title(method_label, fontsize=10.5, fontweight="bold", color=COLORS["text"], pad=4)


def make_core_cohort_figure(cohort: str) -> None:
    base_nodes, base_edges_df, base_node_set, _ = load_network(cohort, BASELINE_DIR)
    surv_nodes, surv_edges_df, surv_node_set, _ = load_network(cohort, SURVIVAL_DIR)
    _, pathway_genes = best_pathway_genes(cohort)

    base_seeds = hub_seed(base_nodes, pathway_genes, limit=7)
    surv_seeds = hub_seed(surv_nodes, pathway_genes, limit=7)
    shared_seed = base_seeds | surv_seeds | pathway_genes
    base_core_nodes, base_core_edges = select_core_edges(base_edges_df, shared_seed)
    surv_core_nodes, surv_core_edges = select_core_edges(surv_edges_df, shared_seed)

    union = nx.Graph()
    union.add_edges_from(base_core_edges | surv_core_edges)
    union.add_nodes_from(base_core_nodes | surv_core_nodes)
    pos = nx.spring_layout(union, seed=27, k=0.46, iterations=300)

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.7))
    draw_core_panel(
        axes[0],
        f"{cohort}: {BASELINE_LABEL}",
        base_nodes,
        base_core_nodes,
        base_core_edges,
        base_node_set - surv_node_set,
        pathway_genes,
        base_seeds,
        pos,
        COLORS["baseline_edge"],
    )
    draw_core_panel(
        axes[1],
        f"{cohort}: {SURVIVAL_LABEL}",
        surv_nodes,
        surv_core_nodes,
        surv_core_edges,
        surv_node_set - base_node_set,
        pathway_genes,
        surv_seeds,
        pos,
        COLORS["survival_edge"],
    )
    fig.suptitle(f"Core network topology differs after survival-prior injection: {cohort}", fontsize=12, fontweight="bold", color=COLORS["text"], y=0.99)
    fig.text(
        0.5,
        0.018,
        "Gold nodes belong to the best targeted Survival-SPOT pathway; node size reflects network degree; labels mark method hubs and pathway genes.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#3B4650",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94], w_pad=2.8)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{cohort.lower()}_core_topology_comparison.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42})
    rows = [make_cohort_figure(c) for c in FOCUS_COHORTS]
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "topology_rewiring_summary.csv", index=False, encoding="utf-8-sig")
    make_summary_figure(summary)
    for cohort in FOCUS_COHORTS:
        make_core_cohort_figure(cohort)
    (OUT / "README_topology_comparison.md").write_text(
        "\n".join(
            [
                "# TCGA topology comparison",
                "",
                f"Input: {TCGA_ROOT}",
                f"Baseline: {BASELINE_LABEL} ({BASELINE_DIR}), i.e. Cox-selected genes followed by SPOT without pairwise survival-prior injection.",
                f"Survival method: {SURVIVAL_LABEL}, i.e. Cox-derived pairwise survival prior injected into structure learning.",
                "The same union layout is used within each cohort so edge/node rewiring is visually comparable.",
                "Gold nodes denote genes in the best targeted pathway for the Survival-SPOT network from the latest biological validation.",
            ]
        ),
        encoding="utf-8",
    )
    print(OUT)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
