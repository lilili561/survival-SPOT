from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[2]
TCGA_ROOT = WORKSPACE / "TCGA_real_results"
GENE_RESOURCES = WORKSPACE / "results" / "tcga" / "gene_resources"
OUT = WORKSPACE / "results" / "tcga" / "biology_recomputed"

METHOD_DIRS = [
    ("Cox-only_risk_score", "Cox-only risk score", "gene_only", "selected_genes_cox.csv"),
    ("Variance-filtered_SPOT", "Variance-filtered SPOT", "network", "selected_genes_variance.csv"),
    ("Cox-filtered_SPOT", "Cox-filtered SPOT", "network", "selected_genes_cox.csv"),
    ("Correlation_network", "Correlation network", "network", "selected_genes_cox.csv"),
    ("Survival-SPOT", "Survival-SPOT", "network", "selected_genes_cox.csv"),
    ("random_prior", "random prior", "negative_control", "selected_genes_cox.csv"),
    ("inverse_prior", "inverse prior", "negative_control", "selected_genes_cox.csv"),
]

CORE_COMPARATORS = [
    "Cox-filtered SPOT",
    "Variance-filtered SPOT",
    "Correlation network",
    "random prior",
    "inverse prior",
]

PANEL = {
    "Hypoxia_HIF": [r"\bhypox", r"\bhif\b", r"oxygen", r"response to decreased oxygen"],
    "Angiogenesis_Endothelium": [r"angiogen", r"endothel", r"vegf", r"vascular", r"blood vessel"],
    "MAPK_ERK_PI3K_mTOR": [r"\bmapk\b", r"\berk1\b", r"\berk2\b", r"\bakt\b", r"\bpi3k\b", r"\bmtor\b", r"ras signaling"],
    "Immune_Inflammation_Cytokine": [
        r"immune",
        r"inflamm",
        r"cytokine",
        r"interleukin",
        r"interferon",
        r"\btnf\b",
        r"nf-?kappa",
        r"leukocyte",
        r"t cell",
        r"b cell",
    ],
    "PPAR_FattyAcid_Lipid": [r"\bppar\b", r"fatty acid", r"lipid", r"beta-oxidation", r"oxidation", r"adipogenesis"],
    "CellProliferation_Apoptosis": [r"proliferation", r"cell cycle", r"mitotic", r"apoptosis"],
    "Renal_Kidney": [r"kidney", r"renal", r"neph"],
}


def clean_symbol(value: object) -> str:
    text = str(value or "").strip()
    return text.upper()


def source_db(pathway: str) -> str:
    if pathway.startswith("HALLMARK_") or pathway in {"Hypoxia", "Adipogenesis"}:
        return "Hallmark"
    if "(GO:" in pathway:
        return "GO"
    return "KEGG/Other"


def tags_for_pathway(pathway: str) -> list[str]:
    text = str(pathway).lower()
    tags: list[str] = []
    for family, patterns in PANEL.items():
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns):
            tags.append(family)
    return tags


def bh_fdr(values: pd.Series | list[float]) -> np.ndarray:
    p = pd.to_numeric(pd.Series(values), errors="coerce").fillna(1.0).to_numpy(dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q_ranked[i] = val
        prev = val
    q = np.empty(n, dtype=float)
    q[order] = q_ranked
    return q


try:
    from scipy.stats import hypergeom

    def hypergeom_p(M: int, K: int, n: int, k: int) -> float:
        return float(hypergeom.sf(k - 1, M, K, n))

except Exception:

    def hypergeom_p(M: int, K: int, n: int, k: int) -> float:
        denom = math.comb(M, n)
        total = 0
        upper = min(K, n)
        for i in range(k, upper + 1):
            total += math.comb(K, i) * math.comb(M - K, n - i)
        return float(total / denom) if denom else 1.0


def load_gmt_files() -> list[dict[str, object]]:
    files = [
        GENE_RESOURCES / "MSigDB_Hallmark_2020.gmt",
        GENE_RESOURCES / "KEGG_2021_Human.gmt",
        GENE_RESOURCES / "GO_Biological_Process_2023.gmt",
        GENE_RESOURCES / "GO_Molecular_Function_2023.gmt",
        GENE_RESOURCES / "GO_Cellular_Component_2023.gmt",
    ]
    rows: list[dict[str, object]] = []
    for path in files:
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                name = parts[0].strip()
                genes = {clean_symbol(g) for g in parts[2:] if clean_symbol(g)}
                if len(genes) >= 3:
                    rows.append({"pathway": name, "resource": path.name, "genes": genes})
    return rows


def read_gene_symbols(path: Path) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    col = "gene_symbol" if "gene_symbol" in df.columns else df.columns[0]
    return {clean_symbol(x) for x in df[col].dropna() if clean_symbol(x)}


def collect_gene_sets() -> tuple[pd.DataFrame, pd.DataFrame]:
    networks = TCGA_ROOT / "networks"
    prepared = TCGA_ROOT / "prepared"
    cohorts = sorted([p.name for p in networks.iterdir() if p.is_dir()])
    gene_rows: list[dict[str, object]] = []
    background_rows: list[dict[str, object]] = []
    for cohort in cohorts:
        for method_dir, method, method_type, background_file in METHOD_DIRS:
            background = read_gene_symbols(prepared / cohort / background_file)
            if not background:
                background = read_gene_symbols(prepared / cohort / "selected_genes.csv")
                background_file = "selected_genes.csv"
            if not background:
                raise RuntimeError(f"No background genes for {cohort} {method}")
            for gene in sorted(background):
                background_rows.append(
                    {
                        "cohort": cohort,
                        "method": method,
                        "method_type": method_type,
                        "gene_symbol": gene,
                        "background_source": background_file,
                    }
                )
            node_path = networks / cohort / method_dir / "network_nodes.csv"
            genes = read_gene_symbols(node_path)
            for gene in sorted(genes):
                gene_rows.append(
                    {
                        "cohort": cohort,
                        "method": method,
                        "method_type": method_type,
                        "gene_symbol": gene,
                        "source_nodes": str(node_path),
                    }
                )
    gene_df = pd.DataFrame(gene_rows)
    bg_df = pd.DataFrame(background_rows)
    return gene_df, bg_df


def run_ora(gene_df: pd.DataFrame, bg_df: pd.DataFrame, gene_sets: list[dict[str, object]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    backgrounds = {
        (cohort, method): set(g["gene_symbol"])
        for (cohort, method), g in bg_df.groupby(["cohort", "method"])
    }
    for (cohort, method, method_type), group in gene_df.groupby(["cohort", "method", "method_type"]):
        selected = set(group["gene_symbol"])
        background = backgrounds[(cohort, method)]
        selected = selected & background
        M = len(background)
        n = len(selected)
        if M == 0 or n == 0:
            continue
        for gs in gene_sets:
            pathway_genes = set(gs["genes"]) & background
            K = len(pathway_genes)
            if K < 3:
                continue
            overlap = selected & pathway_genes
            k = len(overlap)
            if k == 0:
                continue
            p = hypergeom_p(M, K, n, k)
            odds = ((k + 0.5) * (M - K - n + k + 0.5)) / ((n - k + 0.5) * (K - k + 0.5))
            rows.append(
                {
                    "cohort": cohort,
                    "method": method,
                    "method_type": method_type,
                    "pathway": gs["pathway"],
                    "resource": gs["resource"],
                    "source_db": source_db(str(gs["pathway"])),
                    "selected_genes": n,
                    "background_genes": M,
                    "pathway_genes_in_background": K,
                    "overlap": k,
                    "odds_ratio": odds,
                    "p_value": p,
                    "overlap_symbols": ";".join(sorted(overlap)),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["FDR_global"] = bh_fdr(out["p_value"])
    out["FDR_within_method"] = np.nan
    for _, idx in out.groupby(["cohort", "method"]).groups.items():
        out.loc[idx, "FDR_within_method"] = bh_fdr(out.loc[idx, "p_value"])
    out["biology_tags"] = out["pathway"].map(lambda x: ";".join(tags_for_pathway(str(x))))
    out["is_biology_relevant"] = out["biology_tags"].astype(str).str.len() > 0
    return out.sort_values(["cohort", "method", "FDR_within_method", "p_value", "pathway"])


def make_summaries(enrich: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, object]] = []
    for (cohort, method), group in enrich.groupby(["cohort", "method"]):
        bio = group[group["is_biology_relevant"]]
        best_bio = bio.sort_values(["FDR_within_method", "p_value"]).head(1)
        summary_rows.append(
            {
                "cohort": cohort,
                "method": method,
                "method_type": group["method_type"].iloc[0],
                "selected_genes": int(group["selected_genes"].iloc[0]),
                "enriched_terms_p_lt_0.05": int((group["p_value"] < 0.05).sum()),
                "enriched_terms_FDR_lt_0.25": int((group["FDR_within_method"] < 0.25).sum()),
                "biology_relevant_terms_p_lt_0.05": int((bio["p_value"] < 0.05).sum()),
                "biology_relevant_terms_FDR_lt_0.25": int((bio["FDR_within_method"] < 0.25).sum()),
                "best_biology_relevant_pathway": best_bio["pathway"].iloc[0] if not best_bio.empty else "",
                "best_biology_relevant_p": float(best_bio["p_value"].iloc[0]) if not best_bio.empty else np.nan,
                "best_biology_relevant_FDR": float(best_bio["FDR_within_method"].iloc[0]) if not best_bio.empty else np.nan,
            }
        )
    summary = pd.DataFrame(summary_rows)

    panel_rows = []
    for _, row in enrich[enrich["is_biology_relevant"]].iterrows():
        for tag in tags_for_pathway(str(row["pathway"])):
            d = row.to_dict()
            d["target_family"] = tag
            panel_rows.append(d)
    panel = pd.DataFrame(panel_rows)
    if not panel.empty:
        panel["targeted_FDR_within_method"] = np.nan
        for _, idx in panel.groupby(["cohort", "method"]).groups.items():
            panel.loc[idx, "targeted_FDR_within_method"] = bh_fdr(panel.loc[idx, "p_value"])

    targeted_rows = []
    for (cohort, method), group in panel.groupby(["cohort", "method"]):
        best = group.sort_values(["targeted_FDR_within_method", "p_value"]).iloc[0]
        targeted_rows.append(
            {
                "cohort": cohort,
                "method": method,
                "method_type": best["method_type"],
                "targeted_pathway_tests": len(group),
                "targeted_pathways_p_lt_0.05": int((group["p_value"] < 0.05).sum()),
                "targeted_pathways_FDR_lt_0.25": int((group["targeted_FDR_within_method"] < 0.25).sum()),
                "targeted_pathways_FDR_lt_0.10": int((group["targeted_FDR_within_method"] < 0.10).sum()),
                "best_target_family": best["target_family"],
                "best_targeted_pathway": best["pathway"],
                "best_targeted_pathway_p": float(best["p_value"]),
                "best_targeted_pathway_FDR": float(best["targeted_FDR_within_method"]),
                "best_overlap": int(best["overlap"]),
                "best_overlap_symbols": best["overlap_symbols"],
            }
        )
    targeted = pd.DataFrame(targeted_rows)

    delta_rows = []
    for comparator in CORE_COMPARATORS:
        for (cohort, pathway), group in panel.groupby(["cohort", "pathway"]):
            by_method = {method: g.sort_values(["p_value"]).iloc[0] for method, g in group.groupby("method")}
            if "Survival-SPOT" not in by_method or comparator not in by_method:
                continue
            surv = by_method["Survival-SPOT"]
            base = by_method[comparator]
            surv_p = float(surv["p_value"])
            base_p = float(base["p_value"])
            delta_rows.append(
                {
                    "cohort": cohort,
                    "comparison": f"Survival-SPOT vs {comparator}",
                    "baseline": comparator,
                    "target_family": ";".join(tags_for_pathway(str(pathway))),
                    "pathway": pathway,
                    "baseline_p": base_p,
                    "survival_p": surv_p,
                    "delta_neglog10p_survival_minus_baseline": -math.log10(max(surv_p, 1e-300))
                    + math.log10(max(base_p, 1e-300)),
                    "baseline_overlap": int(base["overlap"]),
                    "survival_overlap": int(surv["overlap"]),
                    "baseline_symbols": base["overlap_symbols"],
                    "survival_symbols": surv["overlap_symbols"],
                }
            )
    delta = pd.DataFrame(delta_rows)
    return summary, targeted, delta


def make_paper_summary(summary: pd.DataFrame, targeted: pd.DataFrame, delta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cohort in sorted(summary["cohort"].unique()):
        surv = targeted[(targeted["cohort"] == cohort) & (targeted["method"] == "Survival-SPOT")]
        cox = targeted[(targeted["cohort"] == cohort) & (targeted["method"] == "Cox-filtered SPOT")]
        var = targeted[(targeted["cohort"] == cohort) & (targeted["method"] == "Variance-filtered SPOT")]
        corr = targeted[(targeted["cohort"] == cohort) & (targeted["method"] == "Correlation network")]
        if surv.empty:
            continue
        s = surv.iloc[0]
        best_delta = delta[
            (delta["cohort"] == cohort)
            & (delta["baseline"].isin(["Cox-filtered SPOT", "Correlation network", "Variance-filtered SPOT"]))
        ].sort_values("delta_neglog10p_survival_minus_baseline", ascending=False)
        rows.append(
            {
                "cohort": cohort,
                "survival_targeted_FDR_lt_0.25": int(s["targeted_pathways_FDR_lt_0.25"]),
                "survival_targeted_p_lt_0.05": int(s["targeted_pathways_p_lt_0.05"]),
                "cox_filtered_targeted_FDR_lt_0.25": int(cox["targeted_pathways_FDR_lt_0.25"].iloc[0]) if not cox.empty else np.nan,
                "variance_targeted_FDR_lt_0.25": int(var["targeted_pathways_FDR_lt_0.25"].iloc[0]) if not var.empty else np.nan,
                "correlation_targeted_FDR_lt_0.25": int(corr["targeted_pathways_FDR_lt_0.25"].iloc[0]) if not corr.empty else np.nan,
                "best_survival_targeted_pathway": s["best_targeted_pathway"],
                "best_survival_p": float(s["best_targeted_pathway_p"]),
                "best_survival_FDR": float(s["best_targeted_pathway_FDR"]),
                "best_survival_overlap_symbols": s["best_overlap_symbols"],
                "strongest_delta_vs_network_control": best_delta["comparison"].iloc[0] if not best_delta.empty else "",
                "strongest_delta_pathway": best_delta["pathway"].iloc[0] if not best_delta.empty else "",
                "strongest_delta_neglog10p": float(best_delta["delta_neglog10p_survival_minus_baseline"].iloc[0])
                if not best_delta.empty
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def make_figure(paper: pd.DataFrame, out: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"figure_skipped={exc}")
        return
    plot = paper.copy()
    plot["score"] = -np.log10(plot["best_survival_p"].clip(lower=1e-300))
    plot = plot.sort_values("score", ascending=True)
    colors = ["#4C78A8" if fdr < 0.25 else "#9AA6B2" for fdr in plot["best_survival_FDR"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.barh(plot["cohort"], plot["score"], color=colors, edgecolor="black", linewidth=0.4)
    ax.axvline(-math.log10(0.05), color="#222222", linestyle="--", linewidth=0.9)
    ax.set_xlabel("-log10(best targeted pathway p)")
    ax.set_ylabel("")
    ax.set_title("Targeted biological relevance of Survival-SPOT networks")
    for y, (_, row) in enumerate(plot.iterrows()):
        label = str(row["best_survival_targeted_pathway"])
        if len(label) > 46:
            label = label[:43] + "..."
        ax.text(row["score"] + 0.03, y, label, va="center", fontsize=7.5)
    ax.set_xlim(0, max(plot["score"].max() + 2.0, 2.0))
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"latest_tcga_targeted_biology_summary.{ext}", bbox_inches="tight", dpi=600)
    plt.close(fig)


def make_paper_figure(targeted: pd.DataFrame, delta: pd.DataFrame, out: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"paper_figure_skipped={exc}")
        return

    method_order = [
        "Cox-filtered SPOT",
        "Variance-filtered SPOT",
        "Correlation network",
        "Survival-SPOT",
        "random prior",
        "inverse prior",
    ]
    method_labels = ["Cox-filtered", "Variance", "Correlation", "Survival-SPOT", "Random", "Inverse"]
    cohorts = sorted(targeted["cohort"].unique())
    mat = np.zeros((len(cohorts), len(method_order)), dtype=float)
    for i, cohort in enumerate(cohorts):
        for j, method in enumerate(method_order):
            row = targeted[(targeted["cohort"] == cohort) & (targeted["method"] == method)]
            mat[i, j] = float(row["targeted_pathways_FDR_lt_0.25"].iloc[0]) if not row.empty else np.nan

    cox_delta = delta[delta["baseline"] == "Cox-filtered SPOT"].copy()
    best_delta_rows = []
    for cohort in cohorts:
        g = cox_delta[cox_delta["cohort"] == cohort].sort_values(
            "delta_neglog10p_survival_minus_baseline", ascending=False
        )
        if g.empty:
            best_delta_rows.append((cohort, 0.0, ""))
        else:
            row = g.iloc[0]
            best_delta_rows.append(
                (
                    cohort,
                    float(row["delta_neglog10p_survival_minus_baseline"]),
                    str(row["pathway"]),
                )
            )

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(7.2, 3.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 0.95], wspace=0.58)

    ax0 = fig.add_subplot(gs[0, 0])
    im = ax0.imshow(mat, cmap="Blues", vmin=0, vmax=max(1, np.nanmax(mat)))
    ax0.set_title("A. Targeted pathways at FDR < 0.25")
    ax0.set_xticks(range(len(method_labels)))
    ax0.set_xticklabels(method_labels, rotation=35, ha="right")
    ax0.set_yticks(range(len(cohorts)))
    ax0.set_yticklabels(cohorts)
    ax0.set_xticks(np.arange(-0.5, len(method_labels), 1), minor=True)
    ax0.set_yticks(np.arange(-0.5, len(cohorts), 1), minor=True)
    ax0.grid(which="minor", color="white", linewidth=1.0)
    ax0.tick_params(which="minor", bottom=False, left=False)
    for i in range(len(cohorts)):
        for j in range(len(method_labels)):
            value = mat[i, j]
            label = "" if np.isnan(value) else str(int(value))
            ax0.text(j, i, label, ha="center", va="center", color="#111111", fontsize=7.5)
    cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.02)
    cbar.ax.set_ylabel("count", rotation=270, labelpad=10)

    ax1 = fig.add_subplot(gs[0, 1])
    y = np.arange(len(best_delta_rows))
    vals = [x[1] for x in best_delta_rows]
    colors = ["#4C78A8" if v > 0 else "#B0B8C0" for v in vals]
    ax1.barh(y, vals, color=colors, edgecolor="#222222", linewidth=0.4)
    ax1.axvline(0, color="#222222", linewidth=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([x[0] for x in best_delta_rows])
    ax1.set_xlabel("Best delta -log10(p)")
    ax1.set_title("B. Survival-SPOTvsSPOT")
    xmin = min(-0.5, min(vals) - 0.4)
    xmax = max(0.5, max(vals) + 0.4)
    ax1.set_xlim(xmin, xmax)

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"latest_tcga_biology_paper_figure.{ext}", bbox_inches="tight", dpi=600)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    gene_sets = load_gmt_files()
    gene_df, bg_df = collect_gene_sets()
    enrich = run_ora(gene_df, bg_df, gene_sets)
    summary, targeted, delta = make_summaries(enrich)
    paper = make_paper_summary(summary, targeted, delta)

    gene_df.to_csv(OUT / "latest_tcga_network_gene_lists_for_enrichment.csv", index=False, encoding="utf-8-sig")
    bg_df.to_csv(OUT / "latest_tcga_enrichment_background_genes.csv", index=False, encoding="utf-8-sig")
    enrich.to_csv(OUT / "latest_tcga_offline_ora_enrichment_annotated.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT / "latest_tcga_biological_relevance_summary_by_method.csv", index=False, encoding="utf-8-sig")
    targeted.to_csv(OUT / "latest_tcga_targeted_pathway_panel_summary.csv", index=False, encoding="utf-8-sig")
    delta.to_csv(OUT / "latest_tcga_survival_vs_controls_targeted_delta.csv", index=False, encoding="utf-8-sig")
    paper.to_csv(OUT / "latest_tcga_paper_biology_summary.csv", index=False, encoding="utf-8-sig")
    make_figure(paper, OUT)
    make_paper_figure(targeted, delta, OUT)

    readme = [
        "# Latest TCGA biological validation",
        "",
        f"Input TCGA result root: {TCGA_ROOT}",
        "Input networks: strict, leakage-safe TCGA run.",
        "Survival prior: lifelines CoxPH-derived scores in the source TCGA run.",
        "Methods: Cox-only risk score, Variance-filtered SPOT, Cox-filtered SPOT, Correlation network, Survival-SPOT, random prior, inverse prior.",
        "Gene sets: local MSigDB Hallmark 2020, KEGG 2021 Human, GO BP/MF/CC 2023.",
        "Background: cohort-specific 200 selected genes from the latest TCGA preparation directory.",
        "",
        "Main paper files:",
        "- latest_tcga_paper_biology_summary.csv",
        "- latest_tcga_targeted_pathway_panel_summary.csv",
        "- latest_tcga_survival_vs_controls_targeted_delta.csv",
        "- latest_tcga_targeted_biology_summary.png/pdf/svg",
        "- latest_tcga_biology_paper_figure.png/pdf/svg",
        "",
        "Interpretation guardrail: ORA and targeted pathway results support biological relevance of the learned networks; they are not causal mechanism proof.",
        f"Rows: network_gene_lists={len(gene_df)}, backgrounds={len(bg_df)}, enrichment={len(enrich)}, targeted={len(targeted)}",
    ]
    (OUT / "README_latest_tcga_biological_validation.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"WROTE {OUT}")
    print(paper.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
