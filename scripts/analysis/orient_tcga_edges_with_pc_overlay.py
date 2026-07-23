from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc


DEFAULT_ROOT = Path("TCGA_real_results")
DEFAULT_OUT = Path("results/tcga/pc_oriented_edges_recomputed")
METHODS = ["Cox-filtered_SPOT", "Survival-SPOT"]


def parse_xnode(node: object) -> int:
    text = str(node)
    if text.startswith("X"):
        return int(text[1:]) - 1
    return int(text)


def endpoint_name(endpoint: object) -> str:
    text = str(endpoint).upper()
    if "ARROW" in text:
        return "arrow"
    if "TAIL" in text:
        return "tail"
    if "CIRCLE" in text:
        return "circle"
    return text.lower()


def edge_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((str(a), str(b))))


def classify(e1: str, e2: str, n1: str, n2: str) -> tuple[str, str]:
    if e1 == "tail" and e2 == "arrow":
        return "directed", f"{n1}->{n2}"
    if e1 == "arrow" and e2 == "tail":
        return "directed", f"{n2}->{n1}"
    if e1 == "tail" and e2 == "tail":
        return "undirected", f"{n1}--{n2}"
    if e1 == "arrow" and e2 == "arrow":
        return "bidirected", f"{n1}<->{n2}"
    return "partial_or_unknown", f"{n1}({e1})-({e2}){n2}"


def pc_endpoint_map(X: np.ndarray, genes: pd.DataFrame, alpha: float) -> Dict[Tuple[str, str], Dict[str, str]]:
    result = pc(X, alpha=alpha, indep_test="fisherz", stable=True, uc_rule=0, uc_priority=2, mvpc=False, verbose=False, show_progress=False)
    graph = result.G
    out: Dict[Tuple[str, str], Dict[str, str]] = {}
    symbols = list(genes["gene_symbol"].astype(str))
    for edge in graph.get_graph_edges():
        i = parse_xnode(edge.get_node1())
        j = parse_xnode(edge.get_node2())
        if i < 0 or j < 0 or i >= len(symbols) or j >= len(symbols):
            continue
        a = symbols[i]
        b = symbols[j]
        e1 = endpoint_name(edge.get_endpoint1())
        e2 = endpoint_name(edge.get_endpoint2())
        edge_type, orientation = classify(e1, e2, a, b)
        out[edge_key(a, b)] = {
            "pc_node_i": a,
            "pc_node_j": b,
            "pc_endpoint_i": e1,
            "pc_endpoint_j": e2,
            "pc_edge_type": edge_type,
            "pc_orientation": orientation,
        }
    return out


def select_core_symbols(network_dir: Path, max_genes: int) -> list[str]:
    nodes = pd.read_csv(network_dir / "network_nodes.csv")
    edges = pd.read_csv(network_dir / "network_edges.csv")
    nodes["degree_num"] = pd.to_numeric(nodes.get("degree", 0), errors="coerce").fillna(0)
    edges["rank_num"] = pd.to_numeric(edges.get("rank", np.arange(len(edges)) + 1), errors="coerce").fillna(len(edges))
    ordered: list[str] = []
    for symbol in nodes.sort_values(["degree_num", "gene_symbol"], ascending=[False, True])["gene_symbol"].astype(str):
        if symbol not in ordered:
            ordered.append(symbol)
        if len(ordered) >= max_genes // 2:
            break
    for _, row in edges.sort_values("rank_num").iterrows():
        for symbol in [str(row["symbol_i"]), str(row["symbol_j"])]:
            if symbol not in ordered:
                ordered.append(symbol)
            if len(ordered) >= max_genes:
                return ordered
    return ordered[:max_genes]


def orient_method(root: Path, out_root: Path, cohort: str, method: str, alpha: float, max_genes: int) -> dict:
    prepared = root / "prepared" / cohort
    network_dir = root / "networks" / cohort / method
    genes_all = pd.read_csv(prepared / "selected_genes.csv")
    genes_all["gene_symbol"] = genes_all["gene_symbol"].astype(str)
    symbol_to_col = {s: i for i, s in enumerate(genes_all["gene_symbol"])}
    X_all = np.load(prepared / "X_selected.npy")

    core_symbols = [s for s in select_core_symbols(network_dir, max_genes) if s in symbol_to_col]
    core_cols = [symbol_to_col[s] for s in core_symbols]
    X = X_all[:, core_cols]
    genes_core = genes_all.iloc[core_cols].reset_index(drop=True)
    pc_map = pc_endpoint_map(X, genes_core, alpha)

    edges = pd.read_csv(network_dir / "network_edges.csv")
    rows = []
    for _, row in edges.iterrows():
        a = str(row["symbol_i"])
        b = str(row["symbol_j"])
        key = edge_key(a, b)
        rec = row.to_dict()
        rec["pc_overlay_status"] = "not_tested_core_limit"
        rec["pc_edge_type"] = "not_tested"
        rec["pc_orientation"] = f"{a} o-o {b}"
        if a in core_symbols and b in core_symbols:
            if key in pc_map:
                rec.update(pc_map[key])
                rec["pc_overlay_status"] = "oriented_by_pc"
            else:
                rec["pc_overlay_status"] = "not_in_pc_skeleton"
                rec["pc_edge_type"] = "unoriented_support_only"
        rows.append(rec)

    out_dir = out_root / cohort / method
    out_dir.mkdir(parents=True, exist_ok=True)
    out_edges = pd.DataFrame(rows)
    out_edges.to_csv(out_dir / "network_edges_pc_overlay.csv", index=False, encoding="utf-8-sig")
    genes_core.to_csv(out_dir / "pc_core_genes.csv", index=False, encoding="utf-8-sig")
    counts = out_edges.groupby(["pc_overlay_status", "pc_edge_type"]).size().reset_index(name="count")
    counts.to_csv(out_dir / "pc_overlay_edge_type_counts.csv", index=False, encoding="utf-8-sig")
    meta = {
        "cohort": cohort,
        "method": method,
        "alpha": alpha,
        "max_genes": max_genes,
        "n_samples": int(X.shape[0]),
        "n_pc_genes": int(X.shape[1]),
        "n_pc_edges": int(len(pc_map)),
        "interpretation": "PC is used only as a post-hoc orientation overlay on the already selected SPOT/Survival-SPOT support graph.",
    }
    (out_dir / "pc_overlay_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        **meta,
        "directed_edges": int((out_edges["pc_edge_type"] == "directed").sum()),
        "undirected_edges": int((out_edges["pc_edge_type"] == "undirected").sum()),
        "bidirected_edges": int((out_edges["pc_edge_type"] == "bidirected").sum()),
        "support_only_edges": int((out_edges["pc_edge_type"] == "unoriented_support_only").sum()),
        "not_tested_edges": int((out_edges["pc_edge_type"] == "not_tested").sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cohorts", default="KIRC")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--max-genes", type=int, default=40)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort in [x.strip() for x in args.cohorts.split(",") if x.strip()]:
        for method in [x.strip() for x in args.methods.split(",") if x.strip()]:
            rows.append(orient_method(args.root, args.out, cohort, method, args.alpha, args.max_genes))
            pd.DataFrame(rows).to_csv(args.out / "pc_overlay_summary.csv", index=False, encoding="utf-8-sig")
    print(args.out)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
