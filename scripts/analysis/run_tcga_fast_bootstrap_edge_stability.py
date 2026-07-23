from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path("TCGA_real_results")
DEFAULT_OUT = Path("results/tcga/stability_recomputed")


def normalize01(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=float).copy()
    m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.min(m))
    hi = float(np.max(m))
    if hi - lo <= 1e-12:
        return np.zeros_like(m)
    return (m - lo) / (hi - lo)


def quantile_calibrate(prior: np.ndarray, base: np.ndarray) -> np.ndarray:
    upper = np.triu_indices_from(base, k=1)
    source = np.nan_to_num(prior[upper], nan=0.0, posinf=0.0, neginf=0.0)
    target = np.sort(np.nan_to_num(base[upper], nan=0.0, posinf=0.0, neginf=0.0))
    if len(source) == 0:
        return np.zeros_like(base)
    if np.ptp(source) <= 1e-12:
        values = np.full_like(source, float(np.mean(target)))
    else:
        order = np.argsort(source, kind="mergesort")
        values = np.empty_like(source)
        values[order] = target
    out = np.zeros_like(base)
    out[upper] = values
    out[(upper[1], upper[0])] = values
    return normalize01(out)


def load_split(path: Path) -> dict[str, set[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: set(v) for k, v in data.items()}


def edge_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((str(a), str(b))))


def edge_label(edge: tuple[int, int], symbols: list[str]) -> str:
    i, j = edge
    return f"{symbols[i]}--{symbols[j]}"


def top_edges(S: np.ndarray, k: int) -> list[tuple[int, int]]:
    upper = np.triu_indices_from(S, k=1)
    scores = S[upper]
    order = np.argsort(scores, kind="mergesort")[::-1]
    keep = order[: min(k, len(order))]
    return [(int(upper[0][idx]), int(upper[1][idx])) for idx in keep]


def abs_corr_score(X: np.ndarray) -> np.ndarray:
    C = np.corrcoef(X, rowvar=False)
    C = np.abs(np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0))
    np.fill_diagonal(C, 0.0)
    return normalize01(C)


def selected_network_edges(root: Path, cohort: str, method: str) -> set[tuple[str, str]]:
    edges = pd.read_csv(root / "networks" / cohort / method / "network_edges.csv")
    return {edge_key(a, b) for a, b in zip(edges["symbol_i"].astype(str), edges["symbol_j"].astype(str))}


def selected_alpha(root: Path, cohort: str) -> float:
    table = pd.read_csv(root / "tables" / "R2_heldout_survival_performance.csv")
    rows = table[(table["cancer"] == cohort) & (table["method"] == "Survival-SPOT")]
    if rows.empty:
        return 0.2
    return float(rows.iloc[0].get("selected_alpha_by_validation", rows.iloc[0].get("alpha", 0.2)))


def run_cohort(root: Path, out_root: Path, cohort: str, n_boot: int, top_edges_k: int, seed: int) -> dict[str, object]:
    prepared = root / "prepared" / cohort
    X = np.load(prepared / "X_selected.npy")
    patients = pd.read_csv(prepared / "matched_patients.csv")
    genes = pd.read_csv(prepared / "selected_genes.csv")
    symbols = list(genes["gene_symbol"].astype(str))
    split = load_split(prepared / "split.json")
    patient_ids = patients["patient"].astype(str).to_numpy()
    train_idx = np.asarray([p in split["train"] for p in patient_ids], dtype=bool)
    X_train = X[train_idx]
    prior = np.load(prepared / "raw_cox_prior.npy")
    alpha = selected_alpha(root, cohort)

    rng = np.random.default_rng(seed + abs(hash(cohort)) % 100000)
    n_train = X_train.shape[0]
    base_counts: dict[tuple[int, int], int] = {}
    surv_counts: dict[tuple[int, int], int] = {}
    for b in range(n_boot):
        sample = rng.integers(0, n_train, size=n_train)
        S_boot = abs_corr_score(X_train[sample])
        S_surv = S_boot if alpha == 0.0 else normalize01((1.0 - alpha) * S_boot + alpha * quantile_calibrate(prior, S_boot))
        for e in top_edges(S_boot, top_edges_k):
            base_counts[e] = base_counts.get(e, 0) + 1
        for e in top_edges(S_surv, top_edges_k):
            surv_counts[e] = surv_counts.get(e, 0) + 1

    rows = []
    all_edges = set(base_counts) | set(surv_counts)
    original_spot = selected_network_edges(root, cohort, "Cox-filtered_SPOT")
    original_surv = selected_network_edges(root, cohort, "Survival-SPOT")
    for i, j in sorted(all_edges):
        sym_key = edge_key(symbols[i], symbols[j])
        rows.append({
            "cohort": cohort,
            "gene_i": symbols[i],
            "gene_j": symbols[j],
            "edge": edge_label((i, j), symbols),
            "spot_bootstrap_frequency": base_counts.get((i, j), 0) / n_boot,
            "survival_bootstrap_frequency": surv_counts.get((i, j), 0) / n_boot,
            "in_original_spot_network": sym_key in original_spot,
            "in_original_survival_network": sym_key in original_surv,
            "cox_prior_score": float(prior[i, j]),
        })
    freq = pd.DataFrame(rows)
    out_dir = out_root / cohort
    out_dir.mkdir(parents=True, exist_ok=True)
    freq.to_csv(out_dir / "edge_bootstrap_frequencies.csv", index=False, encoding="utf-8-sig")

    spot_stable = freq.sort_values("spot_bootstrap_frequency", ascending=False).head(50)
    surv_stable = freq.sort_values("survival_bootstrap_frequency", ascending=False).head(50)
    spot_top50 = set(spot_stable["edge"])
    surv_top50 = set(surv_stable["edge"])
    original_spot_rows = freq[freq["in_original_spot_network"]]
    original_surv_rows = freq[freq["in_original_survival_network"]]
    high_prior_cut = float(np.nanquantile(freq["cox_prior_score"], 0.75)) if not freq.empty else np.nan
    surv_high_prior = original_surv_rows[original_surv_rows["cox_prior_score"] >= high_prior_cut]
    rec = {
        "cohort": cohort,
        "n_train": int(n_train),
        "n_bootstrap": int(n_boot),
        "top_edges_per_bootstrap": int(top_edges_k),
        "survival_alpha": float(alpha),
        "spot_original_edge_mean_frequency": float(original_spot_rows["spot_bootstrap_frequency"].mean()) if not original_spot_rows.empty else np.nan,
        "survival_original_edge_mean_frequency": float(original_surv_rows["survival_bootstrap_frequency"].mean()) if not original_surv_rows.empty else np.nan,
        "spot_top50_stable_edges_mean_frequency": float(spot_stable["spot_bootstrap_frequency"].mean()) if not spot_stable.empty else np.nan,
        "survival_top50_stable_edges_mean_frequency": float(surv_stable["survival_bootstrap_frequency"].mean()) if not surv_stable.empty else np.nan,
        "top50_stable_edge_overlap": int(len(spot_top50 & surv_top50)),
        "top50_stable_edge_jaccard": float(len(spot_top50 & surv_top50) / len(spot_top50 | surv_top50)) if (spot_top50 | surv_top50) else np.nan,
        "survival_high_prior_original_edge_mean_frequency": float(surv_high_prior["survival_bootstrap_frequency"].mean()) if not surv_high_prior.empty else np.nan,
        "survival_high_prior_original_edges": int(len(surv_high_prior)),
        "interpretation": "Fast fixed-gene score-layer bootstrap; it assesses whether selected support edges persist under train-sample resampling, without rerunning the full SPOT optimizer.",
    }
    (out_dir / "bootstrap_manifest.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def mean_sd(series: pd.Series) -> str:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return ""
    return f"{vals.mean():.4f} +/- {vals.std(ddof=1):.4f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cohorts", default="KIRC,BRCA")
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--top-edges", type=int, default=150)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort in [x.strip() for x in args.cohorts.split(",") if x.strip()]:
        rows.append(run_cohort(args.root, args.out, cohort, args.n_bootstrap, args.top_edges, args.seed))
        pd.DataFrame(rows).to_csv(args.out / "bootstrap_stability_summary.csv", index=False, encoding="utf-8-sig")

    summary = pd.DataFrame(rows)
    if not summary.empty:
        mean_row = {
            "cohort": "mean +/- sd",
            "n_bootstrap": int(args.n_bootstrap),
            "spot_original_edge_mean_frequency": mean_sd(summary["spot_original_edge_mean_frequency"]),
            "survival_original_edge_mean_frequency": mean_sd(summary["survival_original_edge_mean_frequency"]),
            "spot_top50_stable_edges_mean_frequency": mean_sd(summary["spot_top50_stable_edges_mean_frequency"]),
            "survival_top50_stable_edges_mean_frequency": mean_sd(summary["survival_top50_stable_edges_mean_frequency"]),
            "top50_stable_edge_jaccard": mean_sd(summary["top50_stable_edge_jaccard"]),
            "survival_high_prior_original_edge_mean_frequency": mean_sd(summary["survival_high_prior_original_edge_mean_frequency"]),
        }
        pd.concat([summary, pd.DataFrame([mean_row])], ignore_index=True).to_csv(
            args.out / "bootstrap_stability_summary_with_mean_sd.csv",
            index=False,
            encoding="utf-8-sig",
        )
    print(args.out)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
