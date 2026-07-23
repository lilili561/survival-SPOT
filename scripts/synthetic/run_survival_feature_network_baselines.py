import argparse
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import ensure_dir, load_true_graph_edges, module_edge_metrics, skeleton_metrics


def top_edges_from_scores(S, k):
    d = S.shape[0]
    pairs = [(i, j, float(S[i, j])) for i in range(d) for j in range(i + 1, d)]
    pairs.sort(key=lambda x: x[2], reverse=True)
    return {(i, j) for i, j, _ in pairs[:max(0, int(k))]}


def pearson_network(X, genes, k):
    C = np.abs(np.corrcoef(X.T))
    np.fill_diagonal(C, 0)
    mask = np.zeros_like(C)
    for i in genes:
        for j in genes:
            if i != j:
                mask[i, j] = C[i, j]
    return top_edges_from_scores(mask, k)


def edge_budget(default_k=20):
    p = Path("synthetic_results/raw/survival_spot_selected_alpha.csv")
    if p.exists():
        try:
            df = pd.read_csv(p)
            if "edge_count" in df and df["edge_count"].notna().any():
                return int(max(1, df["edge_count"].dropna().median()))
        except Exception:
            pass
    return default_k


def read_records(path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        return pd.read_csv(path).to_dict("records")
    except pd.errors.EmptyDataError:
        return []


def write_progress(raw_path, failure_path, rows, failures):
    pd.DataFrame(rows).to_csv(raw_path, index=False)
    pd.DataFrame(
        failures,
        columns=[
            "method", "graph_id", "regime", "failure_message", "traceback",
        ],
    ).to_csv(failure_path, index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frozen-root", default="frozen_spot_baseline")
    p.add_argument("--survival-dir", default="synthetic_results/survival_data")
    p.add_argument("--prior-dir", default="synthetic_results/priors")
    p.add_argument("--out-dir", default="synthetic_results/raw")
    p.add_argument("--node-class", default="large")
    p.add_argument("--graph-count", type=int, default=10)
    p.add_argument("--regimes", nargs="+", default=["module_aligned", "random_gene", "null", "shuffled", "misleading", "weak_signal", "dispersed_gene"])
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--methods", nargs="+", default=["cox_topk_pearson", "elasticnet_cox_pearson", "graphical_lasso", "cox_outer_product", "random_network"])
    p.add_argument("--edge-match-source", default="spot")
    args = p.parse_args()
    out = Path(args.out_dir)
    ensure_dir(out)
    raw_path = out / "survival_feature_network_baselines_raw.csv"
    failure_path = out / "survival_feature_network_baselines_failures.csv"
    target_graphs = {f"{args.node_class}_{idx}" for idx in range(args.graph_count)}
    target_methods = set(args.methods)
    target_regimes = set(args.regimes)
    rows = [
        row for row in read_records(raw_path)
        if str(row.get("graph_id")) in target_graphs
        and str(row.get("method")) in target_methods
        and str(row.get("regime")) in target_regimes
    ]
    failures = [
        row for row in read_records(failure_path)
        if str(row.get("graph_id")) in target_graphs
        and str(row.get("method")) in target_methods
        and str(row.get("regime")) in target_regimes
    ]
    completed = {
        (str(row["method"]), str(row["graph_id"]), str(row["regime"]))
        for row in rows
    }
    expected = {
        (method, gid, regime)
        for method in args.methods
        for gid in target_graphs
        for regime in args.regimes
    }
    current_failures = 0
    k_edges = edge_budget()
    for idx in range(args.graph_count):
        gid = f"{args.node_class}_{idx}"
        g_path = Path(args.frozen_root) / "data" / "test" / gid
        X = np.load(g_path / "X.npy")
        true_edges, _, _, d = load_true_graph_edges(g_path)
        for regime in args.regimes:
            import json
            meta = json.loads((Path(args.survival_dir) / regime / gid / "survival_metadata.json").read_text(encoding="utf-8"))
            module = meta.get("hidden_module", [])
            cox = pd.read_csv(Path(args.prior_dir) / regime / gid / "raw_cox_prior" / "cox_scores.csv")
            scores = cox["score"].fillna(0).to_numpy()
            top_genes = np.argsort(-scores)[: args.top_k].tolist()
            for method in args.methods:
                key = (method, gid, regime)
                if key in completed:
                    print(f"reusing method={method} graph_id={gid} regime={regime}", flush=True)
                    continue
                try:
                    if method == "cox_topk_pearson" or method == "elasticnet_cox_pearson":
                        pred = pearson_network(X, top_genes, k_edges)
                    elif method == "cox_outer_product":
                        S = np.load(Path(args.prior_dir) / regime / gid / "raw_cox_prior" / "survival_prior.npy")
                        pred = top_edges_from_scores(S, k_edges)
                    elif method == "random_network":
                        rng = np.random.default_rng(123 + idx)
                        pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
                        pick = rng.choice(len(pairs), size=min(k_edges, len(pairs)), replace=False)
                        pred = {pairs[i] for i in pick}
                    elif method == "graphical_lasso":
                        from sklearn.covariance import GraphicalLasso
                        scale = X.std(axis=0)
                        scale[scale == 0] = 1.0
                        standardized = (X - X.mean(axis=0)) / scale
                        last_error = None
                        gl = None
                        # Fixed, deterministic fallback sequence for numerical
                        # stability; the first successful alpha is recorded.
                        for gl_alpha in [0.1, 0.2, 0.5, 1.0]:
                            try:
                                gl = GraphicalLasso(
                                    alpha=gl_alpha, max_iter=300, tol=1e-4
                                ).fit(standardized)
                                if (
                                    np.isfinite(gl.precision_).all()
                                    and int(getattr(gl, "n_iter_", 300)) < 300
                                ):
                                    break
                                last_error = RuntimeError(
                                    f"non-finite or non-converged at alpha={gl_alpha}"
                                )
                                gl = None
                            except (FloatingPointError, ValueError) as exc:
                                last_error = exc
                                gl = None
                        if gl is None:
                            raise RuntimeError(
                                f"GraphicalLasso failed after fixed alpha fallback: {last_error}"
                            )
                        pred = top_edges_from_scores(np.abs(gl.precision_), k_edges)
                    else:
                        raise ValueError(f"unknown method {method}")
                    rec = skeleton_metrics(pred, true_edges)
                    rec.update(module_edge_metrics(pred, true_edges, module, d))
                    rec.update({"method": method, "graph_id": gid, "g": idx, "regime": regime, "directional_metrics": "NA for undirected feature-selection network"})
                    if method == "graphical_lasso":
                        rec["graphical_lasso_alpha"] = gl_alpha
                    required = [
                        "f1", "recall", "fdr",
                        "module_edge_f1", "module_edge_recall", "module_edge_fdr",
                    ]
                    invalid = [
                        metric for metric in required
                        if not np.isfinite(float(rec.get(metric, np.nan)))
                    ]
                    if invalid:
                        raise ValueError(
                            "Missing/non-finite metrics: " + ", ".join(invalid)
                        )
                    rows.append(rec)
                    completed.add(key)
                    failures = [
                        item for item in failures
                        if (
                            str(item.get("method")),
                            str(item.get("graph_id")),
                            str(item.get("regime")),
                        ) != key
                    ]
                    write_progress(raw_path, failure_path, rows, failures)
                    print(f"saved method={method} graph_id={gid} regime={regime}", flush=True)
                except Exception as exc:
                    current_failures += 1
                    failures = [
                        item for item in failures
                        if (
                            str(item.get("method")),
                            str(item.get("graph_id")),
                            str(item.get("regime")),
                        ) != key
                    ]
                    failures.append({"method": method, "graph_id": gid, "regime": regime, "failure_message": str(exc), "traceback": traceback.format_exc()})
                    write_progress(raw_path, failure_path, rows, failures)
                    print(f"failed method={method} graph_id={gid} regime={regime}: {exc}", flush=True)
    summary_dir = Path("synthetic_results/summary")
    ensure_dir(summary_dir)
    if rows:
        pd.DataFrame(rows).groupby(["regime", "method"]).mean(numeric_only=True).reset_index().to_csv(summary_dir / "survival_feature_network_baselines_summary.csv", index=False)
    print(f"feature baseline rows={len(rows)} failures={len(failures)}")
    missing = expected - completed
    if current_failures or missing:
        raise SystemExit(
            f"Feature-network baselines incomplete: current_failures="
            f"{current_failures}, missing={len(missing)}. Saved rows are reusable."
        )


if __name__ == "__main__":
    main()
