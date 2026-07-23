import argparse
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import ensure_dir, load_true_graph_edges, module_edge_metrics, skeleton_metrics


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
        columns=["method", "graph_id", "regime", "failure_message", "traceback"],
    ).to_csv(failure_path, index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frozen-root", default="frozen_spot_baseline")
    p.add_argument("--survival-dir", default="synthetic_results/survival_data")
    p.add_argument("--out-dir", default="synthetic_results/raw")
    p.add_argument("--node-class", default="large")
    p.add_argument("--graph-count", type=int, default=10)
    p.add_argument("--regimes", nargs="+", default=["module_aligned", "random_gene", "null", "shuffled", "misleading", "weak_signal", "dispersed_gene"])
    args = p.parse_args()
    out = Path(args.out_dir)
    ensure_dir(out)
    raw_path = out / "phenotype_node_baseline_raw.csv"
    failure_path = out / "phenotype_node_baseline_failures.csv"
    method = "phenotype_node_pseudo_outcome"
    target_graphs = {f"{args.node_class}_{idx}" for idx in range(args.graph_count)}
    target_regimes = set(args.regimes)
    rows = [
        row for row in read_records(raw_path)
        if str(row.get("graph_id")) in target_graphs
        and str(row.get("regime")) in target_regimes
    ]
    failures = [
        row for row in read_records(failure_path)
        if str(row.get("graph_id")) in target_graphs
        and str(row.get("regime")) in target_regimes
    ]
    completed = {
        (str(row["graph_id"]), str(row["regime"])) for row in rows
    }
    expected = {
        (gid, regime) for gid in target_graphs for regime in args.regimes
    }
    current_failures = 0
    for idx in range(args.graph_count):
        gid = f"{args.node_class}_{idx}"
        g_path = Path(args.frozen_root) / "data" / "test" / gid
        for regime in args.regimes:
            key = (gid, regime)
            if key in completed:
                print(f"reusing phenotype graph_id={gid} regime={regime}", flush=True)
                continue
            try:
                import json
                X = np.load(g_path / "X.npy")
                true_edges, _, _, d = load_true_graph_edges(g_path)
                sdir = Path(args.survival_dir) / regime / gid
                meta = json.loads((sdir / "survival_metadata.json").read_text(encoding="utf-8"))
                time = np.load(sdir / "survival_time.npy")
                event = np.load(sdir / "survival_event.npy")
                pseudo = event.astype(float) - np.log1p(time)
                corr = np.array([0 if X[:, j].std() == 0 else abs(np.corrcoef(X[:, j], pseudo)[0, 1]) for j in range(X.shape[1])])
                corr = np.nan_to_num(corr)
                top = set(np.argsort(-corr)[: max(2, min(10, d))].tolist())
                pred = {(i, j) for i in top for j in top if i < j}
                rec = skeleton_metrics(pred, true_edges)
                rec.update(module_edge_metrics(pred, true_edges, meta.get("hidden_module", []), d))
                rec.update({"method": method, "graph_id": gid, "g": idx, "regime": regime})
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
                    if (str(item.get("graph_id")), str(item.get("regime"))) != key
                ]
                write_progress(raw_path, failure_path, rows, failures)
                print(f"saved phenotype graph_id={gid} regime={regime}", flush=True)
            except Exception as exc:
                current_failures += 1
                failures = [
                    item for item in failures
                    if (str(item.get("graph_id")), str(item.get("regime"))) != key
                ]
                failures.append({
                    "method": method,
                    "graph_id": gid,
                    "regime": regime,
                    "failure_message": str(exc),
                    "traceback": traceback.format_exc(),
                })
                write_progress(raw_path, failure_path, rows, failures)
                print(f"failed phenotype graph_id={gid} regime={regime}: {exc}", flush=True)
    report = Path("synthetic_results/reports/phenotype_node_baseline_report.md")
    ensure_dir(report.parent)
    report.write_text(
        "# Phenotype-Node Baseline\n\n"
        "This conservative approximation converts censored survival into an event/time pseudo-outcome and selects genes associated with that pseudo-node. "
        "Censored survival is not naturally comparable to adding a standard observed node, so these results should be interpreted as a weak baseline rather than a causal discovery method for survival data.\n",
        encoding="utf-8",
    )
    print(f"phenotype rows={len(rows)}")
    missing = expected - completed
    if current_failures or missing:
        raise SystemExit(
            f"Phenotype baseline incomplete: current_failures={current_failures}, "
            f"missing={len(missing)}. Saved rows are reusable."
        )


if __name__ == "__main__":
    main()
