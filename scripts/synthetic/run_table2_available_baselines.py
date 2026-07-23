import argparse
import importlib
import os
import sys
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from metrics import ensure_dir


METHODS = [
    ("FCI", "baselines.fci", "end2end_fci_test", "spot_paper"),
    ("RFCI", "baselines.rfci", "rfci", "spot_paper"),
    ("ABIC_original_dcd", "baselines.original_dcd", "original_dcd_test", "spot_paper"),
    ("GFCI", "baselines.gfci", "gfci", "additional_repo"),
    ("GES", "baselines.ges", "end2end_ges_test", "additional_repo"),
]

FINAL_METRICS = [
    "pag_f1", "pag_tpr", "pag_fdr",
    "skl_f1", "skl_tpr", "skl_fdr",
    "arrowhead_f1", "arrowhead_tpr", "arrowhead_fdr",
    "tail_f1", "tail_tpr", "tail_fdr",
]

FAILURE_COLUMNS = [
    "method", "section", "graph_id", "failure_message", "traceback",
]


def standardize_spot_metrics(record):
    record = dict(record)
    aliases = {
        "pag_f1": "f1", "pag_tpr": "recall", "pag_fdr": "fdr",
        "skl_f1": "skl_f1", "skl_tpr": "skl_recall", "skl_fdr": "skl_fdr",
        "arrowhead_f1": "arrowhead_f1",
        "arrowhead_tpr": "arrowhead_recall",
        "arrowhead_fdr": "arrowhead_fdr",
        "tail_f1": "tail_f1", "tail_tpr": "tail_recall",
        "tail_fdr": "tail_fdr",
    }
    for target, source in aliases.items():
        record[target] = record.get(source, float("nan"))
    return record



def run_method(method, module_name, func_name, g_path):
    if not module_name:
        raise NotImplementedError(f"{method} wrapper is unavailable in this repository")
    mod = importlib.import_module(module_name)
    fn = getattr(mod, func_name)
    return fn(str(g_path), False)


def _read_records(path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        return pd.read_csv(path).to_dict("records")
    except pd.errors.EmptyDataError:
        return []


def _write_outputs(out, rows, failures):
    """Persist every completed graph immediately and keep summaries current."""
    pd.DataFrame(rows).to_csv(out / "available_baselines_raw.csv", index=False)
    pd.DataFrame(failures, columns=FAILURE_COLUMNS).to_csv(
        out / "available_baselines_failures.csv", index=False
    )

    summary_dir = Path("synthetic_results/summary")
    ensure_dir(summary_dir)
    df = pd.DataFrame(rows)
    if not df.empty:
        metrics = [metric for metric in FINAL_METRICS if metric in df.columns]
        summary = df.groupby(["section", "method"], dropna=False)[metrics].agg(
            ["mean", "std", "count"]
        )
        summary.columns = [
            f"{metric}_{stat}"
            for metric, stat in summary.columns.to_flat_index()
        ]
        summary.reset_index().to_csv(
            summary_dir / "available_baselines_summary.csv", index=False
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frozen-root", default="frozen_spot_baseline")
    p.add_argument("--out-dir", default="synthetic_results/raw")
    p.add_argument("--node-class", default="large")
    p.add_argument("--graph-count", type=int, default=10)
    args = p.parse_args()
    out = Path(args.out_dir)
    ensure_dir(out)
    frozen = Path(args.frozen_root)
    raw_path = out / "available_baselines_raw.csv"
    failure_path = out / "available_baselines_failures.csv"
    target_methods = {method for method, *_ in METHODS}
    target_graphs = {f"{args.node_class}_{idx}" for idx in range(args.graph_count)}
    rows = [
        row for row in _read_records(raw_path)
        if str(row.get("method")) in target_methods | {"Frozen original SPOT"}
        and str(row.get("graph_id")) in target_graphs
    ]
    failures = [
        row for row in _read_records(failure_path)
        if str(row.get("method")) in target_methods
        and str(row.get("graph_id")) in target_graphs
    ]
    completed = {
        (str(row.get("method")), str(row.get("graph_id")))
        for row in rows
    }

    spot = pd.read_csv(frozen / "table2_spot_baseline.csv")
    for idx, rec in spot.head(args.graph_count).iterrows():
        row = standardize_spot_metrics(rec.to_dict())
        row.update({"method": "Frozen original SPOT", "section": "frozen_original_spot", "graph_id": f"{args.node_class}_{int(rec.get('g', idx))}"})
        key = (row["method"], row["graph_id"])
        if key not in completed:
            rows.append(row)
            completed.add(key)
            _write_outputs(out, rows, failures)

    lightweight = os.environ.get("SURVIVAL_SPOT_LIGHTWEIGHT_SMOKE") == "1"
    for method, module_name, func_name, section in METHODS:
        for idx in range(args.graph_count):
            gid = f"{args.node_class}_{idx}"
            key = (method, gid)
            if key in completed:
                print(f"reusing method={method} graph_id={gid}", flush=True)
                continue
            g_path = frozen / "data" / "test" / gid
            try:
                if lightweight and method in {"ABIC_original_dcd", "GFCI", "GES"}:
                    raise RuntimeError("Skipped in lightweight smoke; run full pipeline for this baseline.")
                result = standardize_spot_metrics(
                    run_method(method, module_name, func_name, g_path)
                )
                nonfinite = [
                    metric for metric in FINAL_METRICS
                    if pd.isna(result.get(metric))
                ]
                if nonfinite:
                    raise ValueError(
                        "Required final metrics are missing/non-finite: "
                        + ", ".join(nonfinite)
                    )
                result.update({"method": method, "section": section, "graph_id": gid, "g": idx})
                rows.append(result)
                completed.add(key)
                failures = [
                    item for item in failures
                    if (str(item.get("method")), str(item.get("graph_id"))) != key
                ]
                _write_outputs(out, rows, failures)
                print(f"saved method={method} graph_id={gid}", flush=True)
            except Exception as exc:
                failures = [
                    item for item in failures
                    if (str(item.get("method")), str(item.get("graph_id"))) != key
                ]
                failures.append({
                    "method": method,
                    "section": section,
                    "graph_id": gid,
                    "failure_message": str(exc),
                    "traceback": traceback.format_exc(),
                })
                _write_outputs(out, rows, failures)
                print(
                    f"failed method={method} graph_id={gid}: {exc}",
                    flush=True,
                )

    report = Path("synthetic_results/reports/missing_methods_report.md")
    existing = report.read_text(encoding="utf-8") if report.exists() else "# Missing Methods\n"
    with open(report, "w", encoding="utf-8") as f:
        f.write(existing.rstrip() + "\n\n## Baseline Run Failures\n")
        for fail in failures:
            f.write(f"- {fail['method']} on {fail['graph_id']}: {fail['failure_message']}\n")
    print(f"baseline rows={len(rows)} failures={len(failures)}")
    if failures:
        raise SystemExit(
            f"{len(failures)} required baseline graph runs failed; "
            "rerun the same command to retry only failed/missing items."
        )


if __name__ == "__main__":
    main()
