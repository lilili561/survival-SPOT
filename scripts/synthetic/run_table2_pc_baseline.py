import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import dill
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc


FINAL_METRICS = [
    "pag_f1",
    "pag_tpr",
    "pag_fdr",
    "skl_f1",
    "skl_tpr",
    "skl_fdr",
    "arrowhead_f1",
    "arrowhead_tpr",
    "arrowhead_fdr",
    "tail_f1",
    "tail_tpr",
    "tail_fdr",
]

FAILURE_COLUMNS = [
    "method",
    "section",
    "graph_id",
    "failure_message",
    "traceback",
]


def ensure_repo_imports(repo):
    repo = Path(repo).resolve()
    for entry in [repo, repo / "scripts" / "synthetic"]:
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def read_records(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        return pd.read_csv(path).to_dict("records")
    except pd.errors.EmptyDataError:
        return []


def standardize_metrics(record):
    record = dict(record)
    aliases = {
        "pag_f1": "f1",
        "pag_tpr": "recall",
        "pag_fdr": "fdr",
        "skl_tpr": "skl_recall",
        "arrowhead_tpr": "arrowhead_recall",
        "tail_tpr": "tail_recall",
    }
    for target, source in aliases.items():
        if target not in record:
            record[target] = record.get(source, float("nan"))
    return record


def write_outputs(out, rows, failures):
    out = Path(out)
    ensure_dir(out)
    pd.DataFrame(rows).to_csv(out / "pc_baseline_raw.csv", index=False)
    pd.DataFrame(failures, columns=FAILURE_COLUMNS).to_csv(
        out / "pc_baseline_failures.csv", index=False
    )

    summary_dir = out.parent / "summary"
    ensure_dir(summary_dir)
    df = pd.DataFrame(rows)
    if not df.empty:
        metrics = [metric for metric in FINAL_METRICS if metric in df.columns]
        summary = df.groupby(["section", "method"], dropna=False)[metrics].agg(
            ["mean", "std", "count"]
        )
        summary.columns = [
            f"{metric}_{stat}" for metric, stat in summary.columns.to_flat_index()
        ]
        summary.reset_index().to_csv(summary_dir / "pc_baseline_summary.csv", index=False)

    pd.DataFrame(failures, columns=FAILURE_COLUMNS).to_csv(
        summary_dir / "pc_baseline_failures_latest.csv", index=False
    )


def run_pc_worker(queue, repo, graph_path, alpha):
    try:
        ensure_repo_imports(repo)
        from learn.gen_feature import Dataset
        from utils.graph import compare_pag

        dataset = Dataset(str(graph_path))
        graph = pc(
            dataset.X,
            alpha=alpha,
            indep_test="fisherz",
            stable=True,
            uc_rule=0,
            uc_priority=2,
            verbose=False,
            show_progress=False,
        ).G
        with open(Path(graph_path) / "cpag.pkl", "rb") as f:
            cpag = dill.load(f)
        record = compare_pag(graph.get_graph_edges(), cpag.get_graph_edges())
        queue.put({"ok": True, "record": record})
    except BaseException:
        queue.put({"ok": False, "traceback": traceback.format_exc()})


def run_with_timeout(repo, graph_path, alpha, timeout_seconds):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=run_pc_worker, args=(queue, repo, graph_path, alpha))
    proc.start()
    proc.join(timeout_seconds)
    if proc.is_alive():
        proc.terminate()
        proc.join(30)
        raise TimeoutError(f"PC exceeded timeout_seconds={timeout_seconds}")
    if queue.empty():
        raise RuntimeError(f"PC worker exited without a result; exitcode={proc.exitcode}")
    payload = queue.get()
    if not payload.get("ok"):
        raise RuntimeError(payload.get("traceback", "unknown PC failure"))
    return payload["record"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=".")
    parser.add_argument("--frozen-root", default="frozen_spot_baseline")
    parser.add_argument("--out-dir", default="synthetic_results/raw")
    parser.add_argument("--node-class", default="large")
    parser.add_argument("--graph-count", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    os.chdir(repo)
    ensure_repo_imports(repo)
    out = Path(args.out_dir)
    ensure_dir(out)
    frozen = Path(args.frozen_root)

    rows = [
        row
        for row in read_records(out / "pc_baseline_raw.csv")
        if str(row.get("graph_id")).startswith(f"{args.node_class}_")
        and str(row.get("method")) == "PC"
    ]
    failures = [
        row
        for row in read_records(out / "pc_baseline_failures.csv")
        if str(row.get("graph_id")).startswith(f"{args.node_class}_")
        and str(row.get("method")) == "PC"
    ]
    completed = {(str(row.get("method")), str(row.get("graph_id"))) for row in rows}

    for idx in range(args.graph_count):
        gid = f"{args.node_class}_{idx}"
        key = ("PC", gid)
        if key in completed:
            print(f"reusing method=PC graph_id={gid}", flush=True)
            continue

        graph_path = frozen / "data" / "test" / gid
        started = time.time()
        try:
            record = standardize_metrics(
                run_with_timeout(repo, graph_path, args.alpha, args.timeout_seconds)
            )
            missing = [metric for metric in FINAL_METRICS if pd.isna(record.get(metric))]
            if missing:
                raise ValueError(
                    "Required final metrics are missing/non-finite: "
                    + ", ".join(missing)
                )
            record.update(
                {
                    "method": "PC",
                    "section": "additional_causal_sufficiency",
                    "graph_id": gid,
                    "g": idx,
                    "pc_alpha": args.alpha,
                    "runtime_sec": time.time() - started,
                }
            )
            rows.append(record)
            completed.add(key)
            failures = [
                item
                for item in failures
                if (str(item.get("method")), str(item.get("graph_id"))) != key
            ]
            write_outputs(out, rows, failures)
            print(f"saved method=PC graph_id={gid}", flush=True)
        except BaseException as exc:
            failures = [
                item
                for item in failures
                if (str(item.get("method")), str(item.get("graph_id"))) != key
            ]
            failures.append(
                {
                    "method": "PC",
                    "section": "additional_causal_sufficiency",
                    "graph_id": gid,
                    "failure_message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            write_outputs(out, rows, failures)
            print(f"failed method=PC graph_id={gid}: {exc}", flush=True)

    print(f"pc rows={len(rows)} failures={len(failures)}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
