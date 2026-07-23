from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import dill
import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat


METRICS = [
    "pag_f1", "pag_tpr", "pag_fdr",
    "skl_f1", "skl_tpr", "skl_fdr",
    "arrowhead_f1", "arrowhead_tpr", "arrowhead_fdr",
    "tail_f1", "tail_tpr", "tail_fdr",
]
METHODS = ("ICD", "M3HC", "GPS")
FAILURE_COLUMNS = [
    "method", "graph_id", "status", "elapsed_seconds", "message", "log_path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root",
        default=str(Path.cwd()),
    )
    parser.add_argument("--node-class", default="large")
    parser.add_argument("--graph-count", type=int, default=10)
    parser.add_argument("--methods", default="ICD,M3HC,GPS")
    parser.add_argument("--ci-alpha", type=float, default=0.05)
    parser.add_argument("--icd-timeout", type=int, default=7200)
    parser.add_argument("--m3hc-timeout", type=int, default=14400)
    parser.add_argument("--gps-timeout", type=int, default=14400)
    parser.add_argument("--out-dir", default="synthetic_results/official_table2_rerun")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--graph-id")
    parser.add_argument("--result-json")
    return parser.parse_args()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def required_paths(repo: Path, helper_root: Path) -> dict[str, Path]:
    vendor = repo / "third_party" / "table2_official"
    return {
        "frozen": repo / "frozen_spot_baseline",
        "icd": vendor / "causality-lab" / "causal_discovery_algs" / "icd.py",
        "m3hc": vendor / "M3HC" / "MMMHC_sim.m",
        "gps": vendor / "gps_uai2022" / "Run_GPS.m",
        "m3hc_helper": helper_root / "matlab" / "run_m3hc_spot.m",
        "gps_helper": helper_root / "matlab" / "run_gps_spot.m",
        "matlab": Path(r"C:\Program Files\MATLAB\R2025a\bin\matlab.exe"),
    }


def preflight(repo: Path, helper_root: Path, graph_ids: list[str]) -> dict[str, str]:
    paths = required_paths(repo, helper_root)
    missing = [f"{name}={path}" for name, path in paths.items() if not path.exists()]
    for graph_id in graph_ids:
        graph_path = paths["frozen"] / "data" / "test" / graph_id
        for filename in ("X.npy", "cpag.pkl"):
            candidate = graph_path / filename
            if not candidate.exists():
                missing.append(str(candidate))
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))

    from causal_discovery_algs.icd import LearnStructICD  # noqa: F401
    from causal_discovery_utils.cond_indep_tests import CondIndepParCorr  # noqa: F401

    return {name: str(path.resolve()) for name, path in paths.items()}


def pag_matrix_to_graph(matrix: np.ndarray, convention: str):
    from causallearn.graph.Edge import Edge
    from causallearn.graph.Endpoint import Endpoint
    from causallearn.graph.GeneralGraph import GeneralGraph
    from causallearn.graph.GraphNode import GraphNode

    matrix = np.asarray(matrix, dtype=int)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"PAG matrix must be square, got {matrix.shape}")

    if convention == "target_circle_arrow_tail":
        endpoint_map = {1: Endpoint.CIRCLE, 2: Endpoint.ARROW, 3: Endpoint.TAIL}

        def endpoint_codes(i: int, j: int) -> tuple[int, int]:
            return int(matrix[j, i]), int(matrix[i, j])
    elif convention == "source_tail_arrow_circle":
        endpoint_map = {1: Endpoint.TAIL, 2: Endpoint.ARROW, 3: Endpoint.CIRCLE}

        def endpoint_codes(i: int, j: int) -> tuple[int, int]:
            return int(matrix[i, j]), int(matrix[j, i])
    else:
        raise ValueError(f"Unknown PAG convention: {convention}")

    nodes = [GraphNode(f"X{i + 1}") for i in range(matrix.shape[0])]
    graph = GeneralGraph(nodes)
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[1]):
            code_i, code_j = endpoint_codes(i, j)
            if code_i == 0 and code_j == 0:
                continue
            if code_i not in endpoint_map or code_j not in endpoint_map:
                raise ValueError(
                    f"Invalid/incomplete PAG edge ({i}, {j}): {code_i}, {code_j}"
                )
            graph.add_edge(Edge(nodes[i], nodes[j], endpoint_map[code_i], endpoint_map[code_j]))
    return graph


def standardize_metrics(raw: dict) -> dict[str, float]:
    aliases = {
        "pag_f1": "f1", "pag_tpr": "recall", "pag_fdr": "fdr",
        "skl_f1": "skl_f1", "skl_tpr": "skl_recall", "skl_fdr": "skl_fdr",
        "arrowhead_f1": "arrowhead_f1",
        "arrowhead_tpr": "arrowhead_recall",
        "arrowhead_fdr": "arrowhead_fdr",
        "tail_f1": "tail_f1", "tail_tpr": "tail_recall", "tail_fdr": "tail_fdr",
    }
    output = {target: float(raw[source]) for target, source in aliases.items()}
    bad = [key for key, value in output.items() if not np.isfinite(value)]
    if bad:
        raise ValueError("Non-finite metrics: " + ", ".join(bad))
    return output


def matlab_quote(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def run_matlab_method(
    repo: Path,
    helper_root: Path,
    method: str,
    x: np.ndarray,
) -> np.ndarray:
    paths = required_paths(repo, helper_root)
    source = paths["m3hc"].parent if method == "M3HC" else paths["gps"].parent
    helper_name = "run_m3hc_spot" if method == "M3HC" else "run_gps_spot"
    with tempfile.TemporaryDirectory(prefix=f"spot_{method.lower()}_") as temp_dir:
        temp = Path(temp_dir)
        input_path = temp / "input.mat"
        output_path = temp / "output.mat"
        savemat(input_path, {"X": np.asarray(x, dtype=float)}, do_compression=False)
        expression = (
            f"addpath(genpath('{matlab_quote(source)}'));"
            f"addpath('{matlab_quote(helper_root / 'matlab')}');"
            f"{helper_name}('{matlab_quote(input_path)}','{matlab_quote(output_path)}')"
        )
        completed = subprocess.run(
            [str(paths["matlab"]), "-singleCompThread", "-batch", expression],
            cwd=str(repo),
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"MATLAB exited with code {completed.returncode}")
        if not output_path.exists():
            raise FileNotFoundError(f"MATLAB did not create {output_path}")
        payload = loadmat(output_path)
        if "P" not in payload:
            raise KeyError("MATLAB output does not contain P")
        return np.asarray(payload["P"], dtype=int)


def worker(args: argparse.Namespace) -> int:
    if not args.method or not args.graph_id or not args.result_json:
        raise ValueError("Worker requires --method, --graph-id and --result-json")
    repo = Path(args.repo_root).resolve()
    helper_root = Path(__file__).resolve().parent
    graph_path = repo / "frozen_spot_baseline" / "data" / "test" / args.graph_id
    started = time.perf_counter()
    x = np.load(graph_path / "X.npy")

    if args.method == "ICD":
        from causal_discovery_algs.icd import LearnStructICD
        from causal_discovery_utils.cond_indep_tests import CondIndepParCorr

        nodes = set(range(x.shape[1]))
        ci_test = CondIndepParCorr(
            threshold=args.ci_alpha,
            dataset=x,
            use_cache=True,
        )
        learner = LearnStructICD(
            nodes,
            ci_test,
            is_selection_bias=False,
            is_tail_completeness=True,
        )
        learner.learn_structure()
        estimated = pag_matrix_to_graph(
            learner.graph.get_adj_mat(), "target_circle_arrow_tail"
        )
    elif args.method == "M3HC":
        estimated = pag_matrix_to_graph(
            run_matlab_method(repo, helper_root, args.method, x),
            "target_circle_arrow_tail",
        )
    else:
        estimated = pag_matrix_to_graph(
            run_matlab_method(repo, helper_root, args.method, x),
            "source_tail_arrow_circle",
        )

    with (graph_path / "cpag.pkl").open("rb") as handle:
        truth = dill.load(handle)

    sys.path.insert(0, str(repo))
    from utils.graph import compare_pag

    metrics = standardize_metrics(
        compare_pag(estimated.get_graph_edges(), truth.get_graph_edges())
    )
    payload = {
        "method": args.method,
        "graph_id": args.graph_id,
        "ci_alpha": args.ci_alpha if args.method == "ICD" else np.nan,
        "elapsed_seconds": time.perf_counter() - started,
        **metrics,
    }
    atomic_json(payload, Path(args.result_json))
    print(json.dumps(payload), flush=True)
    return 0


def read_csv(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path)


def save_outputs(out: Path, rows: pd.DataFrame, failures: pd.DataFrame, graph_count: int) -> None:
    atomic_csv(rows, out / "official_missing_baselines_raw.csv")
    atomic_csv(failures, out / "official_missing_baselines_failures.csv")
    if rows.empty:
        return
    summary = rows.groupby("method", sort=False)[METRICS].agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary["failed_datasets"] = graph_count - summary["pag_f1_count"]
    atomic_csv(summary, out / "official_missing_baselines_summary.csv")

    table_metrics = [
        "pag_f1", "pag_tpr", "pag_fdr",
        "skl_f1", "skl_tpr", "skl_fdr",
        "arrowhead_f1", "arrowhead_tpr", "arrowhead_fdr",
        "tail_f1", "tail_tpr", "tail_fdr",
    ]
    paper_rows = []
    for method, group in rows.groupby("method", sort=False):
        record = {"method": method}
        for metric in table_metrics:
            record[metric] = f"{group[metric].mean():.4f} +/- {group[metric].std(ddof=1):.4f}"
        record["failed_datasets"] = f"{graph_count - len(group)}/{graph_count}"
        paper_rows.append(record)
    atomic_csv(pd.DataFrame(paper_rows), out / "official_missing_baselines_paper_table.csv")


def terminate_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        process.kill()


def run_one(command: list[str], log_path: Path, result_path: Path, timeout: int) -> tuple[str, float, str]:
    started = time.perf_counter()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
        try:
            return_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            terminate_tree(process)
            return "timeout", time.perf_counter() - started, f"Exceeded {timeout} seconds"
    elapsed = time.perf_counter() - started
    if return_code != 0:
        return "failed", elapsed, f"Worker exited with code {return_code}"
    if not result_path.exists():
        return "failed", elapsed, "Worker exited successfully but produced no result JSON"
    return "ok", elapsed, ""


def main(args: argparse.Namespace) -> int:
    if args.worker:
        return worker(args)

    repo = Path(args.repo_root).resolve()
    helper_root = Path(__file__).resolve().parent
    methods = [item.strip().upper() for item in args.methods.split(",") if item.strip()]
    invalid = sorted(set(methods) - set(METHODS))
    if invalid:
        raise ValueError(f"Unknown methods: {invalid}")
    graph_ids = [f"{args.node_class}_{index}" for index in range(args.graph_count)]
    paths = preflight(repo, helper_root, graph_ids)
    print("PREFLIGHT_OK", flush=True)
    for key, value in paths.items():
        print(f"{key}={value}", flush=True)
    if args.preflight:
        return 0

    out = Path(args.out_dir)
    if not out.is_absolute():
        out = repo / out
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "official_missing_baselines_raw.csv"
    failure_path = out / "official_missing_baselines_failures.csv"
    rows = read_csv(raw_path)
    failures = read_csv(failure_path, FAILURE_COLUMNS)
    if args.force:
        rows = rows[~rows.get("method", pd.Series(dtype=str)).isin(methods)] if not rows.empty else rows
        failures = failures[~failures.get("method", pd.Series(dtype=str)).isin(methods)] if not failures.empty else failures

    completed = set()
    if not rows.empty:
        completed = set(zip(rows["method"].astype(str), rows["graph_id"].astype(str)))

    timeout_map = {
        "ICD": args.icd_timeout,
        "M3HC": args.m3hc_timeout,
        "GPS": args.gps_timeout,
    }
    config = {
        "created_at": pd.Timestamp.now().isoformat(),
        "repo_root": str(repo),
        "methods": methods,
        "graphs": graph_ids,
        "ci_alpha": args.ci_alpha,
        "timeouts_seconds": timeout_map,
        "m3hc": {
            "max_conditioning_set": 10,
            "threshold": 0.05,
            "tolerance": 0.01,
            "tabu_size": 100,
            "skeleton": "MMPC",
        },
        "gps": {
            "score": "MML",
            "ricf_tolerance": 1e-6,
            "run_type": "baseline",
            "start_graph": "empty",
        },
    }
    atomic_json(config, out / "official_missing_baselines_config.json")

    for method in methods:
        for graph_id in graph_ids:
            key = (method, graph_id)
            if key in completed:
                print(f"SKIP completed method={method} graph_id={graph_id}", flush=True)
                continue
            result_path = out / "worker_results" / f"{method}_{graph_id}.json"
            if result_path.exists():
                result_path.unlink()
            log_path = out / "logs" / f"{method}_{graph_id}.log"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--repo-root", str(repo),
                "--method", method,
                "--graph-id", graph_id,
                "--ci-alpha", str(args.ci_alpha),
                "--result-json", str(result_path),
            ]
            print(
                f"START method={method} graph_id={graph_id} timeout={timeout_map[method]}",
                flush=True,
            )
            status, elapsed, message = run_one(
                command, log_path, result_path, timeout_map[method]
            )
            failures = failures[
                ~(
                    (failures.get("method", pd.Series(dtype=str)).astype(str) == method)
                    & (failures.get("graph_id", pd.Series(dtype=str)).astype(str) == graph_id)
                )
            ] if not failures.empty else failures
            if status == "ok":
                record = json.loads(result_path.read_text(encoding="utf-8"))
                rows = pd.concat([rows, pd.DataFrame([record])], ignore_index=True)
                completed.add(key)
                print(
                    f"SAVED method={method} graph_id={graph_id} elapsed_min={elapsed / 60:.2f}",
                    flush=True,
                )
            else:
                failure = {
                    "method": method,
                    "graph_id": graph_id,
                    "status": status,
                    "elapsed_seconds": elapsed,
                    "message": message,
                    "log_path": str(log_path),
                }
                failures = pd.concat([failures, pd.DataFrame([failure])], ignore_index=True)
                print(
                    f"CONTINUE_AFTER_{status.upper()} method={method} graph_id={graph_id} "
                    f"elapsed_min={elapsed / 60:.2f} log={log_path}",
                    flush=True,
                )
            save_outputs(out, rows, failures, args.graph_count)

    save_outputs(out, rows, failures, args.graph_count)
    print(f"DONE rows={len(rows)} failures={len(failures)} out={out}", flush=True)
    return 0 if failures.empty else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main(parse_args()))
    except Exception:
        traceback.print_exc()
        raise
