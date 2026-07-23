import argparse
import csv
import dill
import json
import os
import pickle
import random
import sys
import time
import traceback
from pathlib import Path

from safe_import_paths import ensure_safe_import_paths

ensure_safe_import_paths()

import PIL
from PIL import Image

print("PIL_PATH=", PIL.__file__)
print("IMAGE_PATH=", Image.__file__)
_pil_path = str(Path(PIL.__file__).resolve()).lower()
if "documents\\codex" in _pil_path or "pydeps\\pil" in _pil_path:
    raise RuntimeError(
        "Unsafe Pillow import: PIL resolved to pydeps instead of the active Conda "
        f"environment: {PIL.__file__}"
    )

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines.survival_sa_ml4s_dcd import survival_order_ml4s_dcd_test
from metrics import ensure_dir, load_true_graph_edges, module_edge_metrics, skeleton_metrics
from utils.graph import admg_to_pag, compare_pag, pag2cpag


ALPHAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0]
KEY_COLUMNS = [
    "graph_id", "regime", "prior_type", "alpha", "experiment_tier",
    "fusion", "calibration", "penalty_mode", "penalty_gamma",
    "max_iter", "num_restarts", "lightweight_smoke",
]
RESULT_COLUMNS = [
    "graph_id", "g", "regime", "prior_type", "alpha", "experiment_tier",
    "method", "fusion", "calibration", "penalty_mode", "penalty_gamma",
    "max_iter", "num_restarts",
    "lightweight_smoke", "precision", "recall", "f1",
    "fdr", "edge_count", "true_edge_count", "tp", "module_edge_precision",
    "module_edge_recall", "module_edge_f1", "module_edge_fdr",
    "module_pred_edge_count", "module_true_edge_count", "module_pair_count",
    "module_edge_enrichment", "module_density", "global_density",
    "one_hop_module_edge_precision", "one_hop_module_edge_recall",
    "one_hop_module_edge_f1", "one_hop_module_edge_fdr",
    "global_skeleton_f1", "global_skeleton_tpr", "global_skeleton_fdr",
    "module_skeleton_f1", "module_skeleton_tpr", "module_skeleton_fdr",
    "onehop_skeleton_f1", "onehop_skeleton_tpr", "onehop_skeleton_fdr",
    "pag_f1", "pag_tpr", "pag_fdr",
    "skl_f1", "skl_tpr", "skl_fdr",
    "arrowhead_f1", "arrowhead_tpr", "arrowhead_fdr",
    "tail_f1", "tail_tpr", "tail_fdr", "pag_metric_failure",
    "runtime_sec", "converged",
    "alpha0_equivalence_verified",
    "reused_alpha0_cache", "reused_completed_result", "source_prediction_path",
]
FAILURE_COLUMNS = KEY_COLUMNS + ["method", "runtime_sec", "failure_message", "traceback"]
REQUIRED_FORMAL_METRICS = [
    "global_skeleton_f1", "global_skeleton_tpr", "global_skeleton_fdr",
    "module_skeleton_f1", "module_skeleton_tpr", "module_skeleton_fdr",
    "onehop_skeleton_f1", "onehop_skeleton_tpr", "onehop_skeleton_fdr",
    "pag_f1", "pag_tpr", "pag_fdr",
    "skl_f1", "skl_tpr", "skl_fdr",
    "arrowhead_f1", "arrowhead_tpr", "arrowhead_fdr",
    "tail_f1", "tail_tpr", "tail_fdr",
]


def configuration_key(row):
    return (
        str(row["graph_id"]), str(row["regime"]), str(row["prior_type"]),
        round(float(row["alpha"]), 12), str(row["experiment_tier"]),
        str(row["fusion"]), str(row["calibration"]), str(row["penalty_mode"]),
        round(float(row["penalty_gamma"]), 12),
        int(row["max_iter"]), int(row["num_restarts"]),
        str(row["lightweight_smoke"]).lower() in {"true", "1"},
    )


def read_keys(path):
    if not path.exists() or path.stat().st_size == 0:
        return set()
    try:
        return {configuration_key(row) for row in pd.read_csv(path).to_dict("records")}
    except (pd.errors.EmptyDataError, KeyError, ValueError):
        return set()


def ensure_csv(path, columns):
    ensure_dir(path.parent)
    if not path.exists() or path.stat().st_size == 0:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            handle.flush()


def append_csv(path, columns, row):
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writerow({name: row.get(name, "") for name in columns})
        handle.flush()


def validate_formal_record(record):
    raw_failure = record.get("pag_metric_failure", "")
    if raw_failure is None or (isinstance(raw_failure, float) and np.isnan(raw_failure)):
        raw_failure = ""
    failure = str(raw_failure or "").strip()
    if failure.lower() == "nan":
        failure = ""
    if failure:
        raise ValueError(f"PAG metric conversion failed: {failure}")
    invalid = []
    for metric in REQUIRED_FORMAL_METRICS:
        try:
            finite = np.isfinite(float(record.get(metric, np.nan)))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            invalid.append(metric)
    if invalid:
        raise ValueError(
            "Formal result has missing/non-finite required metrics: "
            + ", ".join(invalid)
        )


def parse_alpha_list(value):
    if value is None or str(value).strip() == "":
        return ALPHAS
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


def parse_graph_list(value):
    if value is None or str(value).strip() == "":
        return None
    return [item.strip() for item in str(value).split(",") if item.strip()]


def plan(
    mode,
    graph_id="large_0",
    graph_ids=None,
    sensitivity_graphs=None,
    alphas=None,
    primary_alpha=0.2,
    control_alpha=None,
    skip_controls=False,
):
    graphs = [graph_id] if mode == "trend_one_graph" else (graph_ids or [f"large_{i}" for i in range(10)])
    alphas = ALPHAS if alphas is None else alphas
    control_alpha = primary_alpha if control_alpha is None else control_alpha
    configs = []

    def add(graph_ids, regime, prior_type, alphas, tier):
        for gid in graph_ids:
            for alpha in alphas:
                configs.append({
                    "graph_id": gid, "regime": regime, "prior_type": prior_type,
                    "alpha": float(alpha), "experiment_tier": tier,
                })

    if mode in {"primary_10graph", "formal_10graph", "trend_one_graph"}:
        # Finish and checkpoint the confirmatory pair graph-by-graph. This
        # makes the primary result available as early as possible.
        for gid in graphs:
            add([gid], "module_aligned", "raw_cox_prior", [0], "alpha0_spot_cache")
            add([gid], "module_aligned", "raw_cox_prior", [primary_alpha], "main_grid")

    if mode == "primary_10graph":
        return configs

    if (not skip_controls) and mode in {"controls_10graph", "secondary_10graph", "formal_10graph", "trend_one_graph"}:
        for gid in graphs:
            add([gid], "module_aligned", "random_prior", [control_alpha], "prior_negative_control")
            add([gid], "module_aligned", "permuted_mapping", [control_alpha], "prior_negative_control")
            for regime in ["null", "shuffled", "misleading"]:
                add([gid], regime, "raw_cox_prior", [control_alpha], "regime_negative_control")
        if mode == "controls_10graph":
            return configs

    if mode in {"sensitivity_3graph", "secondary_10graph", "formal_10graph", "trend_one_graph"}:
        selected_sensitivity_graphs = [graph_id] if mode == "trend_one_graph" else (sensitivity_graphs or ["large_0", "large_4", "large_9"])
        for gid in selected_sensitivity_graphs:
            add([gid], "module_aligned", "raw_cox_prior", alphas, "alpha_sensitivity")
    return configs


def graph_to_pred_edges(result):
    if "_pred_edges" in result:
        return set(result["_pred_edges"])
    graph = result.get("_graph")
    if graph is None:
        return set()
    edges = set()
    for a, b in list(graph.di_edges) + list(graph.bi_edges):
        i = int(str(a).replace("X", "")) - 1
        j = int(str(b).replace("X", "")) - 1
        edges.add((min(i, j), max(i, j)))
    return edges


def graph_to_pag_metrics(result, graph_path):
    """Evaluate the estimated ADMG with the original SPOT PAG protocol."""
    graph = result.get("_graph")
    if graph is None:
        return {
            "pag_f1": np.nan, "pag_tpr": np.nan, "pag_fdr": np.nan,
            "skl_f1": np.nan, "skl_tpr": np.nan, "skl_fdr": np.nan,
            "arrowhead_f1": np.nan, "arrowhead_tpr": np.nan,
            "arrowhead_fdr": np.nan, "tail_f1": np.nan,
            "tail_tpr": np.nan, "tail_fdr": np.nan,
            "pag_metric_failure": "PAG metrics unavailable for lightweight result",
        }
    try:
        with open(Path(graph_path) / "cpag.pkl", "rb") as handle:
            true_pag = dill.load(handle)
        estimated_pag = pag2cpag(admg_to_pag(graph))
        perf = compare_pag(
            estimated_pag.get_graph_edges(), true_pag.get_graph_edges()
        )
        return {
            "pag_f1": perf.get("f1", np.nan),
            "pag_tpr": perf.get("recall", np.nan),
            "pag_fdr": perf.get("fdr", np.nan),
            "skl_f1": perf.get("skl_f1", np.nan),
            "skl_tpr": perf.get("skl_recall", np.nan),
            "skl_fdr": perf.get("skl_fdr", np.nan),
            "arrowhead_f1": perf.get("arrowhead_f1", np.nan),
            "arrowhead_tpr": perf.get("arrowhead_recall", np.nan),
            "arrowhead_fdr": perf.get("arrowhead_fdr", np.nan),
            "tail_f1": perf.get("tail_f1", np.nan),
            "tail_tpr": perf.get("tail_recall", np.nan),
            "tail_fdr": perf.get("tail_fdr", np.nan),
            "pag_metric_failure": "",
        }
    except Exception as exc:
        record = graph_to_pag_metrics({}, graph_path)
        record["pag_metric_failure"] = f"{type(exc).__name__}: {exc}"
        return record


def load_module(results_root, regime, gid):
    path = results_root / "survival_data" / regime / gid / "survival_metadata.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("hidden_module", [])


def cache_path(results_root, gid, lightweight=False):
    name = (
        "spot_alpha0_predictions_lightweight"
        if lightweight else "spot_alpha0_predictions"
    )
    return results_root / "cache" / name / f"{gid}.pkl"


def save_edges(path, edges):
    ensure_dir(path.parent)
    with path.open("wb") as handle:
        pickle.dump(sorted(edges), handle)


def load_edges(path):
    with path.open("rb") as handle:
        return {tuple(edge) for edge in pickle.load(handle)}


def find_reusable_row(raw_path, config):
    if not raw_path.exists() or raw_path.stat().st_size == 0:
        return None
    df = pd.read_csv(raw_path)
    if df.empty:
        return None
    mode_mask = pd.Series(True, index=df.index)
    if not np.isclose(float(config["alpha"]), 0.0):
        mode_mask = df["penalty_mode"] == config["penalty_mode"]
    mask = (
        (df["graph_id"] == config["graph_id"])
        & (df["regime"] == config["regime"])
        & (df["prior_type"] == config["prior_type"])
        & np.isclose(df["alpha"].astype(float), config["alpha"])
        & (df["fusion"] == config["fusion"])
        & (df["calibration"] == config["calibration"])
        & mode_mask
        & np.isclose(df["penalty_gamma"].astype(float), config["penalty_gamma"])
        & (df["max_iter"].astype(int) == int(config["max_iter"]))
        & (df["num_restarts"].astype(int) == int(config["num_restarts"]))
        & (
            df["lightweight_smoke"].astype(str).str.lower()
            == str(bool(config["lightweight_smoke"])).lower()
        )
    )
    preferred_tier = "alpha0_spot_cache" if config["alpha"] == 0 else "main_grid"
    fallback_tiers = []
    if (
        preferred_tier == "main_grid"
        and config.get("experiment_tier") == "main_grid"
    ):
        fallback_tiers.append("alpha_sensitivity")
    for tier in [preferred_tier] + fallback_tiers:
        candidates = df[mask & (df["experiment_tier"] == tier)]
        if not candidates.empty:
            return candidates.iloc[-1].to_dict()
    return None


def validate_alpha0(rec):
    if not bool(rec.get("alpha0_equivalence_verified", False)):
        raise ValueError(
            "alpha=0 equivalence check failed: fused skeleton or adaptive "
            "penalty differs from original SPOT"
        )


def evaluate(
    edges, true_edges, module, d, config, runtime_sec, converged, source,
    reused_cache, reused_result, alpha0_equivalence_verified=False,
    pag_record=None,
):
    rec = skeleton_metrics(edges, true_edges)
    rec.update(module_edge_metrics(edges, true_edges, module, d))
    if pag_record:
        rec.update(pag_record)
    rec.update(config)
    rec.update({
        "g": int(config["graph_id"].split("_")[-1]),
        "method": "Survival-SPOT",
        "fusion": config["fusion"],
        "calibration": config["calibration"],
        "penalty_mode": config["penalty_mode"],
        "penalty_gamma": config["penalty_gamma"],
        "lightweight_smoke": bool(config["lightweight_smoke"]),
        "runtime_sec": runtime_sec,
        "converged": converged,
        "alpha0_equivalence_verified": bool(alpha0_equivalence_verified),
        "reused_alpha0_cache": bool(reused_cache),
        "reused_completed_result": bool(reused_result),
        "source_prediction_path": str(source),
    })
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "trend_one_graph",
            "primary_10graph",
            "controls_10graph",
            "sensitivity_3graph",
            "secondary_10graph",
            "formal_10graph",
        ],
        required=True,
    )
    parser.add_argument("--frozen-root", default="frozen_spot_baseline")
    parser.add_argument("--results-root", default="synthetic_results")
    parser.add_argument(
        "--graph-id",
        default="large_0",
        help="Graph id used by trend_one_graph diagnostics, e.g. large_7.",
    )
    parser.add_argument(
        "--graph-ids",
        default=None,
        help="Comma-separated graph ids for non-trend modes. Defaults to large_0..large_9.",
    )
    parser.add_argument(
        "--sensitivity-graphs",
        default=None,
        help="Comma-separated graph ids for sensitivity_3graph/secondary/formal sensitivity.",
    )
    parser.add_argument(
        "--alphas",
        default=None,
        help="Comma-separated alpha list for trend_one_graph/sensitivity runs.",
    )
    parser.add_argument("--primary-alpha", type=float, default=0.2)
    parser.add_argument("--control-alpha", type=float, default=None)
    parser.add_argument(
        "--skip-controls",
        action="store_true",
        help="For trend_one_graph, skip negative controls and run only alpha diagnostics.",
    )
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--fusion", default="linear")
    parser.add_argument("--calibration", choices=["quantile", "minmax", "none"], default="quantile")
    parser.add_argument(
        "--penalty-mode",
        choices=["update_weight", "weighted_l0", "hybrid"],
        default="hybrid",
    )
    parser.add_argument("--penalty-gamma", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--num-restarts", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--allow-lightweight-smoke",
        action="store_true",
        help="Allow SURVIVAL_SPOT_LIGHTWEIGHT_SMOKE=1 for pipeline wiring tests only.",
    )
    args = parser.parse_args()

    frozen = Path(args.frozen_root)
    results_root = Path(args.results_root)
    raw_path = results_root / "raw" / "survival_spot_alpha_raw.csv"
    failures_path = results_root / "raw" / "survival_spot_failures.csv"
    ensure_csv(raw_path, RESULT_COLUMNS)
    ensure_csv(failures_path, FAILURE_COLUMNS)
    completed = set() if args.force else read_keys(raw_path)
    failed = read_keys(failures_path)
    configs = plan(
        args.mode,
        graph_id=args.graph_id,
        graph_ids=parse_graph_list(args.graph_ids),
        sensitivity_graphs=parse_graph_list(args.sensitivity_graphs),
        alphas=parse_alpha_list(args.alphas),
        primary_alpha=args.primary_alpha,
        control_alpha=args.control_alpha,
        skip_controls=args.skip_controls,
    )
    is_lightweight = os.environ.get("SURVIVAL_SPOT_LIGHTWEIGHT_SMOKE") == "1"
    for config in configs:
        config.update({
            "fusion": args.fusion,
            "calibration": args.calibration,
            "penalty_mode": args.penalty_mode,
            "penalty_gamma": float(args.penalty_gamma),
            "max_iter": int(args.max_iter),
            "num_restarts": int(args.num_restarts),
            "lightweight_smoke": bool(is_lightweight),
        })
    planned_keys = {configuration_key(config) for config in configs}
    current_failures = 0
    for index, config in enumerate(configs, 1):
        key = configuration_key(config)
        if key in completed:
            print(f"[{index}/{len(configs)}] skipped completed {key}", flush=True)
            continue
        started = time.time()
        try:
            gid = config["graph_id"]
            graph_index = int(gid.split("_")[-1])
            graph_path = frozen / "data" / "test" / gid
            true_edges, _, _, d = load_true_graph_edges(graph_path)
            module = load_module(results_root, config["regime"], gid)
            cached = cache_path(results_root, gid, is_lightweight)
            reusable = find_reusable_row(raw_path, config)

            if reusable is not None:
                # The prediction and every metric are identical across tiers.
                # Reuse the complete row so PAG endpoint metrics are not lost.
                rec = dict(reusable)
                rec.update(config)
                rec["runtime_sec"] = 0.0
                rec["reused_completed_result"] = True
            elif config["alpha"] == 0 and cached.exists() and is_lightweight:
                edges = load_edges(cached)
                rec = evaluate(
                    edges, true_edges, module, d, config, 0.0, True,
                    cached, True, True, True,
                )
                try:
                    validate_alpha0(rec)
                except ValueError:
                    np.random.seed(42)
                    random.seed(42)
                    prior_path = results_root / "priors" / config["regime"] / gid / config["prior_type"] / "survival_prior.npy"
                    result = survival_order_ml4s_dcd_test(
                        str(graph_path), order=args.order, flag=False,
                        survival_prior_path=str(prior_path), alpha=0.0, fusion=args.fusion,
                        calibration=args.calibration, penalty_mode=args.penalty_mode,
                        penalty_gamma=args.penalty_gamma,
                        max_iter=args.max_iter, num_restarts=args.num_restarts,
                    )
                    if result.get("failure_message"):
                        raise RuntimeError(result["failure_message"])
                    if result.get("lightweight_smoke", False) and not args.allow_lightweight_smoke:
                        raise RuntimeError("formal trend/formal runs must have lightweight_smoke=False")
                    edges = graph_to_pred_edges(result)
                    pag_record = graph_to_pag_metrics(result, graph_path)
                    save_edges(cached, edges)
                    rec = evaluate(
                        edges, true_edges, module, d, config, result.get("runtime_sec"),
                        result.get("converged"), cached, False, False,
                        result.get("alpha0_equivalence_verified", False),
                        pag_record,
                    )
            else:
                prior_path = results_root / "priors" / config["regime"] / gid / config["prior_type"] / "survival_prior.npy"
                np.random.seed(42)
                random.seed(42)
                result = survival_order_ml4s_dcd_test(
                    str(graph_path), order=args.order, flag=False,
                    survival_prior_path=str(prior_path), alpha=config["alpha"], fusion=args.fusion,
                    calibration=args.calibration, penalty_mode=args.penalty_mode,
                    penalty_gamma=args.penalty_gamma,
                    max_iter=args.max_iter, num_restarts=args.num_restarts,
                )
                if result.get("failure_message"):
                    raise RuntimeError(result["failure_message"])
                if result.get("lightweight_smoke", False) and not args.allow_lightweight_smoke:
                    raise RuntimeError("formal trend/formal runs must have lightweight_smoke=False")
                edges = graph_to_pred_edges(result)
                pag_record = graph_to_pag_metrics(result, graph_path)
                if config["alpha"] == 0:
                    save_edges(cached, edges)
                rec = evaluate(
                    edges, true_edges, module, d, config, result.get("runtime_sec"),
                    result.get("converged"), cached if config["alpha"] == 0 else "",
                    False, False, result.get("alpha0_equivalence_verified", False),
                    pag_record,
                )

            if config["alpha"] == 0:
                validate_alpha0(rec)
            if not is_lightweight:
                validate_formal_record(rec)
            append_csv(raw_path, RESULT_COLUMNS, rec)
            completed.add(key)
            elapsed = time.time() - started
            print(
                f"[{index}/{len(configs)}] graph_id={config['graph_id']} regime={config['regime']} "
                f"prior_type={config['prior_type']} alpha={config['alpha']} "
                f"tier={config['experiment_tier']} runtime_sec={elapsed:.3f}",
                flush=True,
            )
        except Exception as exc:
            current_failures += 1
            failure = dict(config)
            failure.update({
                "method": "Survival-SPOT", "runtime_sec": time.time() - started,
                "failure_message": str(exc), "traceback": traceback.format_exc(),
            })
            append_csv(failures_path, FAILURE_COLUMNS, failure)
            failed.add(key)
            print(f"[{index}/{len(configs)}] FAILED {key}: {exc}", flush=True)

    raw = pd.read_csv(raw_path)
    raw[np.isclose(raw["alpha"].astype(float), float(args.primary_alpha))].to_csv(
        results_root / "raw" / "survival_spot_selected_alpha.csv", index=False
    )
    print(f"mode={args.mode} planned={len(configs)} completed={len(completed)} failed={len(failed)}")
    missing = planned_keys - completed
    if current_failures or missing:
        raise SystemExit(
            f"mode={args.mode} incomplete: current_failures={current_failures}, "
            f"missing_configurations={len(missing)}. Completed rows were saved; "
            "rerun the same command to retry only missing configurations."
        )


if __name__ == "__main__":
    main()
