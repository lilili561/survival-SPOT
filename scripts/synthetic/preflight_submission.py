import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from ananke.graphs import ADMG
from baselines.survival_sa_ml4s_dcd import (
    _adaptive_edge_penalty,
    _fuse,
    survival_order_ml4s_dcd_test,
)
from run_survival_spot_grid import graph_to_pag_metrics, graph_to_pred_edges
from utils.graph import admg_to_pag


def require(path):
    if not path.exists():
        raise FileNotFoundError(f"Required artifact is missing: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-root", default="frozen_spot_baseline")
    parser.add_argument("--results-root", default="synthetic_results")
    parser.add_argument("--graph-id", default="large_0")
    args = parser.parse_args()

    frozen = Path(args.frozen_root)
    results = Path(args.results_root)
    graph_path = frozen / "data" / "test" / args.graph_id
    prior_path = (
        results / "priors" / "module_aligned" / args.graph_id
        / "raw_cox_prior" / "survival_prior.npy"
    )
    report_path = results / "preflight" / "preflight_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "running",
        "graph_id": args.graph_id,
        "started_at_epoch": time.time(),
    }

    try:
        for path in [
            graph_path / "X.npy",
            graph_path / "cpag.pkl",
            prior_path,
            frozen / "model" / "2_ml4s.model",
        ]:
            require(path)

        # Verify alpha=0 is exactly the original SPOT score and unit penalty.
        base = np.array([[0.0, 0.2], [0.2, 0.0]])
        survival = np.array([[0.0, 0.9], [0.9, 0.0]])
        fused, calibrated = _fuse(
            base, survival, alpha=0.0, fusion="linear", calibration="quantile"
        )
        penalty = _adaptive_edge_penalty(
            calibrated, alpha=0.0, gamma=1.0
        )
        if not np.array_equal(fused, base):
            raise AssertionError("alpha=0 does not exactly preserve SPOT scores")
        if not np.array_equal(penalty, np.ones_like(penalty)):
            raise AssertionError("alpha=0 does not exactly preserve SPOT penalties")

        # Exercise the exact Java MAG-to-PAG converter that failed previously.
        tiny = ADMG(["X1", "X2"])
        tiny.add_diedge("X1", "X2")
        converted = admg_to_pag(tiny)
        if not getattr(converted, "pag_edges", None):
            raise AssertionError("MAG-to-PAG converter returned no edges")

        # Run the real optimizer and complete metric path with deliberately tiny
        # iteration caps. This checks wiring, not scientific convergence.
        result = survival_order_ml4s_dcd_test(
            str(graph_path),
            order=2,
            flag=False,
            survival_prior_path=str(prior_path),
            alpha=0.2,
            fusion="linear",
            calibration="quantile",
            penalty_mode="hybrid",
            penalty_gamma=1.0,
            max_iter=1,
            num_restarts=1,
            optimizer_maxiter=3,
            max_rho_steps=1,
        )
        if result.get("failure_message"):
            raise RuntimeError(result["failure_message"])
        pred_edges = graph_to_pred_edges(result)
        pag = graph_to_pag_metrics(result, graph_path)
        if pag.get("pag_metric_failure"):
            raise RuntimeError(pag["pag_metric_failure"])
        expected_metrics = [
            "pag_f1", "pag_tpr", "pag_fdr",
            "skl_f1", "skl_tpr", "skl_fdr",
            "arrowhead_f1", "arrowhead_tpr", "arrowhead_fdr",
            "tail_f1", "tail_tpr", "tail_fdr",
        ]
        for metric in expected_metrics:
            if not np.isfinite(float(pag[metric])):
                raise AssertionError(f"Non-finite preflight metric: {metric}")

        report.update({
            "status": "passed",
            "optimizer_smoke_converged": bool(result.get("converged", False)),
            "optimizer_smoke_runtime_sec": result.get("runtime_sec"),
            "predicted_edge_count": len(pred_edges),
            "pag_metrics": {name: float(pag[name]) for name in expected_metrics},
        })
    except Exception as exc:
        report.update({
            "status": "failed",
            "failure_message": str(exc),
            "traceback": traceback.format_exc(),
        })
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        raise

    report["finished_at_epoch"] = time.time()
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Preflight passed. Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
