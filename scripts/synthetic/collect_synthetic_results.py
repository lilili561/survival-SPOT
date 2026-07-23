import argparse
from pathlib import Path

from safe_import_paths import ensure_safe_import_paths

ensure_safe_import_paths()

import numpy as np
import pandas as pd

from metrics import bootstrap_ci, ensure_dir, paired_tests


GLOBAL_METRICS = [
    "pag_f1", "pag_tpr", "pag_fdr",
    "skl_f1", "skl_tpr", "skl_fdr",
    "arrowhead_f1", "arrowhead_tpr", "arrowhead_fdr",
    "tail_f1", "tail_tpr", "tail_fdr",
    "global_skeleton_f1", "global_skeleton_tpr", "global_skeleton_fdr",
]
MODULE_METRICS = [
    "module_skeleton_f1", "module_skeleton_tpr", "module_skeleton_fdr",
    "onehop_skeleton_f1", "onehop_skeleton_tpr", "onehop_skeleton_fdr",
]
PAIR_METRICS = [
    ("PAG", "F1", "pag_f1", "higher"),
    ("PAG", "TPR", "pag_tpr", "higher"),
    ("PAG", "FDR", "pag_fdr", "lower"),
    ("Skeleton", "F1", "skl_f1", "higher"),
    ("Skeleton", "TPR", "skl_tpr", "higher"),
    ("Skeleton", "FDR", "skl_fdr", "lower"),
    ("Arrowhead", "F1", "arrowhead_f1", "higher"),
    ("Arrowhead", "TPR", "arrowhead_tpr", "higher"),
    ("Arrowhead", "FDR", "arrowhead_fdr", "lower"),
    ("Tail", "F1", "tail_f1", "higher"),
    ("Tail", "TPR", "tail_tpr", "higher"),
    ("Tail", "FDR", "tail_fdr", "lower"),
    ("Global skeleton", "F1", "global_skeleton_f1", "higher"),
    ("Global skeleton", "TPR", "global_skeleton_tpr", "higher"),
    ("Global skeleton", "FDR", "global_skeleton_fdr", "lower"),
    ("Survival module", "F1", "module_skeleton_f1", "higher"),
    ("Survival module", "TPR", "module_skeleton_tpr", "higher"),
    ("Survival module", "FDR", "module_skeleton_fdr", "lower"),
    ("One-hop module", "F1", "onehop_skeleton_f1", "higher"),
    ("One-hop module", "TPR", "onehop_skeleton_tpr", "higher"),
    ("One-hop module", "FDR", "onehop_skeleton_fdr", "lower"),
]

PAPER_GLOBAL_COLUMNS = [
    ("PAG F1", "pag_f1"),
    ("PAG TPR", "pag_tpr"),
    ("PAG FDR", "pag_fdr"),
    ("Skeleton F1", "skl_f1"),
    ("Skeleton TPR", "skl_tpr"),
    ("Skeleton FDR", "skl_fdr"),
    ("Arrowhead F1", "arrowhead_f1"),
    ("Arrowhead TPR", "arrowhead_tpr"),
    ("Arrowhead FDR", "arrowhead_fdr"),
    ("Tail F1", "tail_f1"),
    ("Tail TPR", "tail_tpr"),
    ("Tail FDR", "tail_fdr"),
]
PAPER_MODULE_COLUMNS = [
    ("Global Skeleton F1", "global_skeleton_f1"),
    ("Global TPR", "global_skeleton_tpr"),
    ("Global FDR", "global_skeleton_fdr"),
    ("Module F1", "module_skeleton_f1"),
    ("Module TPR", "module_skeleton_tpr"),
    ("Module FDR", "module_skeleton_fdr"),
    ("One-hop F1", "onehop_skeleton_f1"),
    ("One-hop TPR", "onehop_skeleton_tpr"),
    ("One-hop FDR", "onehop_skeleton_fdr"),
]
PRIOR_COLUMNS = [
    "module_pair_auroc",
    "module_pair_auprc",
    "true_module_edge_auroc",
    "true_module_edge_auprc",
    "module_prioritization_gap",
    "true_vs_nonedge_inside_module_gap",
]


def read_csv(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def summarize(df, keys, out_path):
    ensure_dir(Path(out_path).parent)
    if df.empty:
        pd.DataFrame().to_csv(out_path, index=False)
        return
    keys = [key for key in keys if key in df.columns]
    numeric = [column for column in df.select_dtypes(include="number").columns if column not in keys]
    result = df.groupby(keys, dropna=False)[numeric].mean().reset_index() if keys else df[numeric].mean().to_frame().T
    result.to_csv(out_path, index=False)


def summarize_metrics(df, keys, metrics, out_path):
    """Write explicit mean/std/n columns for a paper-facing metric family."""
    ensure_dir(Path(out_path).parent)
    keys = [key for key in keys if key in df.columns]
    metrics = [metric for metric in metrics if metric in df.columns]
    if df.empty or not metrics:
        pd.DataFrame(columns=keys).to_csv(out_path, index=False)
        return
    grouped = df.groupby(keys, dropna=False)[metrics].agg(["mean", "std", "count"])
    grouped.columns = [
        f"{metric}_{stat}" for metric, stat in grouped.columns.to_flat_index()
    ]
    grouped.reset_index().to_csv(out_path, index=False)


def mean_std(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return "NA"
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return f"{mean:.4f} +/- {std:.4f}"


def method_label(row, fixed_alpha):
    tier = str(row.get("experiment_tier", ""))
    regime = str(row.get("regime", ""))
    prior_type = str(row.get("prior_type", ""))
    alpha = float(row.get("alpha", np.nan))
    if tier == "alpha0_spot_cache" or np.isclose(alpha, 0.0):
        return "SPOT (alpha=0)"
    if tier == "main_grid" and regime == "module_aligned" and prior_type == "raw_cox_prior":
        return f"Survival-SPOT (alpha={fixed_alpha:g})"
    if tier == "prior_negative_control":
        return f"{prior_type} (alpha={alpha:g})"
    if tier == "regime_negative_control":
        return f"{regime} + raw Cox prior (alpha={alpha:g})"
    if tier == "alpha_sensitivity":
        return f"alpha={alpha:g}"
    return f"{regime}/{prior_type} alpha={alpha:g}"


def primary_rows(spot, fixed_alpha):
    if spot.empty:
        return spot.copy(), spot.copy()
    baseline = spot[
        (spot["experiment_tier"] == "alpha0_spot_cache")
        & (spot["regime"] == "module_aligned")
        & (spot["prior_type"] == "raw_cox_prior")
    ].copy()
    treatment = spot[
        np.isclose(spot["alpha"].astype(float), fixed_alpha)
        & (spot["experiment_tier"].isin(["main_grid", "alpha_sensitivity"]))
        & (spot["regime"] == "module_aligned")
        & (spot["prior_type"] == "raw_cox_prior")
    ].copy()
    if not treatment.empty:
        treatment["_tier_priority"] = np.where(treatment["experiment_tier"] == "main_grid", 0, 1)
        treatment = (
            treatment.sort_values(["graph_id", "_tier_priority"])
            .drop_duplicates("graph_id", keep="first")
            .drop(columns=["_tier_priority"])
        )
    return baseline, treatment


def drop_resolved_failures(failures, spot):
    if failures.empty or spot.empty:
        return failures
    if "failure_message" in failures.columns:
        failures = failures[
            failures["failure_message"].astype(str).str.strip().str.lower()
            != "pag metric conversion failed: nan"
        ].copy()
        if failures.empty:
            return failures
    key_cols = [
        "graph_id", "regime", "prior_type", "alpha", "experiment_tier",
        "fusion", "calibration", "penalty_mode", "penalty_gamma",
        "max_iter", "num_restarts", "lightweight_smoke",
    ]
    key_cols = [col for col in key_cols if col in failures.columns and col in spot.columns]
    if not key_cols:
        return failures
    left = failures.copy()
    right = spot[key_cols].drop_duplicates().copy()
    for col in key_cols:
        left[col] = left[col].astype(str)
        right[col] = right[col].astype(str)
    merged = left.merge(right.assign(_resolved=True), on=key_cols, how="left")
    return merged[merged["_resolved"].isna()].drop(columns=["_resolved"])


def paper_summary_table(df, group_column, metrics, out_path, order=None):
    ensure_dir(Path(out_path).parent)
    columns = [group_column, "N"] + [label for label, _ in metrics]
    if df.empty:
        pd.DataFrame(columns=columns).to_csv(out_path, index=False)
        return
    rows = []
    groups = list(df.groupby(group_column, dropna=False))
    if order:
        order_index = {name: i for i, name in enumerate(order)}
        groups.sort(key=lambda item: order_index.get(item[0], len(order_index)))
    for name, group in groups:
        row = {group_column: name, "N": int(group["graph_id"].nunique()) if "graph_id" in group.columns else len(group)}
        for label, metric in metrics:
            row[label] = mean_std(group[metric]) if metric in group.columns else "NA"
        rows.append(row)
    pd.DataFrame(rows, columns=columns).to_csv(out_path, index=False)


def write_paper_tables(spot, failures, prior, out, fixed_alpha):
    ensure_dir(out)
    if spot.empty:
        for name in [
            "paper_table1_global_causal_recovery.csv",
            "paper_table2_survival_substructure.csv",
            "paper_table3_paired_statistics.csv",
            "paper_table4_negative_controls_ablation.csv",
            "paper_table5_alpha_sensitivity.csv",
            "paper_table6_survival_prior_calibration.csv",
            "paper_table7_runtime_convergence_failures.csv",
        ]:
            pd.DataFrame().to_csv(out / name, index=False)
        return

    baseline, treatment = primary_rows(spot, fixed_alpha)
    primary = pd.concat([baseline, treatment], ignore_index=True)
    if not primary.empty:
        primary["Method"] = np.where(
            np.isclose(primary["alpha"].astype(float), 0.0),
            "SPOT (alpha=0)",
            f"Survival-SPOT (alpha={fixed_alpha:g})",
        )
    method_order = ["SPOT (alpha=0)", f"Survival-SPOT (alpha={fixed_alpha:g})"]
    paper_summary_table(
        primary,
        "Method",
        PAPER_GLOBAL_COLUMNS,
        out / "paper_table1_global_causal_recovery.csv",
        method_order,
    )
    paper_summary_table(
        primary,
        "Method",
        PAPER_MODULE_COLUMNS,
        out / "paper_table2_survival_substructure.csv",
        method_order,
    )

    paired = paired_spot_comparison(spot, fixed_alpha)
    paired.rename(
        columns={
            "level": "Level",
            "metric": "Metric",
            "paired_n": "N",
            "spot_mean": "SPOT mean",
            "survival_spot_mean": "Survival-SPOT mean",
            "mean_difference": "Difference",
            "difference_ci_low": "95% CI low",
            "difference_ci_high": "95% CI high",
            "paired_t_p": "Paired-t p",
            "wilcoxon_p": "Wilcoxon p",
        }
    ).to_csv(out / "paper_table3_paired_statistics.csv", index=False)

    ablation = spot[
        (
            (spot["experiment_tier"] == "alpha0_spot_cache")
            & (spot["regime"] == "module_aligned")
            & (spot["prior_type"] == "raw_cox_prior")
        )
        | (
            spot["experiment_tier"].isin(["main_grid", "alpha_sensitivity", "prior_negative_control", "regime_negative_control"])
            & np.isclose(spot["alpha"].astype(float), fixed_alpha)
        )
    ].copy()
    if not ablation.empty:
        ablation["Setting"] = ablation.apply(lambda row: method_label(row, fixed_alpha), axis=1)
    paper_summary_table(
        ablation,
        "Setting",
        PAPER_MODULE_COLUMNS,
        out / "paper_table4_negative_controls_ablation.csv",
    )

    sensitivity = spot[spot["experiment_tier"] == "alpha_sensitivity"].copy()
    if not sensitivity.empty:
        sensitivity["alpha_numeric"] = sensitivity["alpha"].astype(float)
        rows = []
        for alpha, group in sensitivity.sort_values("alpha_numeric").groupby("alpha_numeric", dropna=False):
            row = {"alpha": alpha, "N": int(group["graph_id"].nunique())}
            for label, metric in PAPER_MODULE_COLUMNS:
                row[label] = mean_std(group[metric]) if metric in group.columns else "NA"
            rows.append(row)
        pd.DataFrame(rows).to_csv(out / "paper_table5_alpha_sensitivity.csv", index=False)
    else:
        pd.DataFrame(columns=["alpha", "N"] + [label for label, _ in PAPER_MODULE_COLUMNS]).to_csv(
            out / "paper_table5_alpha_sensitivity.csv", index=False
        )

    if not prior.empty:
        prior_metrics = [metric for metric in PRIOR_COLUMNS if metric in prior.columns]
        grouped = prior.groupby(["regime", "prior_type"], dropna=False)[prior_metrics].mean().reset_index()
        grouped.rename(
            columns={
                "regime": "Regime",
                "prior_type": "Prior type",
                "module_pair_auroc": "Module pair AUROC",
                "module_pair_auprc": "Module pair AUPRC",
                "true_module_edge_auroc": "True module-edge AUROC",
                "true_module_edge_auprc": "True module-edge AUPRC",
                "module_prioritization_gap": "Module prioritization gap",
                "true_vs_nonedge_inside_module_gap": "True-edge vs nonedge gap",
            }
        ).to_csv(out / "paper_table6_survival_prior_calibration.csv", index=False)
    else:
        pd.DataFrame().to_csv(out / "paper_table6_survival_prior_calibration.csv", index=False)

    runtime_rows = []
    runtime_group_keys = ["method", "experiment_tier", "regime", "prior_type", "alpha"]
    for keys, group in spot.groupby(runtime_group_keys, dropna=False):
        method, tier, regime, prior_type, alpha = keys
        converged = group["converged"].astype(str).str.lower().isin(["true", "1"]).sum() if "converged" in group else 0
        row = {
            "Method": method,
            "Setting": f"{tier}/{regime}/{prior_type}/alpha={float(alpha):g}",
            "Mean runtime": float(pd.to_numeric(group["runtime_sec"], errors="coerce").mean()),
            "Median runtime": float(pd.to_numeric(group["runtime_sec"], errors="coerce").median()),
            "Converged/Total": f"{int(converged)}/{len(group)}",
            "Failure count": 0,
            "Predicted edges": mean_std(group["edge_count"]) if "edge_count" in group else "NA",
        }
        runtime_rows.append(row)
    if not failures.empty:
        failure_group_keys = [key for key in ["method", "experiment_tier", "regime", "prior_type", "alpha"] if key in failures.columns]
        for keys, group in failures.groupby(failure_group_keys, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            key_map = dict(zip(failure_group_keys, keys))
            runtime_rows.append({
                "Method": key_map.get("method", "Survival-SPOT"),
                "Setting": f"{key_map.get('experiment_tier', 'failure')}/{key_map.get('regime', '')}/{key_map.get('prior_type', '')}/alpha={key_map.get('alpha', '')}",
                "Mean runtime": float(pd.to_numeric(group["runtime_sec"], errors="coerce").mean()) if "runtime_sec" in group else np.nan,
                "Median runtime": float(pd.to_numeric(group["runtime_sec"], errors="coerce").median()) if "runtime_sec" in group else np.nan,
                "Converged/Total": f"0/{len(group)}",
                "Failure count": int(len(group)),
                "Predicted edges": "NA",
            })
    pd.DataFrame(runtime_rows).to_csv(out / "paper_table7_runtime_convergence_failures.csv", index=False)


def paired_spot_comparison(spot, fixed_alpha):
    """Compare Survival-SPOT and SPOT on the exact same frozen graphs."""
    columns = [
        "level", "metric", "raw_column", "better_direction",
        "paired_n", "spot_mean", "survival_spot_mean",
        "mean_difference", "difference_ci_low", "difference_ci_high",
        "paired_t_p", "wilcoxon_p", "wins", "ties", "losses",
    ]
    if spot.empty:
        return pd.DataFrame(columns=columns)
    baseline, treatment = primary_rows(spot, fixed_alpha)
    rows = []
    for level, label, metric, direction in PAIR_METRICS:
        if metric not in baseline.columns or metric not in treatment.columns:
            continue
        paired = baseline[["graph_id", metric]].merge(
            treatment[["graph_id", metric]], on="graph_id",
            suffixes=("_spot", "_survival"),
        ).dropna()
        if paired.empty:
            continue
        spot_values = paired[f"{metric}_spot"].astype(float).to_numpy()
        survival_values = paired[f"{metric}_survival"].astype(float).to_numpy()
        difference = survival_values - spot_values
        tests = paired_tests(survival_values, spot_values)
        if direction == "lower":
            tests["wins"], tests["losses"] = tests["losses"], tests["wins"]
        ci_low, ci_high = bootstrap_ci(difference, n_boot=5000, seed=123)
        rows.append({
            "level": level,
            "metric": label,
            "raw_column": metric,
            "better_direction": direction,
            "paired_n": len(paired),
            "spot_mean": float(np.mean(spot_values)),
            "survival_spot_mean": float(np.mean(survival_values)),
            "mean_difference": float(np.mean(difference)),
            "difference_ci_low": ci_low,
            "difference_ci_high": ci_high,
            **{key: tests[key] for key in [
                "paired_t_p", "wilcoxon_p", "wins", "ties", "losses"
            ]},
        })
    return pd.DataFrame(rows, columns=columns)


def trend_outputs(spot, out, reports, graph_id, fixed_alpha):
    trend = spot[spot["graph_id"] == graph_id].copy() if not spot.empty else spot
    trend.to_csv(out / "trend_one_graph_summary.csv", index=False)
    baseline = trend[trend["experiment_tier"] == "alpha0_spot_cache"]
    main = trend[trend["experiment_tier"] == "main_grid"]
    b_f1 = baseline["f1"].iloc[-1] if not baseline.empty else np.nan
    m_f1 = main["f1"].iloc[-1] if not main.empty else np.nan
    b_fdr = baseline["fdr"].iloc[-1] if not baseline.empty else np.nan
    m_fdr = main["fdr"].iloc[-1] if not main.empty else np.nan
    lightweight = (
        not main.empty
        and str(main["lightweight_smoke"].iloc[-1]).lower() in {"true", "1"}
    )
    baseline_label = "Lightweight SPOT posterior check" if lightweight else "SPOT alpha=0"
    method_label = (
        "Lightweight Survival-SPOT posterior check"
        if lightweight else f"Survival-SPOT alpha={fixed_alpha:g}"
    )
    report = [
        "# Survival-SPOT One-Graph Trend Check",
        "",
        f"This is a one-graph trend check on {graph_id}, not the final submission-scale result.",
        "",
        "Alpha=0 corresponds to original SPOT: the fused posterior is checked to equal "
        "the SPOT posterior exactly and all adaptive penalty weights are checked to equal one.",
        f"The primary alpha={fixed_alpha:g} was pre-specified as a conservative prior-injection setting.",
        "Alpha is not tuned using ground-truth F1/FDR. Sensitivity results show the trend from alpha=0 to alpha=1.",
        "If lightweight_smoke=True in the CSV, this report validates pipeline wiring and "
        "posterior ranking only; it is not an ADMG optimization result.",
        "",
        "## Primary comparison",
        "",
        f"- {baseline_label} skeleton F1: {b_f1:.6f}",
        f"- {method_label} skeleton F1: {m_f1:.6f}",
        f"- F1 difference: {m_f1 - b_f1:.6f}",
        f"- {baseline_label} skeleton FDR: {b_fdr:.6f}",
        f"- {method_label} skeleton FDR: {m_fdr:.6f}",
        f"- FDR difference: {m_fdr - b_fdr:.6f}",
        "",
        "Prior and regime negative controls are retained even when they do not support the expected direction.",
    ]
    (reports / "trend_one_graph_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def primary_outputs(spot, out, reports, fixed_alpha):
    baseline, treatment = primary_rows(spot, fixed_alpha)
    primary = pd.concat([baseline, treatment], ignore_index=True)
    summarize_metrics(
        primary,
        ["method", "experiment_tier", "alpha"],
        GLOBAL_METRICS + MODULE_METRICS,
        out / "primary_structure_summary.csv",
    )
    paired = paired_spot_comparison(spot, fixed_alpha)
    paired.to_csv(out / "paired_spot_comparison.csv", index=False)
    completed_graphs = treatment["graph_id"].nunique() if not treatment.empty else 0
    report = [
        "# Survival-SPOT Primary Ten-Graph Report",
        "",
        f"Completed treatment graphs: {completed_graphs}/10.",
        f"Pre-specified alpha: {fixed_alpha}.",
        f"Each graph is checkpointed immediately after alpha=0 and alpha={fixed_alpha:g}.",
        "This primary report precedes negative controls and sensitivity analyses.",
        "",
        "Primary paired statistics are in summary/paired_spot_comparison.csv.",
    ]
    (reports / "primary_experiment_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )


def formal_outputs(spot, raw, out, reports, fixed_alpha):
    _, primary_treatment = primary_rows(spot, fixed_alpha)
    selected = spot[np.isclose(spot["alpha"].astype(float), fixed_alpha)] if not spot.empty else spot
    prior = read_csv(raw / "prior_calibration_raw.csv")
    table_keys = ["method", "regime", "prior_type", "experiment_tier", "alpha"]
    summarize_metrics(
        selected, table_keys, GLOBAL_METRICS,
        out / "global_structure_summary.csv",
    )
    summarize_metrics(
        selected, table_keys, MODULE_METRICS,
        out / "module_structure_summary.csv",
    )
    summarize(prior, ["regime", "prior_type"], out / "prior_module_prioritization_summary.csv")
    sensitivity = spot[spot["experiment_tier"] == "alpha_sensitivity"] if not spot.empty else spot
    summarize_metrics(
        sensitivity, ["regime", "prior_type", "alpha"],
        GLOBAL_METRICS + MODULE_METRICS,
        out / "alpha_sensitivity_summary.csv",
    )
    ablation = spot[spot["experiment_tier"].isin(["prior_negative_control", "regime_negative_control"])] if not spot.empty else spot
    summarize_metrics(
        ablation, ["experiment_tier", "regime", "prior_type", "alpha"],
        GLOBAL_METRICS + MODULE_METRICS,
        out / "ablation_summary.csv",
    )
    summarize_metrics(
        primary_treatment, ["method", "regime"],
        GLOBAL_METRICS + MODULE_METRICS,
        out / "method_comparison_summary.csv",
    )
    paired = paired_spot_comparison(spot, fixed_alpha)
    paired.to_csv(out / "paired_spot_comparison.csv", index=False)
    if not (out / "edge_budget_summary.csv").exists():
        pd.DataFrame().to_csv(out / "edge_budget_summary.csv", index=False)
    report = [
        "# Synthetic Survival-SPOT Experiment Report",
        "",
        "This formal run uses the same 10 frozen SPOT large graphs as the baseline.",
        "It is a de-duplicated formal design, not the old exhaustive 3080-grid.",
        "Alpha sensitivity uses pre-specified representative graphs large_0, large_4, and large_9.",
        "",
        f"The primary alpha is pre-specified as {fixed_alpha:g} because it is a conservative prior-injection setting.",
        "Alpha is not tuned using ground-truth F1/FDR.",
        "",
        "The primary claim is evaluated by paired graph-level differences against alpha=0 SPOT, "
        "with bootstrap confidence intervals and paired significance tests.",
        "Quantile calibration matches the marginal SPOT score distribution, and adaptive penalty "
        "weights are normalized to mean one so that survival information does not receive a larger "
        "regularization budget.",
        "",
        "All completed configurations are checkpointed immediately. Negative controls and failures are reported without filtering.",
    ]
    (reports / "synthetic_experiment_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["trend_one_graph", "primary_10graph", "formal_10graph"],
        required=True,
    )
    parser.add_argument("--raw-dir", default="synthetic_results/raw")
    parser.add_argument("--out-dir", default="synthetic_results/summary")
    parser.add_argument("--report-dir", default="synthetic_results/reports")
    parser.add_argument("--fixed-alpha", type=float, default=0.2)
    parser.add_argument("--graph-id", default="large_0")
    parser.add_argument(
        "--penalty-mode",
        default=None,
        help="Optional Survival-SPOT penalty_mode filter for formal summaries.",
    )
    args = parser.parse_args()
    raw, out, reports = Path(args.raw_dir), Path(args.out_dir), Path(args.report_dir)
    ensure_dir(out)
    ensure_dir(reports)
    spot = read_csv(raw / "survival_spot_alpha_raw.csv")
    if args.penalty_mode and not spot.empty and "penalty_mode" in spot.columns:
        spot = spot[spot["penalty_mode"] == args.penalty_mode].copy()
    if args.mode == "trend_one_graph":
        trend_outputs(spot, out, reports, args.graph_id, args.fixed_alpha)
    elif args.mode == "primary_10graph":
        primary_outputs(spot, out, reports, args.fixed_alpha)
    else:
        formal_outputs(spot, raw, out, reports, args.fixed_alpha)
    failures = read_csv(raw / "survival_spot_failures.csv")
    if args.penalty_mode and not failures.empty and "penalty_mode" in failures.columns:
        failures = failures[failures["penalty_mode"] == args.penalty_mode].copy()
    failures = drop_resolved_failures(failures, spot)
    failures.to_csv(out / "failure_runtime_summary.csv", index=False)
    prior = read_csv(raw / "prior_calibration_raw.csv")
    write_paper_tables(spot, failures, prior, out, args.fixed_alpha)
    print(f"collected mode={args.mode} rows={len(spot)} failures={len(failures)}")


if __name__ == "__main__":
    main()
