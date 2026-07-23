from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def mean_sd(values: pd.Series) -> str:
    x = pd.to_numeric(values, errors="coerce").dropna()
    if len(x) == 0:
        return ""
    if len(x) == 1:
        return f"{x.iloc[0]:.4f}"
    return f"{x.mean():.4f} +/- {x.std(ddof=1):.4f}"


def bootstrap_ci(values: np.ndarray, seed: int = 20260714, n_boot: int = 10000) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(values, size=len(values), replace=True)
        means[i] = float(np.mean(sample))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sign_test_p(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    values = values[np.abs(values) > 1e-12]
    n = len(values)
    if n == 0:
        return 1.0
    k = int(min(np.sum(values > 0), np.sum(values < 0)))
    prob = 0.0
    for i in range(k + 1):
        prob += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * prob)


def wilcoxon_p(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    values = values[np.abs(values) > 1e-12]
    if len(values) < 2:
        return math.nan
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(values, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        return math.nan


def summarize_deltas(wide: pd.DataFrame, metric: str, baseline: str, target: str = "Survival-SPOT") -> Dict[str, object]:
    delta = wide[f"{target}__{metric}"] - wide[f"{baseline}__{metric}"]
    arr = delta.to_numpy(dtype=float)
    ci_low, ci_high = bootstrap_ci(arr)
    return {
        "target": target,
        "baseline": baseline,
        "metric": metric,
        "n_cohorts": int(np.isfinite(arr).sum()),
        "mean_delta": float(np.nanmean(arr)),
        "median_delta": float(np.nanmedian(arr)),
        "sd_delta": float(np.nanstd(arr, ddof=1)) if np.isfinite(arr).sum() > 1 else math.nan,
        "bootstrap_mean_delta_95ci_low": ci_low,
        "bootstrap_mean_delta_95ci_high": ci_high,
        "wins": int(np.nansum(arr > 1e-12)),
        "ties": int(np.nansum(np.abs(arr) <= 1e-12)),
        "losses": int(np.nansum(arr < -1e-12)),
        "sign_test_p": sign_test_p(arr),
        "wilcoxon_p": wilcoxon_p(arr),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", required=True)
    args = parser.parse_args()

    out_root = Path(args.out_root)
    raw_path = out_root / "raw" / "tcga_real_validation_raw.csv"
    summary_path = out_root / "raw" / "tcga_real_validation_summary.csv"
    failure_path = out_root / "raw" / "tcga_real_validation_failures.csv"
    tables = out_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise SystemExit(f"Missing raw result file: {raw_path}")

    df = pd.read_csv(raw_path)
    methods = [
        "Cox-only risk score",
        "Variance-filtered SPOT",
        "Cox-filtered SPOT",
        "Correlation network",
        "Survival-SPOT",
        "random prior",
        "inverse prior",
    ]
    metrics = ["validation_c_index", "test_c_index", "test_hr_high_vs_low", "test_logrank_p"]
    df = df[df["method"].isin(methods)].copy()

    alpha_by_cohort = (
        df[df["method"] == "Survival-SPOT"][["cancer", "selected_alpha_by_validation"]]
        .drop_duplicates("cancer")
        .rename(columns={"selected_alpha_by_validation": "selected_alpha"})
    )
    alpha_by_cohort["selected_alpha"] = pd.to_numeric(alpha_by_cohort["selected_alpha"], errors="coerce")
    selection_rows = [{
        "n_reported_successful_cohorts": int(alpha_by_cohort["cancer"].nunique()),
        "n_selected_alpha_eq_0": int((alpha_by_cohort["selected_alpha"].fillna(-1) == 0).sum()),
        "n_selected_alpha_gt_0": int((alpha_by_cohort["selected_alpha"].fillna(0) > 0).sum()),
        "cohorts_alpha_eq_0": ",".join(alpha_by_cohort.loc[alpha_by_cohort["selected_alpha"] == 0, "cancer"].astype(str)),
        "cohorts_alpha_gt_0": ",".join(alpha_by_cohort.loc[alpha_by_cohort["selected_alpha"] > 0, "cancer"].astype(str)),
    }]
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        selection_rows[0]["n_attempted_cohorts"] = int(summary["cancer"].nunique())
        selection_rows[0]["n_failed_cohorts"] = int((summary.get("status", "") == "failed").sum())
    if failure_path.exists():
        failures = pd.read_csv(failure_path)
        failures.to_csv(tables / "tcga_failed_cohorts.csv", index=False)

    pd.DataFrame(selection_rows).to_csv(tables / "tcga_alpha_selection_accounting.csv", index=False)

    wide_parts: List[pd.DataFrame] = []
    for metric in metrics:
        part = df.pivot_table(index="cancer", columns="method", values=metric, aggfunc="first")
        part.columns = [f"{c}__{metric}" for c in part.columns]
        wide_parts.append(part)
    wide = pd.concat(wide_parts, axis=1).reset_index()
    wide = wide.merge(alpha_by_cohort, on="cancer", how="left")
    cohort_info_cols = [
        "cancer", "n_patients", "n_events", "n_train", "n_val", "n_test",
        "gene_count", "candidate_pool_size", "cox_prior_method",
    ]
    cohort_info = df[cohort_info_cols].drop_duplicates("cancer")
    wide = cohort_info.merge(wide, on="cancer", how="right")
    wide.to_csv(tables / "tcga_all_cohort_method_comparison_wide.csv", index=False)

    summary_rows = []
    for method in methods:
        sub = df[df["method"] == method]
        row = {"method": method, "n_cohorts": int(sub["cancer"].nunique())}
        for metric in metrics:
            row[f"{metric}_mean_sd"] = mean_sd(sub[metric])
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(tables / "tcga_method_summary_mean_sd.csv", index=False)

    delta_rows = []
    baselines = [
        "Cox-filtered SPOT",
        "Cox-only risk score",
        "Variance-filtered SPOT",
        "Correlation network",
        "random prior",
        "inverse prior",
    ]
    for metric in metrics:
        for baseline in baselines:
            need = [f"{baseline}__{metric}", f"Survival-SPOT__{metric}"]
            if all(col in wide.columns for col in need):
                delta_rows.append(summarize_deltas(wide, metric, baseline=baseline))
    pd.DataFrame(delta_rows).to_csv(tables / "tcga_survival_spot_vs_all_baselines_paired_tests.csv", index=False)

    print(f"WROTE {tables / 'tcga_alpha_selection_accounting.csv'}")
    print(f"WROTE {tables / 'tcga_all_cohort_method_comparison_wide.csv'}")
    print(f"WROTE {tables / 'tcga_method_summary_mean_sd.csv'}")
    print(f"WROTE {tables / 'tcga_survival_spot_vs_all_baselines_paired_tests.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
