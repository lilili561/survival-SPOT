import argparse
from pathlib import Path

import pandas as pd

from metrics import ensure_dir
from run_table2_available_baselines import FINAL_METRICS, standardize_spot_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-path",
        default="synthetic_results/raw/available_baselines_raw.csv",
    )
    parser.add_argument(
        "--out-dir",
        default="synthetic_results/summary",
    )
    args = parser.parse_args()
    raw_path = Path(args.raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(raw_path)
    frame = pd.read_csv(raw_path)
    standardized = pd.DataFrame(
        [standardize_spot_metrics(row) for row in frame.to_dict("records")]
    )
    out = Path(args.out_dir)
    ensure_dir(out)
    standardized.to_csv(
        out / "available_baselines_paper_raw.csv", index=False
    )
    metrics = [metric for metric in FINAL_METRICS if metric in standardized]
    summary = standardized.groupby(
        ["section", "method"], dropna=False
    )[metrics].agg(["mean", "std", "count"])
    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns.to_flat_index()
    ]
    summary.reset_index().to_csv(
        out / "available_baselines_summary.csv", index=False
    )
    print(f"standardized baseline rows={len(standardized)}")


if __name__ == "__main__":
    main()
