import argparse
from pathlib import Path

import pandas as pd

from metrics import ensure_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frozen-root", default="frozen_spot_baseline")
    p.add_argument("--raw-dir", default="synthetic_results/raw")
    p.add_argument("--out-dir", default="synthetic_results/summary")
    args = p.parse_args()
    raw_dir = Path(args.raw_dir)
    frames = []
    for name in ["survival_spot_alpha_raw.csv", "survival_feature_network_baselines_raw.csv", "phenotype_node_baseline_raw.csv"]:
        path = raw_dir / name
        if path.exists():
            df = pd.read_csv(path)
            df["source_file"] = name
            frames.append(df)
    out = Path(args.out_dir)
    ensure_dir(out)
    if frames:
        all_df = pd.concat(frames, ignore_index=True, sort=False)
        keys = [c for c in ["regime", "method", "alpha", "prior_type"] if c in all_df.columns]
        summary = all_df.groupby(keys, dropna=False).agg({
            "edge_count": "mean",
            "f1": "mean",
            "precision": "mean",
            "recall": "mean",
            "module_edge_f1": "mean",
            "module_edge_precision": "mean",
            "module_edge_recall": "mean",
        }).reset_index()
    else:
        summary = pd.DataFrame()
    summary.to_csv(out / "edge_budget_summary.csv", index=False)
    report = Path("synthetic_results/reports/edge_budget_report.md")
    ensure_dir(report.parent)
    report.write_text(
        "# Edge-Budget Analysis\n\n"
        "This file summarizes available score/network methods by observed edge counts. "
        "Where methods expose only selected edges, exact re-thresholding is not always possible; failures or missing score surfaces are not imputed.\n",
        encoding="utf-8",
    )
    print(f"edge budget rows={len(summary)}")


if __name__ == "__main__":
    main()
