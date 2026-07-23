import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import ensure_dir, load_true_graph_edges, prior_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frozen-root", default="frozen_spot_baseline")
    p.add_argument("--survival-dir", default="synthetic_results/survival_data")
    p.add_argument("--prior-dir", default="synthetic_results/priors")
    p.add_argument("--out-dir", default="synthetic_results/raw")
    p.add_argument("--node-class", default="large")
    p.add_argument("--graph-count", type=int, default=10)
    p.add_argument("--regimes", nargs="+", default=["module_aligned", "random_gene", "null", "shuffled", "misleading", "weak_signal", "dispersed_gene"])
    p.add_argument("--prior-types", nargs="+", default=["raw_cox_prior", "random_prior", "permuted_mapping", "inverse_prior"])
    args = p.parse_args()

    rows = []
    for idx in range(args.graph_count):
        gid = f"{args.node_class}_{idx}"
        true_edges, _, _, d = load_true_graph_edges(Path(args.frozen_root) / "data" / "test" / gid)
        for regime in args.regimes:
            meta = json.loads((Path(args.survival_dir) / regime / gid / "survival_metadata.json").read_text(encoding="utf-8"))
            module = [int(x) for x in meta.get("hidden_module", meta.get("selected_genes", []))]
            for prior_type in args.prior_types:
                prior_path = Path(args.prior_dir) / regime / gid / prior_type / "survival_prior.npy"
                if not prior_path.exists():
                    rows.append({"graph_id": gid, "regime": regime, "prior_type": prior_type, "failure_message": "missing prior"})
                    continue
                S = np.load(prior_path)
                rec = prior_metrics(S, module, true_edges)
                rec.update({
                    "graph_id": gid,
                    "regime": regime,
                    "prior_type": prior_type,
                    "module_density": meta.get("module_density", np.nan),
                    "global_density": meta.get("global_density", np.nan),
                })
                gd = rec["global_density"]
                rec["edge_enrichment_ratio"] = rec["module_density"] / gd if gd and np.isfinite(gd) else np.nan
                rows.append(rec)
    raw_dir = Path(args.out_dir)
    ensure_dir(raw_dir)
    df = pd.DataFrame(rows)
    df.to_csv(raw_dir / "prior_calibration_raw.csv", index=False)
    summary_dir = Path("synthetic_results/summary")
    ensure_dir(summary_dir)
    if not df.empty:
        df.groupby(["regime", "prior_type"]).mean(numeric_only=True).reset_index().to_csv(summary_dir / "prior_calibration_summary.csv", index=False)
    print(f"evaluated priors: {len(rows)}")


if __name__ == "__main__":
    main()
