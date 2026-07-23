import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.synthetic.collect_synthetic_results import (
    PAIR_METRICS,
    paired_spot_comparison,
    summarize_metrics,
)
from scripts.synthetic.metrics import module_edge_metrics
from scripts.synthetic.run_survival_spot_grid import plan
from scripts.synthetic.run_table2_available_baselines import (
    standardize_spot_metrics,
)


class ReportingMetricsTest(unittest.TestCase):
    def test_empty_prediction_metrics_are_finite_and_match_spot_convention(self):
        result = module_edge_metrics(
            pred_edges=set(),
            true_edges={(0, 1)},
            module=[0, 1],
            d=2,
        )
        self.assertEqual(result["module_skeleton_f1"], 0.0)
        self.assertEqual(result["module_skeleton_tpr"], 0.0)
        self.assertEqual(result["module_skeleton_fdr"], 1.0)

    def test_module_and_onehop_have_f1_tpr_fdr(self):
        result = module_edge_metrics(
            pred_edges={(0, 1), (0, 2)},
            true_edges={(0, 1), (1, 2)},
            module=[0, 1],
            d=3,
        )
        self.assertEqual(result["module_skeleton_f1"], 1.0)
        self.assertEqual(result["module_skeleton_tpr"], 1.0)
        self.assertEqual(result["module_skeleton_fdr"], 0.0)
        self.assertEqual(result["onehop_skeleton_f1"], 0.5)
        self.assertEqual(result["onehop_skeleton_tpr"], 0.5)
        self.assertEqual(result["onehop_skeleton_fdr"], 0.5)

    def test_paired_table_contains_every_metric_triplet(self):
        rows = []
        for graph_id in ["large_0", "large_1"]:
            for tier, alpha, higher, lower in [
                ("alpha0_spot_cache", 0.0, 0.5, 0.4),
                ("main_grid", 0.2, 0.6, 0.3),
            ]:
                row = {
                    "graph_id": graph_id,
                    "experiment_tier": tier,
                    "regime": "module_aligned",
                    "prior_type": "raw_cox_prior",
                    "alpha": alpha,
                }
                for _, label, column, direction in PAIR_METRICS:
                    row[column] = lower if direction == "lower" else higher
                rows.append(row)
        paired = paired_spot_comparison(pd.DataFrame(rows), 0.2)
        self.assertEqual(len(paired), len(PAIR_METRICS))
        fdr = paired[paired["metric"] == "FDR"]
        self.assertTrue((fdr["wins"] == 2).all())
        self.assertTrue((fdr["mean_difference"] < 0).all())

    def test_paper_summary_has_explicit_mean_std_count(self):
        frame = pd.DataFrame({
            "method": ["A", "A"],
            "module_skeleton_f1": [0.4, 0.6],
            "module_skeleton_tpr": [0.5, 0.7],
            "module_skeleton_fdr": [0.3, 0.2],
        })
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "summary.csv"
            summarize_metrics(
                frame,
                ["method"],
                [
                    "module_skeleton_f1",
                    "module_skeleton_tpr",
                    "module_skeleton_fdr",
                ],
                path,
            )
            summary = pd.read_csv(path)
        self.assertIn("module_skeleton_f1_mean", summary.columns)
        self.assertIn("module_skeleton_tpr_std", summary.columns)
        self.assertIn("module_skeleton_fdr_count", summary.columns)

    def test_baseline_aliases_match_original_spot_columns(self):
        row = standardize_spot_metrics({
            "f1": 0.7, "recall": 0.8, "fdr": 0.2,
            "skl_f1": 0.9, "skl_recall": 0.85, "skl_fdr": 0.1,
            "arrowhead_f1": 0.6, "arrowhead_recall": 0.65,
            "arrowhead_fdr": 0.3, "tail_f1": 0.5,
            "tail_recall": 0.55, "tail_fdr": 0.4,
        })
        self.assertEqual(row["pag_tpr"], 0.8)
        self.assertEqual(row["skl_tpr"], 0.85)
        self.assertEqual(row["arrowhead_tpr"], 0.65)
        self.assertEqual(row["tail_tpr"], 0.55)

    def test_submission_plan_sizes(self):
        self.assertEqual(len(plan("primary_10graph")), 20)
        self.assertEqual(len(plan("controls_10graph")), 50)
        self.assertEqual(len(plan("sensitivity_3graph")), 33)
        self.assertEqual(len(plan("formal_10graph")), 103)


if __name__ == "__main__":
    unittest.main()
