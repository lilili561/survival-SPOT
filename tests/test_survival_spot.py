import unittest

import numpy as np

from baselines.sa_ml4s_dcd import Discovery
from baselines.survival_sa_ml4s_dcd import (
    _adaptive_edge_penalty,
    _fuse,
    _quantile_calibrate,
)
from scripts.synthetic.build_survival_priors import stable_name_seed as prior_seed
from scripts.synthetic.generate_synthetic_survival import stable_name_seed as outcome_seed


class SurvivalSpotTest(unittest.TestCase):
    def setUp(self):
        self.base = np.array([
            [0.0, 0.1, 0.7, 0.3],
            [0.1, 0.0, 0.2, 0.8],
            [0.7, 0.2, 0.0, 0.4],
            [0.3, 0.8, 0.4, 0.0],
        ])
        self.survival = np.array([
            [0.0, 0.9, 0.1, 0.4],
            [0.9, 0.0, 0.3, 0.8],
            [0.1, 0.3, 0.0, 0.2],
            [0.4, 0.8, 0.2, 0.0],
        ])

    def test_alpha_zero_is_exact_spot_posterior(self):
        fused, _ = _fuse(
            self.base, self.survival, alpha=0.0,
            fusion="linear", calibration="quantile",
        )
        np.testing.assert_array_equal(fused, self.base)

    def test_quantile_calibration_preserves_survival_order_and_base_scale(self):
        calibrated = _quantile_calibrate(self.survival, self.base)
        upper = np.triu_indices_from(self.base, k=1)
        np.testing.assert_allclose(
            np.sort(calibrated[upper]), np.sort(self.base[upper])
        )
        order = np.argsort(self.survival[upper], kind="mergesort")
        self.assertTrue(np.all(np.diff(calibrated[upper][order]) >= 0))

    def test_adaptive_penalty_is_budget_neutral_and_monotone(self):
        calibrated = _quantile_calibrate(self.survival, self.base)
        penalty = _adaptive_edge_penalty(calibrated, alpha=0.2, gamma=1.0)
        upper = np.triu_indices_from(penalty, k=1)
        self.assertAlmostEqual(float(np.mean(penalty[upper])), 1.0, places=12)
        high = np.unravel_index(np.argmax(calibrated), calibrated.shape)
        nonzero = calibrated.copy()
        np.fill_diagonal(nonzero, np.inf)
        low = np.unravel_index(np.argmin(nonzero), nonzero.shape)
        self.assertLess(penalty[high], penalty[low])
        np.testing.assert_array_equal(
            _adaptive_edge_penalty(calibrated, alpha=0.0), np.ones_like(calibrated)
        )

    def test_default_l0_loss_equals_all_one_weighted_loss(self):
        learner = Discovery(lamda=0.05)
        learner.X_ = np.array([[0.2, -0.3], [1.0, 0.5], [-0.4, 0.8]])
        params = np.array([0.0, 0.1, -0.2, 0.0, 0.0, 0.05, 0.0, 0.0])
        Z = {0: np.zeros((3, 2)), 1: np.zeros((3, 2))}
        structure_penalty = lambda _w1, _w2: 0.0
        default = learner.primal_loss(params, 1.0, 0.0, Z, structure_penalty)
        weighted = learner.primal_loss(
            params, 1.0, 0.0, Z, structure_penalty, np.ones(8)
        )
        self.assertAlmostEqual(float(default), float(weighted), places=12)

    def test_named_seeds_are_stable_across_pipeline_steps(self):
        self.assertEqual(prior_seed("module_aligned"), outcome_seed("module_aligned"))
        self.assertNotEqual(prior_seed("module_aligned"), prior_seed("null"))


if __name__ == "__main__":
    unittest.main()
