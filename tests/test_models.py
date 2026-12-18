"""Offline invariants for split construction, weighting and learner inputs."""

import unittest
import numpy as np

from gblup_tfm import convex_weight, nested_folds
from gblup_tfm.classical import MODELS, _distances, candidate_grid, choose
from gblup_tfm.splits import products, scale


class PredictionChecks(unittest.TestCase):
    def test_convex_combination(self):
        g = np.array([0.1, 0.5, 0.2])
        t = np.array([0.4, 0.1, 0.5])
        for slope in (-1, 0.63, 2):
            w = convex_weight(g + slope * (t - g), g, t)
            self.assertTrue(np.isclose(w, np.clip(slope, 0, 1)))

    def test_inner_loss_and_ties(self):
        keys = [key for m in MODELS for key in candidate_grid(m)]
        self.assertTrue(len(set(keys)) == 24)
        data = []
        for n in (1, 1, 4):
            preds = {key: np.ones(n) for key in keys}
            preds[keys[-1]] = np.full(n, 0.0 if n == 4 else 1.6)
            data.append((np.zeros(n), preds))
        result = choose(data)
        self.assertTrue(result["GBoost"] == keys[0])
        self.assertTrue(result["LightGBM"] == keys[8])
        self.assertTrue(result["RBF-SVR"] == keys[-1])

    def test_training_only_distances(self):
        x = np.array([[0, 1, 0], [1, 1, 2], [2, 1, 0], [1, 0, 1]])
        d, count = _distances(x, np.arange(3), np.array([3]), None, None, "FullSNP")
        self.assertTrue(count == 2)
        a = x[:, [0, 2]]
        expected = (((a[:, None] - a[:3]) / a[:3].std(axis=0)) ** 2).sum(axis=-1)
        np.testing.assert_allclose(d, expected, atol=1e-12)
        gram, total, hetero, _ = products(x[:3])
        freq = a[:3].mean(axis=0) / 2
        self.assertTrue(np.isclose(scale(gram, total, hetero), (2 * freq * (1 - freq)).sum()))

    def test_groups_and_nested_folds(self):
        groups = np.repeat(np.arange(20), 2)
        geometry = products(np.repeat(np.eye(20), 2, axis=0))
        for protocol, kwargs in (("random", {}), ("grouped", {"clusters": groups})):
            outer, inner = nested_folds(geometry, protocol, **kwargs)
            self.assertTrue(np.all(outer[::2] == outer[1::2]))
            self.assertTrue(np.all(inner[::2] == inner[1::2]))
            for k in range(5):
                self.assertTrue(np.all(inner[outer == k, k] == -1))
                self.assertTrue(set(inner[outer != k, k]) == {0, 1, 2})


if __name__ == "__main__":
    unittest.main()
