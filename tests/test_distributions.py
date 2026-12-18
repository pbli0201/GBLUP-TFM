"""Analytic checks for the distribution calculations, without estimator fitting."""

import unittest

import numpy as np

from gblup_tfm.distributions import LEVELS, coupled_gaussian, gblup_sd, native_quantiles
from gblup_tfm.splits import products


class DistributionTests(unittest.TestCase):
    def test_fixed_effect_uncertainty(self):
        # The query is at the training centroid. Residual variance contributes
        # 2 units, and uncertainty in the intercept contributes one more.
        geometry = products([[0, 2], [2, 0], [1, 1]])
        sd = gblup_sd(geometry, [0, 1], [2], 1.0, 2.0)
        np.testing.assert_allclose(sd, [np.sqrt(3.0)])
        with self.assertRaises(ValueError):
            gblup_sd(geometry, [0, 1], [2], 1.0, 2.0, batch=[0, 0, 1])

    def test_cross_fitted_scale_and_pooled_location(self):
        mean, sd = coupled_gaussian(
            [1, 2, 4],
            [0, 0, 0],
            [2, 2, 2],
            [0, 1, 2],
            [2, 4],
            [6, 8],
            weight=0.25,
            held_weights=[0, 0.5, 1],
        )
        np.testing.assert_allclose(mean, [3, 5])
        np.testing.assert_allclose(sd, np.std([1, 1, 2], ddof=1))

    def test_quantile_orientation(self):
        class Response:
            def predict(self, query, output_type, **kwargs):
                levels = kwargs["quantiles"] if output_type == "full" else kwargs["alphas"]
                q = np.asarray(levels)[None, :] + query
                return {"mean": q[:, 499], "quantiles": q.T if output_type == "full" else q}

        for model in ("TabPFN-3.5", "TabICLv2"):
            mean, q = native_quantiles(model, Response(), np.array([[0.0], [1.0]]))
            np.testing.assert_allclose(mean, [0.5, 1.5])
            np.testing.assert_allclose(q[:, [49, 949]], [[0.05, 0.95], [1.05, 1.95]])
            self.assertTrue(q.shape == (2, len(LEVELS)))


if __name__ == "__main__":
    unittest.main()
