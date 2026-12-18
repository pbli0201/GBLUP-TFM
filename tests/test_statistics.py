"""Small deterministic checks of the published scoring conventions."""

from fractions import Fraction
from pathlib import Path
import sys
import unittest
from io import StringIO
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from contract import MODELS, TRAITS
from combine_predictions import combine
from score import metrics
from statistics_core import _test
from gblup_tfm.seeds import model_seeds


class ScoringChecks(unittest.TestCase):
    def test_squared_error_and_correlation(self):
        y = np.array([-1.0, 0.0, 1.0])
        values = metrics(y, y + 1, 2)
        self.assertTrue(np.isclose(values["PCC"], 1.0))
        self.assertTrue(np.isclose(values["nRMSE"], 0.5))
        self.assertTrue(np.isclose(values["R2"], -0.5))

    def test_alignment_and_weights(self):
        frame = pd.DataFrame(
            {
                "Row": range(10),
                "OuterFold": np.arange(10) % 5,
                "Target": np.arange(10),
                "h2": 0.4,
                "Weight": 0.25,
            }
        )
        for i, model in enumerate(MODELS[:6]):
            frame[model] = frame.Target + i
        for model in MODELS[4:6]:
            frame["GBLUP-" + model] = frame.GBLUP + frame.Weight * (frame[model] - frame.GBLUP)

        def stream(x):
            return StringIO(x.to_csv(index=False))

        def join(x):
            return combine(stream(frame), stream(x), stream(frame.iloc[::-1]))

        np.testing.assert_allclose(join(frame)[MODELS], frame[MODELS])
        with self.assertRaisesRegex(ValueError, "rows and outer folds"):
            join(frame.assign(Row=frame.Row + 1))
        with self.assertRaisesRegex(ValueError, "bounded weight"):
            join(frame.assign(Weight=1.1))
        with self.assertRaisesRegex(ValueError, "disagree"):
            join(frame.assign(Weight=0.5))

    def test_signed_ranks(self):
        vals = [Fraction(1, 3), Fraction(2, 6), -1, 0]
        tests = _test(vals)
        self.assertTrue(tests["Test_Pairs"] == 3 and tests["Zero_Pairs"] == 1)
        self.assertTrue(tests["Positive_Rank_Sum"] == tests["Negative_Rank_Sum"] == 3)
        self.assertTrue(tests["P_Value"] == 1)
        self.assertTrue(_test([1, 2, 3, 4])["P_Value"] == 0.125)

    def test_study_seeds(self):
        self.assertTrue(len(set(MODELS)) == 8)
        tags = {
            "Soybean": "soy",
            "Pig": "pig",
            "Spruce": "spruce",
            "Huaxi cattle": "huaxi",
            "Chicken": "chicken",
        }
        for name, traits in TRAITS.items():
            for trait in traits:
                for model in ("classical", "TabPFN-3.5", "TabICLv2"):
                    self.assertTrue(model_seeds(tags[name], trait, model).shape == (5, 4))
