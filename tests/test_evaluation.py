import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from make_features import fit_training_rows, split_rows
from evaluate_model import lift_at_k, build_lift_gain_table


class EvaluationTests(unittest.TestCase):
    def test_split(self):
        y = np.tile([0, 1], 50)
        train, test = split_rows(y)
        self.assertEqual((len(train), len(test)), (80, 20))
        self.assertFalse(set(train) & set(test))
        self.assertEqual(y[test].sum(), 10)

    def test_unseen_holdout(self):
        df = pd.DataFrame({"amount": [1., 3., 999.], "plan": ["a", "b", "unseen"]})
        prep = fit_training_rows(df, np.array([0, 1]))
        self.assertAlmostEqual(prep.named_transformers_["num"]["scaler"].mean_[0], 2.)
        self.assertEqual(prep.transform(df.iloc[[2]])[0, 1:].sum(), 0.)

    def test_lift(self):
        y = np.arange(1409) % 2
        scores = np.ones(len(y))
        row = build_lift_gain_table(y, scores).iloc[0]
        self.assertEqual(row.customers_in_bin, 141)
        self.assertAlmostEqual(row.lift, lift_at_k(y, scores))
        self.assertAlmostEqual(row.lift, y[:141].mean() / y.mean())
