"""Known examples for the secondary threshold-free metrics."""

import unittest

import numpy as np

from experiments.ranking import histogram, metrics


class Rankings(unittest.TestCase):
    def test_perfect_reversed_and_flat(self):
        y = np.array([0, 0, 1, 1, 2, 2])
        q = np.array([-900.0, -1.0, 1.0, 99.0, 999.0, -1000.0])
        self.assertEqual(
            metrics(histogram(q, y)), {"roc_auc": 1.0, "ap": 1.0, "prevalence": 0.5}
        )
        reverse = metrics(histogram(-q, y))
        self.assertEqual(reverse["roc_auc"], 0.0)
        self.assertAlmostEqual(reverse["ap"], (1 / 3 + 2 / 4) / 2)
        self.assertEqual(
            metrics(histogram(q * 0, y)), {"roc_auc": 0.5, "ap": 0.5, "prevalence": 0.5}
        )

    def test_tied_threshold(self):
        h = histogram(np.array([2.0, 1.0, 1.0]), np.array([1, 1, 0]))
        self.assertEqual(metrics(h)["roc_auc"], 0.75)
        self.assertAlmostEqual(metrics(h)["ap"], 0.5 * (1 + 2 / 3))
        self.assertAlmostEqual(metrics(h)["prevalence"], 2 / 3)
        with self.assertRaises(ValueError):
            metrics(h * 0)
        with self.assertRaises(ValueError):
            histogram(np.array([np.nan]), np.array([2]))
