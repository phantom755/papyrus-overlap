"""Check the analysis independently of PyTorch and CT data."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.compare import NAMES, compare


def row(variant, seed=441):
    fg = 2 if variant == "extra" else 1
    return {
        "variant": variant,
        "seed": seed,
        "steps": 5,
        "updates": 5,
        "batch": 1,
        "fit_count": 9,
        "test_count": 2,
        "initial_sha256": str(seed),
        "by_crop": {
            "01": {"tp": fg, "fp": 0, "fn": 2 - fg},
            "02": {"tp": 10, "fp": 0, "fn": 0},
        },
        "overall": {"tp": 10 + fg, "fp": 0, "fn": 2 - fg},
    }


class TestPaired(unittest.TestCase):
    def test_no_pseudoreplication(self):
        rows = [row(k, s) for s in (441, 7081) for k in NAMES]
        out = compare(rows)
        extra = out["paired_vs_original"]["extra"]
        self.assertEqual(out["crops"], 2)
        self.assertAlmostEqual(extra["delta_mean_crop_dice"], 1 / 6)
        self.assertAlmostEqual(extra["delta_pooled_dice"], 1 / 23)
        self.assertEqual(extra["improved"], 1)
        np.testing.assert_allclose(extra["percentile_95_crop_resampling"], [0, 1 / 3])
        self.assertEqual(extra["tied"], 1)
        self.assertEqual(out["paired_vs_original"]["strict"]["delta_mean_crop_dice"], 0)
        self.assertEqual(compare(rows[::-1]), out)

    def test_ids_and_setup(self):
        for key, new in [("initial_sha256", "x"), ("steps", 4), ("fit_count", 2)]:
            rows = [row(k) for k in NAMES]
            rows[0][key] = new
            with self.assertRaises(ValueError):
                compare(rows)
        with self.assertRaises(ValueError):
            compare([row(k) for k in NAMES[1:]])
        with self.assertRaises(ValueError):
            compare([row(k) for k in NAMES] + [row("extra")])

    def test_changed_reference(self):
        rows = [row(k) for k in NAMES]
        rows[1]["by_crop"]["01"]["fn"] += 1
        rows[1]["overall"]["fn"] += 1
        with self.assertRaisesRegex(ValueError, "held-out"):
            compare(rows)
