"""Validate abstention, held-out annotation recovery and context counting."""

from __future__ import annotations

import unittest

import numpy as np

from papyrus_overlap.context import measure, window_sum
from papyrus_overlap.transfer import transfer


class TestSupervision(unittest.TestCase):
    def setUp(self):
        self.ct = np.random.default_rng(7).integers(
            0, 256, (24, 34, 32), dtype=np.uint8
        )
        self.label = np.full_like(self.ct, 2)
        self.fg = np.zeros_like(self.ct)
        self.bg = np.zeros_like(self.ct)
        self.y = np.full_like(self.ct, 2)

    def test_recover_unknown_labels_only(self):
        # Hidden foreground is supported by two peers.
        self.fg[12, 12, 12] = 2
        self.y[12, 12, 12] = 1
        self.bg[12, 18, 12] = 1
        self.y[12, 18, 12] = 0
        self.fg[2, 12, 12] = 1
        self.y[2, 12, 12] = 1
        a, b, row = transfer(
            self.ct, self.label, self.ct.copy(), self.y, self.fg, self.bg
        )
        self.assertEqual(row["added_surface"], 1)
        self.assertEqual(row["added_background"], 1)
        self.assertEqual(row["added_surface_multiple_votes"], 1)
        self.assertEqual(a[2, 12, 12], 2)
        np.testing.assert_array_equal(a, b)

    def test_hide_source_from_votes(self):
        # In the fifth case the other votes conflict. In the last case
        # there is no other source. Neither contributes to the score.
        loc = (12, 12, slice(12, 18))
        self.label[loc] = [1, 0, 1, 0, 0, 1]
        self.fg[loc] = [2, 0, 1, 1, 1, 1]
        self.bg[loc] = [0, 2, 2, 1, 2, 0]
        a, b, row = transfer(self.ct, self.label, self.ct, self.y, self.fg, self.bg)
        np.testing.assert_array_equal(a, self.label)
        self.assertEqual(row["comparable"], 5)
        self.assertEqual(row["accepted"], 4)
        self.assertEqual(row["strict_abstentions"], 3)
        for k in ("tp", "fp", "tn", "fn"):
            self.assertEqual(row[k], 1)
        np.testing.assert_array_equal(b[loc], [1, 0, 2, 2, 2, 1])

    def test_multiple_votes_exclude_self(self):
        loc = (12, 12, slice(12, 20))
        self.label[loc] = [1, 1, 0, 0, 2, 2, 2, 2]
        self.fg[loc] = [2, 3, 2, 0, 1, 2, 0, 0]
        self.bg[loc] = [0, 0, 1, 2, 0, 0, 1, 2]
        self.y[loc] = [1, 1, 2, 0, 1, 1, 0, 0]
        a, _, row = transfer(
            self.ct, self.label, self.ct, self.y, self.fg, self.bg, min_votes=2
        )
        np.testing.assert_array_equal(a[loc], [1, 1, 0, 0, 2, 1, 2, 0])
        self.assertEqual(row["accepted"], 2)
        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fp"], 1)
        self.assertEqual(row["comparable"], 4)
        self.assertEqual(row["added_surface"], 1)
        self.assertEqual(row["added_background"], 1)
        with self.assertRaises(ValueError):
            transfer(
                self.ct, self.label, self.ct, self.y, self.fg, self.bg, min_votes=0
            )

    def test_bad_votes(self):
        self.label[9, 9, 9] = 0
        with self.assertRaises(ValueError):
            transfer(self.ct, self.label, self.ct, self.y, self.fg, self.bg)

    def test_no_transfer_across_an_intensity_change(self):
        different = self.ct.copy()
        different[10, 10, 10] ^= 1
        self.y[10, 10, 13:15] = 1
        self.fg[10, 10, 13:15] = 1
        a, _, row = transfer(self.ct, self.label, different, self.y, self.fg, self.bg)
        self.assertEqual(row["added_surface"], 1)
        self.assertEqual(a[10, 10, 13], 2)
        self.assertEqual(a[10, 10, 14], 1)

    def test_cube_sum(self):
        cube = np.arange(6 * 5 * 7).reshape((6, 5, 7))
        for window in (1, 2, 3):
            expected = np.lib.stride_tricks.sliding_window_view(
                cube, (window,) * 3
            ).sum((-1, -2, -3))
            np.testing.assert_array_equal(expected, window_sum(cube, window))

    def test_boundary_windows(self):
        counts = {
            k: np.ones((3, 3, 6), dtype=int)
            for k in [
                "seen",
                "known",
                "foreground",
                "central_known",
                "central_foreground",
            ]
        }
        sources = [
            {"lower": [0, 0, 0], "upper": [3, 3, 4]},
            {"lower": [0, 0, 3], "upper": [3, 3, 6]},
        ]
        full = measure(counts, sources, 3, 1)
        self.assertEqual(
            full["consensus"], {"all": 4, "fits_one_source": 3, "spans_sources": 1}
        )
        counts["seen"][1, 1, 2] = 0
        partial = measure(counts, sources, 3, 1)
        self.assertEqual(partial["consensus"]["spans_sources"], 0)
