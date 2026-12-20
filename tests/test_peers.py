"""Verify peer counts against explicit removal of one annotation."""

from __future__ import annotations

import unittest
from collections import Counter

import numpy as np

from papyrus_overlap.peers import histogram, score


class PeerStudy(unittest.TestCase):
    def test_held_vote(self):
        counts = Counter({(2, 0): 3, (2, 1): 5, (1, 1): 7, (0, 3): 10, (1, 0): 1000})
        result = score(counts)
        uni = result["unanimous"]
        self.assertEqual((uni["tp"], uni["fp"], uni["tn"], uni["fn"]), (6, 12, 30, 7))
        self.assertEqual(uni["answered"], 55)
        self.assertEqual(result["uniform_peer"]["answered"], 65)
        self.assertEqual(result["uniform_when_disputed"]["answered"], 10)
        self.assertEqual(result["unanimous_multiple"]["answered"], 35)
        self.assertEqual(result["one_peer"]["answered"], 20)
        self.assertAlmostEqual(result["uniform_peer"]["fn"], 12)
        self.assertNotIn("majority_without_ties", score({(1, 0): 50}))

    def test_majority(self):
        r = score({(3, 1): 2})
        self.assertEqual(r["majority_without_ties"]["tp"], 6)
        self.assertEqual(r["majority_without_ties"]["fp"], 2)
        self.assertEqual(r["unanimous"]["answered"], 2)
        self.assertEqual(r["uniform_peer"]["tp"], 4)

    def test_only_textured_voxels(self):
        x = np.zeros((15, 15, 15), "u1")
        x[0, 0, 0] = 28
        v = np.full((9, 9, 9), 1, "u1")
        self.assertEqual(histogram(x, v, v), Counter({(1, 1): 1}))
        self.assertEqual(histogram(x, v * 0, v), Counter())
        with self.assertRaises(ValueError):
            histogram(x[1:], v, v)
