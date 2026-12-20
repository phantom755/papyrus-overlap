"""The guarded export must reject face and diagonal joins."""

from __future__ import annotations

import unittest

import numpy as np

from papyrus_overlap.connectivity import extent, guarded


class TestConnectivity(unittest.TestCase):
    def test_preserve_every_known_label(self):
        a = np.full((14, 14, 14), 2, np.uint8)
        a[5, 4, 4] = 1
        a[5, 4, 9] = 1
        a[0, 0, 0] = 0
        b = a.copy()
        b[5, 4, 5:9] = 1
        b[9, 6, 7] = 1
        b[5, 4, 1] = 0
        y, r = guarded(a, b)
        self.assertTrue((y[a != 2] == a[a != 2]).all())
        self.assertTrue((y[5, 4, 5:9] == 2).all())
        self.assertEqual(y[9, 6, 7], 1)
        self.assertEqual(y[5, 4, 1], 0)
        self.assertEqual(r["withheld"], 4)
        self.assertEqual(r["kept"], 1)
        self.assertEqual(r["face_joined_regions"], 1)
        self.assertEqual(r["full_separate_new_regions"], 1)
        b[0, 0, 0] = 1
        with self.assertRaises(ValueError):
            guarded(a, b)

    def test_diagonal_only(self):
        a = np.full((6, 6, 6), 2, np.uint8)
        a[1, 1, 1] = 1
        a[3, 3, 3] = 1
        b = a.copy()
        b[2, 2, 2] = 1
        y, r = guarded(a, b)
        np.testing.assert_array_equal(y, a)
        self.assertEqual(r["face_joined_regions"], 0)
        self.assertEqual(r["full_joined_regions"], 1)

    def test_original_component_can_grow(self):
        a = np.full((9, 9, 9), 2, np.uint8)
        a[0, 0, 0] = 1
        b = a.copy()
        b[0:7, 0, 0] = 1
        y, r = guarded(a, b)
        np.testing.assert_array_equal(y, b)
        self.assertEqual(r["kept"], 6)
        self.assertEqual(extent(a, b)["beyond_4_surface"], 2)

    def test_distance_without_original_foreground(self):
        a = np.full((7, 7, 7), 2, np.uint8)
        a[3, 3, 3] = 0
        b = a.copy()
        b[3, 3, 4] = 1
        self.assertEqual(extent(a, b)["beyond_64_surface"], 1)
        self.assertEqual(extent(a, b)["beyond_1_known"], 0)
        self.assertEqual(guarded(a, a)[1]["kept"], 0)
