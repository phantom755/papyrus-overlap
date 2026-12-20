"""Exact source checks for the private gallery."""

import base64
import unittest

import numpy as np

from papyrus_overlap.examples import example, patch
from papyrus_overlap.fusion import Source
from papyrus_overlap.registration import Pose


def decode(s):
    return np.frombuffer(base64.b64decode(s), np.uint8).reshape(13, 13, 13)


class Gallery(unittest.TestCase):
    def setUp(self):
        a = np.random.default_rng(14).integers(0, 256, (19, 20, 21), dtype=np.uint8)
        b = np.zeros_like(a)
        b[9, 5, 13] = 1
        target = b.copy()
        target[9, 5, 13] = 2
        self.pos = (9, 5, 13)
        self.a = Source.register("a", Pose(), a, target)
        self.b = Source.register(
            "b", Pose((1, -2, 3), (0, 19, 0)), a[:, ::-1].copy(), b[:, ::-1].copy()
        )
        self.y = b
        self.poses = {
            "a": {"root": "a", "axes": [1, 2, 3], "delta": [0, 0, 0]},
            "b": {"root": "a", "axes": [1, -2, 3], "delta": [0, 19, 0]},
        }

    def run_gallery(self):
        return example(self.a, [self.a, self.b], self.y, self.poses, 6)

    def test_flip_and_padding(self):
        result = self.run_gallery()
        self.assertEqual((result["n"], result["shown"]), (1, 1))
        a, y, b = result["cells"]
        self.assertEqual(b["anchor"], [9, 14, 13])
        self.assertEqual(a["anchor"], [9, 5, 13])
        self.assertEqual(a["ct"], y["ct"])
        self.assertEqual(y["ct"], b["ct"])
        self.assertEqual(
            [int(decode(r["mask"])[6, 6, 6]) for r in [a, y, b]], [2, 1, 1]
        )
        self.assertTrue(np.all(decode(b["mask"])[:, 0] == 255))
        self.assertEqual(int(decode(result["strict"]).sum()), 1)

    def test_missing_or_false_donor(self):
        self.b.image[9, 5, 16] ^= 1
        with self.assertRaisesRegex(ValueError, "Missing exact source"):
            self.run_gallery()
        self.b.image[9, 5, 16] ^= 1
        self.b.labels[self.pos] = 2
        with self.assertRaisesRegex(ValueError, "Missing exact source"):
            self.run_gallery()

    def test_missing_targets_and_overwrites(self):
        self.y = self.a.labels.copy()
        self.assertIsNone(self.run_gallery())
        self.y[4, 5, 6] = 1
        with self.assertRaisesRegex(ValueError, "preserve"):
            self.run_gallery()

    def test_patch_outside(self):
        self.assertTrue((patch(self.y, [-20, 3, 2], 4, 255) == 255).all())
