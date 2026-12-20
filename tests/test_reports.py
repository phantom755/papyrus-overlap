"""Independent tests of native coordinate recovery, isolation and split checks."""

from __future__ import annotations

import base64
import unittest

import numpy as np

from papyrus_overlap.registration import Pose
from papyrus_overlap.review import crop_group, extract
from papyrus_overlap.splits import existing, repeat


class Reports(unittest.TestCase):
    def test_conflict_in_native_coordinates(self):
        transform = Pose((2, -1, 3), (22, 0, 1))
        left = np.arange(24**3, dtype=np.uint16).reshape((24,) * 3).astype("u1")
        center = np.array([11, 10, 9])
        right = np.zeros_like(left)
        index = tuple(transform.inverse().apply(center))
        right[index] = left[tuple(center)]
        records = {
            "a": {"root": "a", "axes": (1, 2, 3), "delta": (0, 0, 0)},
            "b": {"root": "a", "axes": transform.axes, "delta": transform.delta},
        }
        masks = {k: np.zeros_like(left) for k in records}
        masks["b"][index] = 1

        def load(name, field):
            if field == "label_sha256":
                return masks[name]
            return left if name == "a" else right

        cluster = {
            "group": "a",
            "n": 1,
            "samples": {"a": {}, "b": {}},
            "points": [{"zyx": center.tolist(), "labels": {"a": 0, "b": 1}}],
        }
        data = crop_group(cluster, records, load, 5)
        self.assertEqual(data["cells"][1]["anchor"], list(index))
        for k, row in enumerate(data["cells"]):
            for field, expected in [("ct", left[tuple(center)]), ("mask", k)]:
                self.assertEqual(base64.b64decode(row[field])[11**3 // 2], expected)
        masks["b"][index] = 0
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            crop_group(cluster, records, load, 5)

    def test_no_wraparound(self):
        x = np.arange(27, dtype=np.uint8).reshape((3,) * 3)
        grid = np.array([[-1, 0, 0], [1, 1, 1], [0, 3, 0]])
        np.testing.assert_array_equal(extract(x, Pose(), grid, 255), [255, 13, 255])

    def test_existing_split_is_total_and_unique(self):
        records = [{"sample": "a", "fold": "test"}, {"sample": "b", "fold": "train"}]
        self.assertEqual(existing(records, "ab", "fold"), {"a": "test", "b": "train"})
        for bad in [
            records[:1],
            records + records,
            records + [{"sample": "c", "fold": "train"}],
        ]:
            with self.assertRaises(ValueError):
                existing(bad, "ab", "fold")

    def test_repeated_splits(self):
        result = repeat(["a", "b"], [{"a": "a", "b": "b", "rich_exact": 100}], 2, 10)
        self.assertEqual(result["values"]["cross_fold_pairs"], [1] * 5)
