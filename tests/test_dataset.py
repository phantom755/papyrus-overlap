"""End-to-end checks of map-style loading and fold restrictions."""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import zarr

from papyrus_overlap.dataset import Windows


class TestWindows(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.csv = self.d / "windows.csv"
        self.folds = self.d / "folds.csv"
        self.folds.write_text("sample,fold\na,0\nb,0\nc,1\n")
        self.csv.write_text(
            "group,edge,z,y,x,spans_sources,known,surface\na,4,0,0,0,1,48,4\na,4,0,0,1,0,48,4\n"
        )
        group = zarr.open_group(str(self.d / "a.zarr"), mode="w-")
        group.attrs.update(
            {"complete": True, "sources": [{"name": k} for k in ["a", "b"]]}
        )
        self.x = np.arange(4 * 4 * 5, dtype=np.uint8).reshape((4, 4, 5))
        y = np.zeros_like(self.x)
        y[1, 1, :] = 1
        y[-1] = 2
        for key, a in [("ct", self.x), ("labels", y), ("owner", np.ones_like(y))]:
            group.create_dataset(key, data=a, chunks=(2, 2, 2), dtype="u1")
        self.group = group

    def load(self, **kwargs):
        return Windows(self.d, self.csv, self.folds, edge=4, **kwargs)

    def test_admits_only_matching_groups(self):
        self.assertEqual(len(self.load(include_folds=[1])), 0)
        self.assertEqual(len(self.load(include_folds=["0"])), 2)
        s = self.load(include_folds=[0, 1], spanning_only=True)
        self.assertEqual(len(s), 1)
        x, y = s[0]
        np.testing.assert_array_equal(x, self.x[:, :, :4])
        self.assertEqual(int(np.count_nonzero(y == 1)), 4)
        other = pickle.loads(pickle.dumps(s))
        self.assertFalse(other.handles)
        np.testing.assert_array_equal(other[0][0], x)

    def test_split_violation(self):
        self.folds.write_text("sample,fold\na,0\nb,1\nc,1\n")
        with self.assertRaisesRegex(ValueError, "share a fold"):
            self.load(include_folds=[0])
        self.folds.write_text("sample,fold\na,0\nc,1\n")
        with self.assertRaisesRegex(ValueError, "missing assignment"):
            self.load(include_folds=[1])

    def test_missing_voxels_or_stale_counts(self):
        self.group["owner"][0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.load(include_folds=[0])[0]
        self.group["labels"][1, 1, 1] = 2
        with self.assertRaisesRegex(ValueError, "label counts"):
            self.load(include_folds=[0])[1]
        self.group.attrs["complete"] = False
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.load(include_folds=[0])
