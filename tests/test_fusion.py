"""Registration, exact-context voting, independent labels and tile equivalence."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import zarr

from papyrus_overlap.fuse import make
from papyrus_overlap.fusion import Source, blend, domain, stats
from papyrus_overlap.registration import Pose


class TestFusion(unittest.TestCase):
    def setUp(self):
        self.ct = np.random.default_rng(5).integers(
            0, 256, (52, 35, 33), dtype=np.uint8
        )
        self.zero = np.zeros_like(self.ct)

    def test_distinct_sources_and_block_invariance(self):
        labels = self.zero.copy()
        labels[:, 12:14, :] = 1
        la = labels[:39].copy()
        lb = labels[13:].copy()
        la[20, 12, 10] = 2
        lb[21 - 13, 12, 10] = 0
        lb[22 - 13, 15, 9] = 2
        a = Source.register("a", Pose(), self.ct[:39], la)
        b = Source.register(
            "b", Pose((1, 2, -3), (13, 0, 32)), self.ct[13:, :, ::-1], lb[:, :, ::-1]
        )
        records = [a, b]
        lo, size = domain(records)
        ref = blend(records, lo, lo + size)
        self.assertEqual(ref["labels"][20, 12, 10], 1)
        self.assertEqual(ref["central"][20, 12, 10], 2)
        self.assertEqual(ref["labels"][21, 12, 10], 2)
        self.assertEqual(ref["labels"][22, 15, 9], 0)
        self.assertEqual(ref["labels"][2, 14, 11], 2)
        self.assertEqual(ref["fg"][21, 12, 10], 1)
        self.assertEqual(ref["bg"][21, 12, 10], 1)
        self.assertEqual(stats(ref)["conflicted"], 1)
        np.testing.assert_array_equal(ref["ct"], self.ct)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "result.zarr"
            result = make(records, out, edge=16)
            group = zarr.open_group(str(out), mode="r")
            self.assertTrue(group.attrs["complete"])
            self.assertEqual(result["totals"], stats(ref))
            for k, expected in ref.items():
                np.testing.assert_array_equal(group[k][:], expected)
            with self.assertRaises(FileExistsError):
                make(records, out, edge=16)

    def test_one_neighbor_difference_blocks_vote(self):
        blank = self.zero + 2
        changed = self.ct.copy()
        changed[22, 12, 14] ^= 1
        a = Source.register("a", Pose(), self.ct, blank)
        b = Source.register("b", Pose(), changed, self.zero)
        result = blend([a, b], [0, 0, 0], self.ct.shape)
        self.assertEqual(result["labels"][22, 12, 11], 2)
        self.assertEqual(result["labels"][22, 12, 10], 0)
        self.assertEqual(result["labels"][22, 12, 14], 2)

    def test_no_majority_override(self):
        records = [
            Source.register(str(i), Pose(), self.ct, self.zero + v)
            for i, v in enumerate([0, 1, 1])
        ]
        result = blend(records, [0] * 3, self.ct.shape)
        self.assertEqual(result["labels"][22, 12, 11], 2)
        self.assertEqual(result["fg"][22, 12, 11], 2)
        self.assertEqual(stats(result)["known"], 0)

    def test_outside_input_is_unknown(self):
        record = Source.register("a", Pose(delta=(-3, 2, -4)), self.ct, self.zero)
        r = blend([record], [-22, -14, -9], [-11, 12, 32])
        self.assertFalse(r["owner"].any())
        self.assertTrue((r["labels"] == 2).all())
