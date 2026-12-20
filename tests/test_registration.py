"""Round trips, voxel identity and search invariance on manufactured volumes."""

import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from papyrus_overlap.index import detect, index_image
from papyrus_overlap.registration import Pose, candidates, connect, overlap, vote


def permutations():
    for order in itertools.permutations([1, 2, 3]):
        for signs in itertools.product([-1, 1], repeat=3):
            yield tuple(a * b for a, b in zip(order, signs, strict=True))


class TestRegistration(unittest.TestCase):
    def test_all_signed_permutations(self):
        rng = np.random.default_rng(15)
        volume = rng.integers(0, 256, (55, 65, 75), dtype=np.uint8)
        a = volume[:47, 9:62, :63]
        b = volume[5:53, :56, 7:71]
        initial = Pose(delta=(5, -9, 7))
        left = detect(a)
        left = {row["key"]: row for row in left}
        for axes in permutations():
            with self.subTest(axes=axes):
                raw = Pose(axes, (24, 18, -14))
                view, corner = raw.orient(b)
                generate = Pose(axes, tuple(map(int, np.array(raw.delta) - corner)))
                pose = generate.inverse().then(initial)
                self.assertEqual(generate.then(generate.inverse()), Pose())
                x, y, low = overlap(a, view, pose)
                np.testing.assert_array_equal(x, y)
                np.testing.assert_array_equal(low, [5, 0, 7])
                self.assertEqual(x.shape, (42, 47, 56))
                hits = detect(view)
                votes = [vote(left[r["key"]], r) for r in hits if r["key"] in left]
                self.assertGreaterEqual(len(votes), 8)
                self.assertEqual(set(votes), {pose})

    def test_graph_and_cycle(self):
        a = Pose((1, -3, 2), (2, 4, 18))
        b = Pose((-1, 3, 2), (7, 9, -3))
        links = [("a", "b", a), ("b", "c", b)]
        groups, poses = connect(links + [("a", "c", b.then(a))])
        self.assertEqual(groups, {"a": "a", "b": "a", "c": "a"})
        self.assertEqual(poses["c"], b.then(a))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            connect(links + [("a", "c", Pose())])

    def test_empty_or_low_contrast(self):
        for shape in [(3, 12, 9), (40, 40, 40)]:
            self.assertEqual(len(detect(np.zeros(shape, np.uint8))), 0)
        with self.assertRaises(ValueError):
            detect(np.zeros((10,) * 3, dtype=np.uint16))

    def test_disjoint_boxes(self):
        zero = np.zeros((8, 8, 8), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "intersect"):
            overlap(zero, zero, Pose(delta=(8, 1, 1)))

    def test_index_and_candidates(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            rng = np.random.default_rng(33)
            a = rng.integers(0, 256, (90, 70, 65), dtype=np.uint8)
            for name, array in [("a", a[:65]), ("b", a[25:]), ("c", 255 - a[15:80])]:
                f = path / (name + ".tif")
                tifffile.imwrite(f, array, photometric="minisblack")
                record = index_image(f, path)
                self.assertEqual(index_image(f, path), record)
            result = candidates(["a", "b", "c"], path)
            self.assertEqual(list(result), [("a", "b", Pose(delta=(25, 0, 0)))])
            self.assertGreater(result.most_common()[0][1], 8)
            tifffile.imwrite(f, np.zeros_like(array), photometric="minisblack")
            self.assertEqual(index_image(f, path)["count"], 0)
