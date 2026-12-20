"""Test every guard with synthetic uint8 examples and local TIFF files."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

from papyrus_overlap import audit, folds
from papyrus_overlap.__main__ import main
from papyrus_overlap.registration import Pose


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.ct = np.random.default_rng(15).integers(
            0, 256, (48, 36, 32), dtype=np.uint8
        )
        self.zero = np.zeros_like(self.ct)

    def test_border_and_contrast(self):
        a = self.ct
        b = self.ct.copy()
        b[23, 15, 13] ^= 127
        stats, inside, _low = audit.compare(a, b, Pose())
        self.assertEqual(stats["volume"] - stats["equal"], 1)
        self.assertTrue(inside[19, 15, 13])
        self.assertFalse(inside[20, 15, 13])
        self.assertFalse(inside[2].any())
        self.assertEqual(stats["rich_exact"], 42 * 30 * 26 - 343)
        self.assertFalse(audit.compare(self.zero, self.zero, Pose())[1].any())

    def test_labels_and_abstentions(self):
        _, inside, low = audit.compare(self.ct, self.ct, Pose())
        a = self.zero.copy()
        b = self.zero.copy()
        # Three centers disagree. One has a foreground neighbor, another
        # fails the unknown-neighbor test. Only the last is strict.
        a[8, 14, 12] = 1
        b[8, 14, 13] = 1
        a[8, 14, 13] = 1
        b[16, 14, 12] = 1
        b[17, 14, 13] = 2
        a[24, 14, 12] = 1
        a[32, 14, 12] = 1
        b[32, 14, 12] = 2
        row, points, x, y = audit.compare_labels(a, b, Pose(), inside, low)
        self.assertEqual(row["conflict"], 3)
        self.assertEqual(row["distance_gt1"], 2)
        self.assertEqual(row["distance_gt2_interior"], 1)
        self.assertEqual(row["a_fg_b_unknown"], 1)
        np.testing.assert_array_equal(points, [[24, 14, 12]])
        np.testing.assert_array_equal(x, [1])
        np.testing.assert_array_equal(y, [0])
        b[32, 14, 12] = 77
        with self.assertRaises(ValueError):
            audit.compare_labels(a, b, Pose(), inside, low)

    def test_repeated_votes_count_once(self):
        evidence = audit.evidence_map()
        pts = np.array([[5, 11, 9], [6, 10, 8], [24, 12, 18]])
        poses = {
            "a": Pose(),
            "b": Pose(delta=(2, 3, 4)),
            "c": Pose((-2, 3, 1), (3, 14, 2)),
        }
        audit.add_evidence(
            evidence, "a", poses["a"], "a", "b", pts, [1, 1, 1], [0, 0, 0]
        )
        audit.add_evidence(
            evidence,
            "a",
            poses["c"],
            "c",
            "b",
            poses["c"].inverse().apply(pts[:1]),
            [1],
            [0],
        )
        report = audit.localize(evidence, poses)
        self.assertEqual([x["n"] for x in report], [2, 1])
        self.assertEqual(report[0]["samples"]["b"]["low"], [3, 7, 4])
        self.assertEqual(report[0]["samples"]["c"]["n"], 1)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            audit.add_evidence(
                evidence, "a", poses["a"], "a", "b", pts, [0, 1, 1], [0, 0, 0]
            )

    def test_folds(self):
        names = list("abcdefghij")
        groups = {"a": "a", "b": "a", "c": "a", "f": "f", "g": "f"}
        records = [{"a": u, "b": v, "rich_exact": 100} for u, v in ["ab", "bc", "fg"]]
        table, report = folds.study(names, groups, records, folds=3, seed=42)
        self.assertEqual(report["grouped"]["cross_fold_pairs"], 0)
        self.assertLessEqual(max(report["sizes"]), 4)
        self.assertEqual(table, folds.study(names[::-1], groups, records, 3, 42)[0])
        with self.assertRaises(ValueError):
            folds.assign(names, groups, 10, 42)

    def test_full_run(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            rng = np.random.default_rng(4)
            for stem in ["images", "labels"]:
                (tmp / stem).mkdir()
            shared = rng.integers(0, 256, (85, 64, 65), dtype=np.uint8)
            for name, scan in [
                ("a", shared[:65]),
                ("b", shared[20:, :, ::-1]),
                ("c", 255 - shared[:65]),
            ]:
                labels = np.zeros_like(scan)
                if name == "a":
                    labels[40, 14, 15:18] = 1
                for sub, content in [("images", scan), ("labels", labels)]:
                    tifffile.imwrite(
                        tmp / sub / (name + ".tif"), content, photometric="minisblack"
                    )
            args = [
                "audit",
                "--images",
                str(tmp / "images"),
                "--labels",
                str(tmp / "labels"),
                "--work",
                str(tmp / "work"),
                "--folds",
                "2",
            ]
            with patch("sys.argv", args), patch("builtins.print"):
                main()
            report = tmp / "work" / "report"
            summary = json.loads((report / "summary.json").read_text())
            self.assertEqual(summary["non_identity_axes"], 1)
            self.assertEqual(summary["strict_cluster_sizes"], [3])
            self.assertEqual(
                summary["fold_comparison"]["grouped"]["cross_fold_pairs"], 0
            )
            with (report / "folds.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["fold"], rows[1]["fold"])
            self.assertNotEqual(rows[1]["fold"], rows[2]["fold"])
