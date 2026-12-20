"""Check every published index row using only the aggregate tables."""

import csv
import json
import unittest
from collections import Counter
from pathlib import Path

from experiments.subset import repeat
from papyrus_overlap.peers import score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def record(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


class Release(unittest.TestCase):
    def test_grouping(self):
        folds = rows("folds.csv")
        mapping = {r["sample"]: r for r in folds}
        self.assertEqual(len(folds), 892)
        self.assertEqual(len(mapping), 892)
        manifest = rows("files.csv")
        self.assertEqual(len(manifest), 1784)
        self.assertEqual(
            {(r["kind"], r["filename"]) for r in manifest},
            {(k, s + ".tif") for k in ("images", "labels") for s in mapping},
        )
        pairs = rows("pairs.csv")
        self.assertEqual(len(pairs), 90)
        self.assertEqual(
            {q for r in pairs for q in (r["a"], r["b"])}, set(record("poses.json"))
        )
        for field, count in [("fold", 0), ("individual_fold", 66)]:
            self.assertEqual(
                sum(mapping[r["a"]][field] != mapping[r["b"]][field] for r in pairs),
                count,
            )
        val = (ROOT / "experiments" / "validation.txt").read_text().splitlines()
        self.assertEqual(len(set(val)), 64)
        self.assertTrue(set(val).issubset(mapping.keys() - record("poses.json").keys()))

    def test_windows(self):
        idx = rows("windows.csv")
        self.assertEqual(
            len(idx),
            len({tuple(r[k] for k in ["group", "edge", "z", "y", "x"]) for r in idx}),
        )
        ct = Counter()
        spans = Counter()
        for item in idx:
            e = int(item["edge"])
            self.assertGreaterEqual(int(item["known"]) * 4, e**3)
            self.assertGreaterEqual(int(item["surface"]) * 100, e**3)
            g = item["group"], item["edge"]
            ct[g] += 1
            spans[g] += int(item["spans_sources"])
        for group, sizes in record("contexts.json").items():
            for edge, row in sizes.items():
                self.assertEqual(ct[group, edge], row["consensus"]["all"])
                self.assertEqual(spans[group, edge], row["consensus"]["spans_sources"])

    def test_histogram(self):
        peers = record("peers.json")
        hist = {(f, b): n for f, b, n in peers["histogram"]}
        self.assertEqual(score(hist), peers["pooled"])
        transfer = record("transfer.json")["totals"]
        for k in ["tp", "fp", "tn", "fn"]:
            self.assertEqual(peers["pooled"]["unanimous"][k], transfer[k])
        self.assertEqual(
            record("connectivity.json")["totals"]["new_surface"],
            transfer["added_surface"],
        )

    def test_corroboration(self):
        high = record("corroborated.json")
        low = record("transfer.json")
        self.assertEqual(high["min_votes"], 2)
        peers = record("peers.json")["pooled"]["unanimous_multiple"]
        for k in ("tp", "fp", "tn", "fn"):
            self.assertEqual(peers[k], high["totals"][k])
        self.assertEqual(peers["answered"], high["totals"]["accepted"])
        self.assertEqual(high["totals"]["added_surface"], 484137)
        for name, row in high["crops"].items():
            self.assertEqual(
                row["added_surface"], low["crops"][name]["added_surface_multiple_votes"]
            )
            self.assertLessEqual(
                row["added_background"], low["crops"][name]["added_background"]
            )

    def test_older_manifest_exclusion(self):
        data = repeat(RESULTS / "trial", RESULTS / "ranking")
        published = record("subset.json")
        self.assertEqual(data["kept"], published["kept"])
        self.assertEqual(data["subset"]["crops"], 51)
        for k in data["subset"]["means"]:
            self.assertAlmostEqual(
                data["subset"]["means"][k]["mean_crop_dice"],
                published["subset"]["means"][k]["mean_crop_dice"],
            )
            self.assertAlmostEqual(
                data["ranking"][k]["all"]["roc_auc"],
                published["ranking"][k]["all"]["roc_auc"],
            )
