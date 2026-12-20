"""Withhold additions that would join originally separate foreground components."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi


def joins(before, after, added, order):
    """Describe each final component by the old components it contains."""
    if np.any(before & ~after):
        raise ValueError("This check requires a pure foreground extension")
    structure = ndi.generate_binary_structure(3, order)
    first, n = ndi.label(before, structure)
    last, m = ndi.label(after, structure)
    # Only additions are possible. Every original component must have one
    # and only one destination. Several originals in one destination merge.
    lookup = np.zeros(n + 1, np.int32)
    lookup[first[before]] = last[before]
    if not np.array_equal(lookup[first[before]], last[before]) or np.any(
        lookup[1:] == 0
    ):
        raise AssertionError("An original component disappeared or split")
    multiplicity = np.bincount(lookup[1:], minlength=m + 1)
    touched = multiplicity[last[added]]
    info = {
        "old_components": n,
        "new_components": m,
        "separate_new_regions": int((multiplicity[1:] == 0).sum()),
        "joined_regions": int((multiplicity > 1).sum()),
        "components_joined": int(np.clip(multiplicity - 1, 0, None).sum()),
        "added_disconnected": int((touched == 0).sum()),
        "added_to_one": int((touched == 1).sum()),
        "added_to_joined": int((touched > 1).sum()),
    }
    return touched > 1, info


def guarded(y, extra):
    if (
        y.ndim != 3
        or extra.shape != y.shape
        or any(k.dtype != np.uint8 or k.max() > 2 for k in (y, extra))
    ):
        raise ValueError("Expected aligned ZYX uint8 labels 0, 1 or 2")
    if np.any((y != 2) & (extra != y)):
        raise ValueError("A known source label was changed")
    before = y == 1
    after = extra == 1
    added = after & ~before
    result = extra.copy()
    total = int(added.sum())
    rec = {"new_surface": total, "withheld": 0, "kept": total}
    if not total:
        return result, rec
    bad = np.zeros(total, bool)
    for order in (1, 3):
        key = "face" if order == 1 else "full"
        veto, info = joins(before, after, added, order)
        bad |= veto
        rec.update({key + "_" + k: v for k, v in info.items()})
    if bad.any():
        result[added] = np.where(bad, 2, 1)
        rec["withheld"] = int(bad.sum())
        rec["kept"] = int((~bad).sum())
        for order in (1, 3):
            _, info = joins(before, result == 1, (result == 1) & ~before, order)
            if info["joined_regions"]:
                raise AssertionError("Unresolved foreground merge")
    return result, rec


def extent(y, extra):
    added = (extra == 1) & (y == 2)
    if not added.any():
        return {}
    row = {}
    for k, mask in [("known", y != 2), ("surface", y == 1)]:
        distance = ndi.distance_transform_cdt(~mask, metric="chessboard")
        v = distance[added]
        for r in (1, 4, 8, 16, 32, 64):
            row[f"beyond_{r}_{k}"] = int(((v > r) | (v < 0)).sum())
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("labels", "extra", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    base = Path(__file__).resolve().parent.parent / "results"
    with (base / "files.csv").open(newline="", encoding="utf-8") as h:
        digest = {
            v["filename"]: v["sha256"]
            for v in csv.DictReader(h)
            if v["kind"] == "labels"
        }
    names = sorted(json.loads((base / "poses.json").read_text()))
    if a.output.exists():
        p.error("Choose a new output directory")
    a.output.mkdir(parents=True)
    rows = {}
    totals = Counter()
    for name in names:
        path = name + ".tif"
        data = (a.labels / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest[path]:
            raise ValueError("Unexpected label digest")
        y = tifffile.imread(io.BytesIO(data), maxworkers=1)
        extra = tifffile.imread(a.extra / path, maxworkers=1)
        out, r = guarded(y, extra)
        r.update(extent(y, extra))
        rows[name] = r
        totals.update(r)
        tifffile.imwrite(
            a.output / path,
            out,
            photometric="minisblack",
            compression="deflate",
            metadata={"axes": "ZYX"},
        )
        print(name, r["new_surface"], r["withheld"], flush=True)
    result = {"crops": rows, "totals": dict(totals)}
    (a.output / "connectivity.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(dict(totals), flush=True)


if __name__ == "__main__":
    main()
