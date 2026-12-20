"""Measure how peer count and conflict affect reconstruction of hidden labels."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import zarr
from scipy import ndimage as ndi

from .fusion import blocks


def histogram(ct, fg, bg):
    """CT has three extra voxels on each side. Count distinct grid positions."""
    if fg.shape != bg.shape or any(
        c != f + 6 for c, f in zip(ct.shape, fg.shape, strict=True)
    ):
        raise ValueError("Expected CT with three-voxel halo")
    eligible = (fg.astype(np.int32) + bg) >= 2
    if not eligible.any():
        return Counter()
    core = (slice(3, -3),) * 3
    extent = ndi.maximum_filter(ct, 7)[core] - ndi.minimum_filter(ct, 7)[core]
    eligible &= extent >= 28
    table = np.bincount(fg[eligible].astype(np.int32) * 256 + bg[eligible])
    return Counter({divmod(int(k), 256): int(table[k]) for k in np.flatnonzero(table)})


def gather(path):
    cache = zarr.LRUStoreCache(zarr.DirectoryStore(str(path)), max_size=192 * 1024**2)
    g = zarr.open_group(store=cache, mode="r")
    if not g.attrs.get("complete", False):
        raise ValueError("Incomplete training data")
    ct, fg, bg = g["ct"], g["fg"], g["bg"]
    shape = np.array(ct.shape)
    result = Counter()
    for start, end, sl in blocks(shape, 128):
        f, b = fg[sl], bg[sl]
        if not ((f.astype(int) + b) >= 2).any():
            continue
        lo = np.maximum(0, start - 3)
        hi = np.minimum(shape, end + 3)
        margin = np.stack([lo - start + 3, end + 3 - hi], 1)
        x = np.pad(ct[tuple(map(slice, lo, hi))], margin)
        result.update(histogram(x, f, b))
    return result


def score(tab):
    """Remove one held vote in turn. The rest predict that vote's class."""
    tables = {}

    def add(name, truth, prob, weight):
        c = tables.setdefault(name, Counter())
        c["tp" if truth else "fp"] += weight * prob
        c["fn" if truth else "tn"] += weight * (1 - prob)

    for (fg, bg), n in sorted(tab.items()):
        for truth, r in [(1, fg), (0, bg)]:
            if not r:
                continue
            other_fg, other_bg = fg - truth, bg - (1 - truth)
            peers = other_fg + other_bg
            if peers <= 0:
                continue
            w = r * n
            add("uniform_peer", truth, other_fg / peers, w)
            if other_fg != other_bg:
                add("majority_without_ties", truth, int(other_fg > other_bg), w)
            if other_fg and other_bg:
                add("uniform_when_disputed", truth, other_fg / peers, w)
            else:
                answer = int(other_fg > 0)
                add("unanimous", truth, answer, w)
                add(
                    "one_peer" if peers == 1 else "unanimous_multiple", truth, answer, w
                )
    result = {}
    for k, s in tables.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        count = round(sum(s.values()))
        result[k] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": s["tn"],
            "answered": count,
            "dice": 2 * tp / max(1, 2 * tp + fp + fn),
            "error_fraction": (fp + fn) / count,
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
        }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("groups", type=Path, nargs="+")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--check-transfer", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    total = Counter()
    results = {}
    for path in args.groups:
        if path.stem in results:
            raise ValueError("Duplicate group")
        table = gather(path)
        results[path.stem] = score(table)
        total.update(table)
        print(path.name, "shared positions", sum(table.values()), flush=True)
    summary = score(total)
    if args.check_transfer:
        other = json.loads(args.check_transfer.read_text(encoding="utf-8"))["totals"]
        x = summary["unanimous"]
        if (
            any(other[k] != x[k] for k in ("tp", "fp", "tn", "fn"))
            or other["accepted"] != x["answered"]
            or other["comparable"] != summary["uniform_peer"]["answered"]
        ):
            raise ValueError("Label reconstruction counts differ")
    output = {
        "groups": results,
        "pooled": summary,
        "histogram": [[a, b, n] for (a, b), n in sorted(total.items())],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    for name, row in summary.items():
        print(name, row, flush=True)


if __name__ == "__main__":
    main()
