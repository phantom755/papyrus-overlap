"""Recover larger surface training volumes from registered overlapping source crops."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import zarr
from numcodecs import Blosc

from .fusion import blend, blocks, domain, pieces, sources, stats


def make(records, out, edge=128):
    if out.exists():
        raise FileExistsError(f"Use an empty destination at {out}")
    origin, shape = domain(records)
    if (
        not 16 <= edge <= 256
        or np.max(shape) > 100000
        or np.prod(shape, dtype=float) > 1e11
    ):
        raise ValueError(
            "Check dimensions of this group before allocating training arrays"
        )
    root = zarr.open_group(str(out), mode="w-")
    root.attrs.update(
        {
            "complete": False,
            "axes": ["z", "y", "x"],
            "origin": origin.tolist(),
            "sources": [
                {
                    "name": s.name,
                    "lower": (s.origin - origin).tolist(),
                    "upper": (s.end - origin).tolist(),
                }
                for s in records
            ],
            "owner_index": "1-based index into sources. Zero denotes unobserved CT.",
            "classes": {"0": "background", "1": "recto", "2": "unknown"},
            "ct_neighborhood": 7,
        }
    )
    codec = Blosc(cname="zstd", clevel=2, shuffle=Blosc.NOSHUFFLE)
    arrays = {}
    for name in ("ct", "labels", "owner", "fg", "bg", "central"):
        arrays[name] = root.create_dataset(
            name,
            shape=tuple(map(int, shape)),
            chunks=(edge,) * 3,
            dtype="u1",
            fill_value=2 if name in ("labels", "central") else 0,
            compressor=codec,
            write_empty_chunks=False,
        )
    totals = Counter()
    count = 0
    for start, end, sl in blocks(shape, edge):
        lo = origin + start
        hi = origin + end
        if next(pieces(records, lo, hi), None) is None:
            continue
        chunk = blend(records, lo, hi)
        summary = stats(chunk)
        if summary["surface_to_background"] or summary["background_to_surface"]:
            raise AssertionError("A known class was changed")
        for key, arr in arrays.items():
            arr[sl] = chunk[key]
        totals.update(summary)
        count += 1
        if count % 50 == 0:
            print("Wrote", count, "nonempty tiles", flush=True)
    if (
        totals["known"]
        != totals["known_central"]
        + totals["unknown_to_surface"]
        + totals["unknown_to_background"]
        - totals["surface_to_unknown"]
        - totals["background_to_unknown"]
    ):
        raise AssertionError("Known label accounting mismatch")
    result = {
        "origin": origin.tolist(),
        "shape": shape.tolist(),
        "n_sources": len(records),
        "totals": dict(totals),
    }
    root.attrs.update({"summary": result, "complete": True})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("report", "images", "labels", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--edge", type=int, default=128)
    p.add_argument(
        "--group", action="append", help="Specific component root. May be repeated."
    )
    a = p.parse_args()
    poses = json.loads((a.report / "poses.json").read_text(encoding="utf-8"))
    groups = sorted({v["root"] for v in poses.values()})
    selected = groups if a.group is None else a.group
    if not selected or not set(selected).issubset(groups):
        p.error("Choose existing groups in poses.json")
    a.output.mkdir(parents=True, exist_ok=True)
    for group in selected:
        if Path(group).name != group or group in (".", ".."):
            p.error("Invalid group ID")
        print("Loading", group, flush=True)
        rows = sources(a.report, a.images, a.labels, group)
        summary = make(rows, a.output / (group + ".zarr"), a.edge)
        del rows
        print(group, json.dumps(summary), flush=True)
        (a.output / (group + ".json")).write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
