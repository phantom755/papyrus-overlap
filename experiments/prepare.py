"""Compile matched raw CT crops for the small controlled training experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EDGE = 64


def load_source(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch {path.name}")
    return tifffile.imread(io.BytesIO(raw), maxworkers=1)


def windows(y, name, count, new=None):
    """Select once, then keep centers fixed across every treatment."""
    rng = np.random.default_rng(1472026 + int(name.split("_")[-1]))
    high = np.asarray(y.shape) - EDGE
    if np.any(high < 0):
        return
    points = np.argwhere((y == 2) & (new == 1)) if new is not None else None
    selected = set()
    for attempt in range(count * 300):
        if len(selected) == count:
            break
        target_new = (
            points is not None
            and len(points) > 0
            and len(selected) < count // 2
            and attempt < count * 100
        )
        if target_new:
            p = points[rng.integers(len(points))]
            lo = np.clip(p - rng.integers(15, EDGE - 15, 3), 0, high)
        else:
            lo = rng.integers(0, high + 1)
        key = tuple(map(int, lo))
        if key in selected:
            continue
        sl = tuple(map(slice, lo, lo + EDGE))
        mask = y[sl]
        if (mask == 1).sum() < 512 or (mask != 2).mean() < 0.1:
            continue
        selected.add(key)
        yield sl, key, bool(target_new)


def compile_data(args):
    with (ROOT / "results/files.csv").open(newline="", encoding="utf-8") as handle:
        digest = {
            (row["kind"], row["filename"]): row["sha256"]
            for row in csv.DictReader(handle)
        }
    training = sorted(
        json.loads((ROOT / "results/poses.json").read_text(encoding="utf-8"))
    )
    testing = (HERE / "validation.txt").read_text().splitlines()
    assert (
        len(training) == 25 and len(testing) == 64 and not set(training) & set(testing)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for stage, names, count in [("test", testing, 8), ("fit", training, 64)]:
        if args.stage and args.stage != stage:
            continue
        info = []
        f = args.out / (stage + ".bin")
        if f.exists():
            raise FileExistsError(f)
        temp = f.with_suffix(".part")
        with temp.open("wb") as h:
            for i, k in enumerate(names, 1):
                filename = k + ".tif"
                ct, y = [
                    load_source(args.data / kind / filename, digest[kind, filename])
                    for kind in ("images", "labels")
                ]
                if stage == "fit":
                    a, b = [
                        tifffile.imread(args.transfer / v / filename, maxworkers=1)
                        for v in ("extra", "strict")
                    ]
                    if np.any((y != 2) & (a != y)):
                        raise ValueError(
                            "Incorrect alignment or original labels changed"
                        )
                    # Store three ternary labels in a single byte.
                    packed = y + 3 * a + 9 * b
                else:
                    a = None
                    packed = y
                before = len(info)
                for sl, lo, targeted in windows(y, k, count, a):
                    h.write(ct[sl].tobytes())
                    h.write(packed[sl].tobytes())
                    info.append({"sample": k, "lo": lo, "targeted": targeted})
                print(stage, i, k, len(info) - before, "total", len(info), flush=True)
        if len(info) < len(names) * count * 0.75:
            raise ValueError("Check label coverage")
        (args.out / (stage + ".json")).write_text(
            json.dumps(info, indent=1), encoding="utf-8"
        )
        temp.replace(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for v in ("data", "transfer", "out"):
        parser.add_argument("--" + v, type=Path, required=True)
    parser.add_argument("--stage", choices=("fit", "test"))
    compile_data(parser.parse_args())
