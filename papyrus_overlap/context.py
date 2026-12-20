"""Count usable aligned patches and new training contexts spanning crop boundaries."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import zarr


def window_sum(grid, n):
    s = grid
    for axis in range(3):
        prefix = np.cumsum(s, axis=axis, dtype=np.int64)
        pad = [(0, 0)] * 3
        pad[axis] = (1, 0)
        p = np.pad(prefix, pad)
        s = np.diff(
            np.lib.stride_tricks.sliding_window_view(p, n + 1, axis=axis)[..., [0, -1]],
            axis=-1,
        )[..., 0]
    return s


def tiles(root, step=32):
    shape = np.asarray(root["owner"].shape)
    chunk = np.asarray(root["owner"].chunks)
    if np.any(chunk % step):
        raise ValueError("Choose a step dividing each chunk edge")
    grid = shape // step
    totals = {
        k: np.zeros(grid, dtype=np.int32)
        for k in ["seen", "known", "foreground", "central_known", "central_foreground"]
    }
    for lo in product(
        *(range(0, int(n), int(k)) for n, k in zip(grid * step, chunk, strict=True))
    ):
        start = np.asarray(lo)
        stop = np.minimum(grid * step, start + chunk)
        block = tuple(map(slice, start, stop))
        place = tuple(map(slice, start // step, stop // step))
        owner = root["owner"][block]
        if not owner.any():
            continue
        d = (stop - start) // step

        def count(mask, d=d):
            shaped = mask.reshape(d[0], step, d[1], step, d[2], step)
            return shaped.sum((1, 3, 5))

        totals["seen"][place] = count(owner > 0)
        for key, prefix in [("labels", ""), ("central", "central_")]:
            lab = root[key][block]
            totals[prefix + "known"][place] = count(lab != 2)
            totals[prefix + "foreground"][place] = count(lab == 1)
    return totals


def measure(totals, sources, edge, step=32, rows=None, name=None):
    if edge % step or edge < step:
        raise ValueError("Edge must be a positive multiple of the step")
    if min(totals["seen"].shape) < edge // step:
        raise ValueError("Patch larger than mosaic")
    counts = {k: window_sum(v, edge // step) for k, v in totals.items()}
    valid = counts["seen"] == edge**3
    contained = np.zeros_like(valid)
    for src in sources:
        low = (np.asarray(src["lower"]) + step - 1) // step
        high = (np.asarray(src["upper"]) - edge) // step + 1
        if np.all(high > low):
            contained[tuple(map(slice, low, high))] = True
    result = {"seen": int(valid.sum())}
    for prefix, tag in [("", "consensus"), ("central_", "central")]:
        eligible = (
            valid
            & (counts[prefix + "known"] >= edge**3 * 0.25)
            & (counts[prefix + "foreground"] >= edge**3 * 0.01)
        )
        if tag == "consensus" and rows is not None:
            for point in np.argwhere(eligible):
                key = tuple(point)
                rows.append(
                    [
                        name,
                        edge,
                        *map(int, point * step),
                        int(not contained[key]),
                        int(counts["known"][key]),
                        int(counts["foreground"][key]),
                    ]
                )
        result[tag] = {
            "all": int(eligible.sum()),
            "fits_one_source": int((eligible & contained).sum()),
            "spans_sources": int((eligible & ~contained).sum()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volumes", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--windows", type=Path, help="CSV of usable consensus windows")
    args = parser.parse_args()
    rows = [] if args.windows else None
    report = {}
    for volume in args.volumes:
        root = zarr.open_group(str(volume), mode="r")
        if not root.attrs["complete"]:
            raise ValueError("Incomplete source mosaic")
        stats = tiles(root)
        report[volume.stem] = {
            str(edge): measure(
                stats, root.attrs["sources"], edge, rows=rows, name=volume.stem
            )
            for edge in [128, 192, 256]
        }
        print(volume.stem, json.dumps(report[volume.stem]), flush=True)
    if args.windows:
        with args.windows.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                ["group", "edge", "z", "y", "x", "spans_sources", "known", "surface"]
            )
            writer.writerows(rows)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
