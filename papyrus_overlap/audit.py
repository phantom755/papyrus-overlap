"""Check raw intensity agreement before comparing any labels."""

from __future__ import annotations

from collections import defaultdict
from itertools import product

import numpy as np
from scipy import ndimage as ndi

from .registration import overlap


def compare(a, b, pose):
    """Require a substantial nonconstant 7³ match in addition to voxel agreement."""
    x, y, low = overlap(a, b, pose)
    same = x == y
    inside = ndi.minimum_filter(same.view(np.uint8), 7, mode="constant", cval=0) > 0
    inside &= ndi.maximum_filter(x, 7) - ndi.minimum_filter(x, 7) >= 28
    fields = {
        "volume": int(x.size),
        "equal": int(same.sum()),
        "rich_exact": int(inside.sum()),
    }
    return fields, inside, low


def compare_labels(a, b, pose, inside, low):
    """Return pair counts and high-specificity review coordinates, without editing."""
    x, y, origin = overlap(a, b, pose)
    if not np.array_equal(low, origin) or inside.shape != x.shape:
        raise ValueError("Image and label alignment mismatch")
    if max(np.max(x), np.max(y)) > 2:
        raise ValueError(
            "Use uint8 labels 0 for background, 1 for surface and 2 for unknown"
        )
    both = inside & (x != 2) & (y != 2)
    different = both & (x != y)
    fg = (x == 1) | (y == 1)
    row = {
        "joint_known": int(both.sum()),
        "fg_union": int((both & fg).sum()),
        "conflict": int(different.sum()),
        "a_fg_b_unknown": int((inside & (x == 1) & (y == 2)).sum()),
        "b_fg_a_unknown": int((inside & (x == 2) & (y == 1)).sum()),
    }
    for radius in (1, 2):
        near_x = ndi.maximum_filter((x == 1).view(np.uint8), 2 * radius + 1)
        near_y = ndi.maximum_filter((y == 1).view(np.uint8), 2 * radius + 1)
        separated = different & ((near_x == 0) | (near_y == 0))
        row[f"distance_gt{radius}"] = int(separated.sum())
    strict = separated & (ndi.maximum_filter(x, 5) < 2) & (ndi.maximum_filter(y, 5) < 2)
    sites = np.argwhere(strict)
    row["distance_gt2_interior"] = len(sites)
    return row, sites + low, x[strict], y[strict]


def add_evidence(evidence, group, pose, a, b, points, left, right):
    """Count repeated pair observations only once at a physical location."""
    if not len(points):
        return
    for point, u, v in zip(pose.apply(points), left, right, strict=True):
        loc = tuple(map(int, point))
        records = evidence[group][loc]
        for name, value in [(a, int(u)), (b, int(v))]:
            if name in records and records[name] != value:
                raise ValueError("Inconsistent label at shared voxel")
            records[name] = value


def evidence_map():
    return defaultdict(lambda: defaultdict(dict))


def components(points):
    """Sparse 26-connectivity, without allocating a combined scan."""
    remaining = set(points)
    steps = list(product((-1, 0, 1), repeat=3))
    for point in sorted(points):
        if point not in remaining:
            continue
        remaining.remove(point)
        todo = [point]
        region = []
        while todo:
            z, y, x = todo.pop()
            region.append((z, y, x))
            for dz, dy, dx in steps:
                other = (z + dz, y + dy, x + dx)
                if other in remaining:
                    remaining.remove(other)
                    todo.append(other)
        yield sorted(region)


def localize(evidence, poses):
    """Give a true local bounding box for each participating crop."""
    result = []
    for group, entries in sorted(evidence.items()):
        for region in components(entries):
            by_crop = defaultdict(list)
            for point in region:
                for k, v in entries[point].items():
                    by_crop[k].append((point, v))
            samples = {}
            for k, observations in sorted(by_crop.items()):
                pts, values = zip(*observations, strict=True)
                local = poses[k].inverse().apply(pts)
                samples[k] = {
                    "low": local.min(axis=0).tolist(),
                    "high": local.max(axis=0).tolist(),
                    "n": len(local),
                    "foreground": sum(values),
                }
            result.append(
                {
                    "group": group,
                    "n": len(region),
                    "samples": samples,
                    "points": [
                        {"zyx": list(p), "labels": dict(sorted(entries[p].items()))}
                        for p in region
                    ],
                }
            )
    return sorted(result, key=lambda entry: -entry["n"])
