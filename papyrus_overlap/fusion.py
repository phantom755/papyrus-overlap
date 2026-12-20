"""Construct deduplicated training volumes in a shared, locally registered grid."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .index import read_image
from .registration import Pose

RADIUS = 3
UNKNOWN = 2


@dataclass
class Source:
    name: str
    origin: np.ndarray
    image: np.ndarray
    labels: np.ndarray

    @classmethod
    def register(cls, name, pose, ct, mask):
        if (
            ct.dtype != np.uint8
            or ct.ndim != 3
            or mask.dtype != np.uint8
            or ct.shape != mask.shape
            or mask.max() > 2
        ):
            raise ValueError(f"Bad CT or label for {name}")
        a, corner = pose.orient(ct)
        b, _ = pose.orient(mask)
        return cls(name, corner, a, b)

    @property
    def end(self):
        return self.origin + np.array(self.image.shape)


def sources(report, images, labels, group):
    from .__main__ import identify

    poses = json.loads((report / "poses.json").read_text(encoding="utf-8"))
    if (report / "inputs.json").is_file():
        records = json.loads((report / "inputs.json").read_text(encoding="utf-8"))
    else:
        # A released digest table supports building only the linked groups.
        records = {}
        with (report / "files.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                name = Path(row["filename"]).stem
                field = {"images": "sha256", "labels": "label_sha256"}[row["kind"]]
                records.setdefault(name, {})[field] = row["sha256"]
    paths = (identify(images), identify(labels))

    def load(k, i):
        data = paths[i][k].read_bytes()
        rec = records[k]
        if hashlib.sha256(data).hexdigest() != rec[("sha256", "label_sha256")[i]]:
            raise ValueError(f"Changed source data for {k}")
        return read_image(io.BytesIO(data))

    result = []
    for k, r in sorted(poses.items()):
        if r["root"] == group:
            pose = Pose(tuple(r["axes"]), tuple(r["delta"]))
            result.append(Source.register(k, pose, load(k, 0), load(k, 1)))
    if not result or len(result) > 255:
        raise ValueError("Expected a connected group of 1 to 255 crops")
    return result


def domain(records):
    low = np.min([s.origin for s in records], axis=0)
    high = np.max([s.end for s in records], axis=0)
    return low, high - low


def blocks(shape, edge):
    for key in product(*(range(0, int(n), edge) for n in shape)):
        start = np.array(key, dtype=int)
        end = np.minimum(start + edge, shape)
        yield start, end, tuple(map(slice, start, end))


def pieces(records, lo, hi):
    for i, s in enumerate(records, 1):
        low = np.maximum(lo, s.origin)
        high = np.minimum(hi, s.end)
        extent = high - low
        if np.any(extent <= 0):
            continue
        dest = tuple(map(slice, low - lo, high - lo))
        src = tuple(map(slice, low - s.origin, high - s.origin))
        yield i, s, dest, src


def margin(s, src):
    # One-based so zero means outside all observed fields.
    depth = []
    for j, k in enumerate(src):
        p = np.arange(k.start, k.stop, dtype=np.int32)
        depth.append(np.minimum(p + 1, s.image.shape[j] - p))
    return np.minimum(
        np.minimum(depth[0][:, None, None], depth[1][None, :, None]),
        depth[2][None, None, :],
    )


def blend(records, start, end):
    """Blend labels by agreement. Never average or interpolate CT intensities.

    Every emitted vote has its original 7³ neighborhood, byte for byte,
    in the output CT. A halo makes this independent of the chunk grid.
    """
    lo = np.asarray(start) - RADIUS
    hi = np.asarray(end) + RADIUS
    shape = tuple(hi - lo)
    owners = np.zeros(shape, "u1")
    image = np.zeros(shape, "u1")
    depth = np.zeros(shape, np.int32)
    selected = np.full(shape, UNKNOWN, "u1")
    views = list(pieces(records, lo, hi))
    for i, s, dst, src in views:
        m = margin(s, src)
        take = m > depth[dst]
        np.copyto(image[dst], s.image[src], where=take)
        np.copyto(depth[dst], m, where=take)
        np.copyto(selected[dst], s.labels[src], where=take)
        owners[dst][take] = i
    fg = np.zeros(shape, "u1")
    bg = np.zeros(shape, "u1")
    for _, s, dst, src in views:
        equal = image[dst] == s.image[src]
        keep = (
            ndi.minimum_filter(
                equal.view(np.uint8), size=2 * RADIUS + 1, mode="constant", cval=0
            )
            > 0
        )
        mask = s.labels[src]
        fg[dst] += keep & (mask == 1)
        bg[dst] += keep & (mask == 0)
    # If both votes occur the target remains unknown, even with a majority.
    fused = np.full(shape, UNKNOWN, "u1")
    fused[(fg > 0) & (bg == 0)] = 1
    fused[(bg > 0) & (fg == 0)] = 0
    # Never flip a known central label, even at a compositing seam.
    fused[(selected != UNKNOWN) & (fused != selected)] = UNKNOWN
    core = (slice(RADIUS, -RADIUS),) * 3
    arrays = {
        "ct": image,
        "labels": fused,
        "owner": owners,
        "fg": fg,
        "bg": bg,
        "central": selected,
    }
    return {key: np.ascontiguousarray(a[core]) for key, a in arrays.items()}


def stats(c):
    y = c["labels"]
    selected = c["central"]
    fg = c["fg"]
    bg = c["bg"]

    def count(m):
        return int(np.count_nonzero(m))

    return {
        "observed": count(c["owner"]),
        "known_central": count(selected != UNKNOWN),
        "surface_central": count(selected == 1),
        "known": count(y != UNKNOWN),
        "surface": count(y == 1),
        "unknown_to_surface": count((selected == UNKNOWN) & (y == 1)),
        "unknown_to_background": count((selected == UNKNOWN) & (y == 0)),
        "surface_to_unknown": count((selected == 1) & (y == UNKNOWN)),
        "background_to_unknown": count((selected == 0) & (y == UNKNOWN)),
        "surface_to_background": count((selected == 1) & (y == 0)),
        "background_to_surface": count((selected == 0) & (y == 1)),
        "known_votes": int(fg.sum() + bg.sum()),
        "surface_votes": int(fg.sum()),
        "conflicted": count((fg > 0) & (bg > 0)),
        "multi_source": count((fg + bg) >= 2),
        "unanimous_surface_multi": count((fg >= 2) & (y == 1)),
    }
