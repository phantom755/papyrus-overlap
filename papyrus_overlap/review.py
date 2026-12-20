"""Build an offline, linked CT and annotation viewer for the strict review queue."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .__main__ import identify
from .index import read_image
from .registration import Pose


def extract(image, transform, grid, fill):
    loc = transform.inverse().apply(grid)
    ok = ((loc >= 0) & (loc < image.shape)).all(-1)
    patch = np.full(grid.shape[:-1], fill, dtype=np.uint8)
    patch[ok] = image[tuple(loc[ok].T)]
    return patch


def encode(block):
    return base64.b64encode(np.ascontiguousarray(block)).decode("ascii")


def crop_group(cluster, transforms, load, radius):
    points = np.array([item["zyx"] for item in cluster["points"]], dtype=int)
    anchor = points[
        np.argmin(np.sum((points - np.median(points, axis=0)) ** 2, axis=1))
    ]
    side = 2 * radius + 1
    grid = np.moveaxis(np.indices((side,) * 3, dtype=np.int32), 0, -1) + anchor - radius
    observed = np.zeros((side,) * 3, np.uint8)
    local = points - anchor + radius
    in_bounds = np.all((local >= 0) & (local < side), axis=1)
    observed[tuple(local[in_bounds].T)] = 1
    cells = []
    for name in sorted(cluster["samples"]):
        info = transforms[name]
        if info["root"] != cluster["group"]:
            raise ValueError("Inconsistent group")
        pose = Pose(tuple(info["axes"]), tuple(info["delta"]))
        ct = extract(load(name, "sha256"), pose, grid, 0)
        labels = extract(load(name, "label_sha256"), pose, grid, 255)
        # At every selected point the corresponding local label must equal
        # the one recorded by the pair check. Other crops may lack that site.
        for p, inside, entry in zip(local, in_bounds, cluster["points"], strict=True):
            if (
                inside
                and name in entry["labels"]
                and labels[tuple(p)] != entry["labels"][name]
            ):
                raise ValueError("Review point does not reproduce")
        inv = pose.inverse()
        cells.append(
            {
                "name": name,
                "ct": encode(ct),
                "mask": encode(labels),
                "axis": inv.rotation.tolist(),
                "anchor": inv.apply(anchor).tolist(),
                "summary": cluster["samples"][name],
            }
        )
    return {
        "root": cluster["group"],
        "n": len(points),
        "shown": int(in_bounds.sum()),
        "corner": (anchor - radius).tolist(),
        "cells": cells,
        "strict": encode(observed),
    }


def build(report, images, labels, output, radius=28):
    if not 5 <= radius <= 60:
        raise ValueError("Choose a radius from 5 to 60 voxels")
    if output.suffix.lower() != ".html":
        raise ValueError("Choose an HTML destination")
    if output.exists():
        raise FileExistsError(f"Use a new file name for the private viewer at {output}")

    def read(name):
        return json.loads((report / (name + ".json")).read_text(encoding="utf-8"))

    groups = read("review")
    if not groups:
        raise ValueError("No strict sites. Run a labeled audit first.")
    info = read("poses")
    records = read("inputs")
    paths = {"sha256": identify(images), "label_sha256": identify(labels)}

    @lru_cache(maxsize=6)
    def load(name, key):
        file = paths[key][name]
        data = file.read_bytes()
        if records[name][key] != hashlib.sha256(data).hexdigest():
            raise ValueError(f"Changed source file {file}")
        return read_image(io.BytesIO(data))

    rows = []
    for i, cluster in enumerate(groups, 1):
        rows.append(crop_group(cluster, info, load, radius))
        print("Prepared cluster", i, "of", len(groups), flush=True)
    load.cache_clear()
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(
        {"radius": radius, "groups": rows}, separators=(",", ":")
    ).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        template.replace("__LOCAL_REVIEW_DATA__", payload), encoding="utf-8"
    )
    print("Keep this file private. It embeds CT and label excerpts.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--radius", type=int, default=28)
    a = parser.parse_args()
    build(a.report, a.images, a.labels, a.output, a.radius)


if __name__ == "__main__":
    main()
