"""Build a private, linked before/after/donor gallery for transferred recto labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .fusion import sources
from .index import read_image
from .registration import Pose
from .review import encode


def patch(a, center, radius, fill=0):
    low = np.asarray(center) - radius
    size = 2 * radius + 1
    p = np.full((size,) * 3, fill, dtype=a.dtype)
    left = np.maximum(0, low)
    right = np.minimum(a.shape, low + size)
    if np.all(right > left):
        p[tuple(map(slice, left - low, right - low))] = a[
            tuple(map(slice, left, right))
        ]
    return p


def transform(poses, name):
    record = poses[name]
    return Pose(tuple(record["axes"]), tuple(record["delta"]))


def example(s, records, y, poses, r):
    if y.shape != s.labels.shape or np.any((s.labels != 2) & (y != s.labels)):
        raise ValueError("The extra labels must preserve all original known labels")
    add = (y == 1) & (s.labels == 2)
    sites = np.argwhere(add)
    if len(sites) == 0:
        return None
    local = sites[np.argmin(np.sum((sites - np.median(sites, 0)) ** 2, axis=1))]
    anchor = local + s.origin
    match = patch(s.image, local, 3)
    if np.ptp(match) < 28 or np.any(
        np.minimum(local, np.array(y.shape) - 1 - local) < 3
    ):
        raise ValueError("Invalid transfer center")

    def donor():
        for other in records:
            if s.name == other.name:
                continue
            pos = anchor - other.origin
            if np.any(np.minimum(pos, np.array(other.image.shape) - 1 - pos) < 3):
                continue
            if other.labels[tuple(pos)] == 1 and np.array_equal(
                match, patch(other.image, pos, 3)
            ):
                return other
        raise ValueError("Missing exact source for transfer")

    peer = donor()
    highlighted = patch(add.astype(np.uint8), local, r)

    def cell(record, labels, title, detail, transferred=False):
        inv = transform(poses, record.name).inverse()
        center = anchor - record.origin
        return {
            "name": title,
            "detail": detail,
            "transferred": transferred,
            "ct": encode(patch(record.image, center, r)),
            "mask": encode(patch(labels, center, r, 255)),
            "axis": inv.rotation.tolist(),
            "anchor": inv.apply(anchor).tolist(),
        }

    return {
        "sample": s.name,
        "root": poses[s.name]["root"],
        "n": len(sites),
        "shown": int(highlighted.sum()),
        "corner": (anchor - r).tolist(),
        "strict": encode(highlighted),
        "cells": [
            cell(s, s.labels, "Original · " + s.name, "The center starts as unknown"),
            cell(
                s, y, "Extra · " + s.name, "Same CT with transferred supervision", True
            ),
            cell(
                peer,
                peer.labels,
                "Contributor · " + peer.name,
                "The central 7³ CT block matches exactly",
            ),
        ],
    }


def gather(report, images, labels, extra, poses, group, r):
    records = sources(report, images, labels, group)
    examples = []
    for s in records:
        y = read_image(extra / (s.name + ".tif"))
        y, _ = transform(poses, s.name).orient(y)
        region = example(s, records, y, poses, r)
        if region is not None:
            examples.append(region)
            print(
                s.name,
                region["n"],
                region["shown"],
                region["cells"][-1]["name"],
                flush=True,
            )
    return examples


def build(report, images, labels, extra, output, radius=44):
    if not 5 <= radius <= 60 or output.suffix.lower() != ".html":
        raise ValueError("Expected radius 5 to 60 and an HTML destination")
    if output.exists():
        raise FileExistsError(output)
    poses = json.loads((report / "poses.json").read_text(encoding="utf-8"))
    rows = []
    for key in sorted({p["root"] for p in poses.values()}):
        rows.extend(gather(report, images, labels, extra, poses, key, radius))
    if not rows:
        raise ValueError("No foreground transfers to show")
    payload = json.dumps(
        {"mode": "examples", "radius": radius, "groups": rows}, separators=(",", ":")
    ).replace("<", "\\u003c")
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8") as f:
        f.write(html.replace("__LOCAL_REVIEW_DATA__", payload))
    print("Keep this file private. It embeds CT and label excerpts.", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("report", "images", "labels", "extra", "output"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--radius", type=int, default=44)
    build(**vars(cli.parse_args()))


if __name__ == "__main__":
    main()
