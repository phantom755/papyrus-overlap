"""Find overlapping CT scan crops, review annotations and generate grouped folds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from . import audit, folds
from .index import index_image, read_image
from .registration import candidates, connect


def table(path, rows, empty_fields=()):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0]) if rows else empty_fields, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def write(path, content):
    path.write_text(
        json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def identify(folder):
    paths = sorted(
        f
        for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in {".tif", ".tiff"}
    )
    ids = {p.stem: p for p in paths}
    if len(ids) != len(paths):
        raise ValueError("Duplicate TIFF stems in the same directory")
    if not paths:
        raise ValueError(f"No TIFF files in {folder}")
    return ids


def build(files, cache, workers):
    start = time.monotonic()
    records = {}

    def task(file):
        return index_image(file, cache)

    with ThreadPoolExecutor(workers) as pool:
        for i, entry in enumerate(pool.map(task, files.values()), 1):
            records[Path(entry["file"]).stem] = entry
            if i == 1 or i % 30 == 0 or i == len(files):
                print(
                    "Indexed",
                    i,
                    "of",
                    len(files),
                    "in",
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
    return records


def verify(files, labels, records, proposal, min_votes=8):
    @lru_cache(maxsize=5)
    def load(k, kind):
        path = (files if kind == "ct" else labels)[k]
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if kind == "ct" and digest != records[k]["sha256"]:
            raise ValueError(f"Image changed while running at {path}")
        arr = read_image(io.BytesIO(data))
        if list(arr.shape) != records[k]["shape"]:
            raise ValueError(f"Shape mismatch at {path}")
        if kind == "labels":
            if arr.max() > 2:
                raise ValueError(f"Unexpected label outside 0, 1, 2 at {path}")
            records[k]["label_sha256"] = digest
        return arr

    passed = []
    links = []
    conflicts = []
    rejected = []
    n = 0
    for (a, b, pose), count in sorted(proposal.items()):
        if count < min_votes:
            continue
        n += 1
        stats, inside, low = audit.compare(load(a, "ct"), load(b, "ct"), pose)
        row = {
            "a": a,
            "b": b,
            "axis_z": pose.axes[0],
            "axis_y": pose.axes[1],
            "axis_x": pose.axes[2],
            "dz": pose.delta[0],
            "dy": pose.delta[1],
            "dx": pose.delta[2],
            "votes": count,
            **stats,
        }
        if stats["equal"] * 10 < 7 * stats["volume"] or stats["rich_exact"] < 4096:
            rejected.append(row)
            continue
        if labels is not None:
            counts, points, left, right = audit.compare_labels(
                load(a, "labels"), load(b, "labels"), pose, inside, low
            )
            row.update(counts)
            conflicts.append((a, b, points, left, right))
        passed.append(row)
        links.append((a, b, pose))
        if n == 1 or n % 10 == 0:
            print("Checked", n, "registrations,", len(passed), "confirmed", flush=True)
    load.cache_clear()
    return passed, links, conflicts, rejected


def summarize(out, records, proposals, verified, nfold, seed):
    passed, links, conflicts, rejected = verified
    roots, poses = connect(links)
    evidence = audit.evidence_map()
    for a, b, points, left, right in conflicts:
        audit.add_evidence(evidence, roots[a], poses[a], a, b, points, left, right)
    clusters = audit.localize(evidence, poses)
    splits, risks = folds.study(list(records), roots, passed, nfold, seed)
    groups = {
        name: {"root": roots[name], "axes": p.axes, "delta": p.delta}
        for name, p in sorted(poses.items())
    }
    linked_sizes = Counter(roots.values())
    column_names = [
        "rich_exact",
        "joint_known",
        "fg_union",
        "conflict",
        "distance_gt1",
        "distance_gt2",
        "distance_gt2_interior",
        "a_fg_b_unknown",
        "b_fg_a_unknown",
    ]
    report = {
        "crops": len(records),
        "anchors": sum(r["count"] for r in records.values()),
        "poses_with_votes": len(proposals),
        "pairs_verified": len(passed),
        "pairs_rejected_after_voting": len(rejected),
        "fully_equal_overlaps": sum(r["equal"] == r["volume"] for r in passed),
        "non_identity_axes": sum(p.axes != (1, 2, 3) for _, _, p in links),
        "crops_in_shared_groups": len(roots),
        "sizes_of_shared_groups": dict(sorted(linked_sizes.items())),
        "total_groups_including_singletons": len(records)
        - len(roots)
        + len(linked_sizes),
        "pair_totals": {
            k: sum(r[k] for r in passed)
            for k in column_names
            if passed and k in passed[0]
        },
        "fold_comparison": risks,
    }
    if conflicts:
        report["unique_strict_points"] = sum(c["n"] for c in clusters)
        report["strict_cluster_sizes"] = [c["n"] for c in clusters]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "inputs.json", records)
    table(
        out / "pairs.csv", passed, ["a", "b", "votes", "equal", "volume", "rich_exact"]
    )
    table(
        out / "rejected.csv",
        rejected,
        ["a", "b", "votes", "equal", "volume", "rich_exact"],
    )
    write(out / "poses.json", groups)
    write(out / "review.json", clusters)
    table(out / "folds.csv", splits)
    write(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    files = identify(args.images)
    labels = identify(args.labels) if args.labels else None
    if labels is not None and files.keys() != labels.keys():
        parser.error("Image and label names must match")
    if args.work.resolve() in [f.resolve() for f in (args.images, args.labels) if f]:
        parser.error("Keep the work directory separate from the inputs")
    if args.work.joinpath("report", "summary.json").exists():
        parser.error(
            "A completed report exists. Use a new work directory or move the old report."
        )
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be between 1 and 32")
    cache = args.work / "index"
    records = build(files, cache, args.workers)
    proposals = candidates(list(files), cache)
    print(
        "Registrations with at least eight votes",
        sum(n >= 8 for n in proposals.values()),
        flush=True,
    )
    confirmed = verify(files, labels, records, proposals)
    report = summarize(
        args.work / "report", records, proposals, confirmed, args.folds, args.seed
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
