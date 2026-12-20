"""Construct deterministic folds and measure shared CT across their boundaries."""

from __future__ import annotations

import random
from collections import defaultdict


def assign(names, roots, folds, seed):
    groups = defaultdict(list)
    for name in sorted(names):
        groups[roots.get(name, name)].append(name)
    if not 2 <= folds <= len(groups):
        raise ValueError(f"Choose between 2 and {len(groups)} folds")
    # Descending component size first. Shuffle equal-size groups reproducibly.
    keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))
    counts = [0] * folds
    result = {}
    for group in keys:
        f = counts.index(min(counts))
        for name in groups[group]:
            result[name] = f
        counts[f] += len(groups[group])
    return result


def risk(mapping, records):
    """Pair totals may include the same tissue more than once."""
    crossing = []
    linked = set()
    for row in records:
        a, b = row["a"], row["b"]
        if mapping[a] != mapping[b]:
            crossing.append(row)
            linked.update((a, b))
    result = {
        "cross_fold_pairs": len(crossing),
        "affected_crops": len(linked),
        "rich_exact_pair_voxels": sum(r["rich_exact"] for r in crossing),
    }
    if records and "joint_known" in records[0]:
        result.update(
            {
                "joint_known_pair_voxels": sum(r["joint_known"] for r in crossing),
                "fg_union_pair_voxels": sum(r["fg_union"] for r in crossing),
                "disagreements_in_joint_known": sum(r["conflict"] for r in crossing),
            }
        )
    return result


def study(names, roots, records, folds=5, seed=42):
    simple = assign(names, {}, folds, seed)
    grouped = assign(names, roots, folds, seed)
    unsafe = risk(simple, records)
    safe = risk(grouped, records)
    if safe["cross_fold_pairs"]:
        raise AssertionError("Group split failed to contain every confirmed edge")
    rows = [
        {
            "sample": k,
            "group": roots.get(k, k),
            "individual_fold": simple[k],
            "fold": grouped[k],
        }
        for k in sorted(names)
    ]
    report = {
        "folds": folds,
        "seed": seed,
        "individual": unsafe,
        "grouped": safe,
        "sizes": [list(grouped.values()).count(i) for i in range(folds)],
    }
    return rows, report
