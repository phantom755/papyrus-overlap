"""Compare the same test crop IDs across treatments. Resample at the crop level."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NAMES = ("original", "extra", "strict")
KEYS = ("tp", "fp", "fn")


def dice(x):
    tp, fp, fn = np.moveaxis(x, -1, 0)
    return (2.0 * tp) / np.maximum(1, 2.0 * tp + fp + fn)


def compare(records, replicas=10000):
    """Expect one row per variant and seed. Keep all seeds together per source."""
    if not records:
        raise ValueError("Missing results")
    variants = {r["variant"] for r in records}
    seeds = sorted({r["seed"] for r in records})
    pairs = {(r["variant"], r["seed"]): r for r in records}
    ids = sorted(records[0]["by_crop"])
    if (
        len(pairs) != len(records)
        or set(NAMES) != variants
        or len(records) != len(seeds) * len(NAMES)
    ):
        raise ValueError("Each seed needs exactly one result for each variant")
    if not ids or replicas < 1:
        raise ValueError("Test IDs and resamples required")
    settings = ("steps", "batch", "fit_count", "test_count")
    if len({tuple(r[q] for q in settings) for r in records}) != 1:
        raise ValueError("Unmatched experiment settings")
    arr = np.empty((len(NAMES), len(seeds), len(ids), 3), np.int64)
    summary = []
    for j, seed in enumerate(seeds):
        base = pairs[NAMES[0], seed]
        for k, name in enumerate(NAMES):
            r = pairs[name, seed]
            if (
                r["initial_sha256"] != base["initial_sha256"]
                or sorted(r["by_crop"]) != ids
            ):
                raise ValueError("Unmatched test crops or initial parameters")
            x = np.asarray([[r["by_crop"][s][v] for v in KEYS] for s in ids], np.int64)
            if np.any(x < 0) or not np.array_equal(
                x.sum(0), [r["overall"][v] for v in KEYS]
            ):
                raise ValueError("Inconsistent counts")
            arr[k, j] = x
            summary.append(
                {
                    "seed": seed,
                    "variant": name,
                    "updates": r["updates"],
                    "mean_crop_dice": float(dice(x).mean()),
                    "pooled_dice": float(dice(x.sum(0))),
                }
            )
    if not np.all(arr[..., 0] + arr[..., 2] == arr[0, 0, :, 0] + arr[0, 0, :, 2]):
        raise ValueError("Mismatch in the held-out positives")
    units = dice(arr)
    estimates = units.mean((1, 2))
    pooled = dice(arr.sum(2)).mean(1)
    by_crop = units.mean(1)
    # Primary comparison. Each crop contributes one paired difference averaged
    # across runs, regardless of how many annotations it contains.
    rng = np.random.default_rng(918105)
    draws = rng.integers(len(ids), size=(replicas, len(ids)))
    differences = {}
    for k, name in enumerate(NAMES[1:], 1):
        delta = by_crop[k] - by_crop[0]
        boot = delta[draws].mean(1)
        differences[name] = {
            "delta_mean_crop_dice": float(delta.mean()),
            "percentile_95_crop_resampling": np.quantile(boot, [0.025, 0.975]).tolist(),
            "delta_pooled_dice": float(pooled[k] - pooled[0]),
            "seeds_delta_mean_crop_dice": (units[k] - units[0]).mean(1).tolist(),
            "improved": int((delta > 0).sum()),
            "tied": int((delta == 0).sum()),
            "worse": int((delta < 0).sum()),
        }
    return {
        "crops": len(ids),
        "seeds": seeds,
        "replicas": replicas,
        "settings": {q: records[0][q] for q in settings},
        "means": {
            name: {
                "mean_crop_dice": float(estimates[k]),
                "pooled_dice": float(pooled[k]),
            }
            for k, name in enumerate(NAMES)
        },
        "paired_vs_original": differences,
        "runs": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[441, 1163, 7081])
    parser.add_argument("--steps", type=int, default=1600)
    a = parser.parse_args()
    rows = []
    for seed in a.seeds:
        for name in NAMES:
            r = json.loads(
                (a.data / f"{name}_{seed}_{a.steps}.json").read_text(encoding="utf-8")
            )
            if (r["variant"], r["seed"], r["steps"]) != (name, seed, a.steps):
                raise ValueError("Results and file name disagree")
            rows.append(r)
    meta = compare(rows)
    data = json.dumps(meta, indent=2)
    print(data)
    if a.output:
        with a.output.open("x", encoding="utf-8") as f:
            f.write(data + "\n")


if __name__ == "__main__":
    main()
