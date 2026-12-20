"""Test a proposed partition or repeat a five-fold risk calculation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .folds import assign, risk


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def existing(rows, names, column):
    mapping = {}
    for row in rows:
        key = row["sample"]
        if key in mapping or not row.get(column, "").strip():
            raise ValueError(f"Missing or duplicate assignment for {key}")
        mapping[key] = row[column].strip()
    if set(mapping) != set(names):
        raise ValueError(
            "The proposed split must include each audited sample exactly once"
        )
    return mapping


def load(report):
    names = [row["sample"] for row in read(report / "folds.csv")]
    records = []
    for row in read(report / "pairs.csv"):
        records.append({k: v if k in ("a", "b") else int(v) for k, v in row.items()})
    return names, records


def repeat(names, records, folds=5, trials=1000):
    runs = [risk(assign(names, {}, folds, seed), records) for seed in range(trials)]
    levels = [0, 5, 50, 95, 100]
    return {
        "n": trials,
        "folds": folds,
        "seeds_inclusive": [0, trials - 1],
        "percentiles": levels,
        "values": {
            k: np.percentile([r[k] for r in runs], levels).tolist() for k in runs[0]
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--split", type=Path, help="CSV with columns sample and fold")
    p.add_argument("--column", default="fold")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument(
        "--fail-if-shared",
        action="store_true",
        help="Exit code 1 if any verified edge crosses a split",
    )
    args = p.parse_args()
    names, records = load(args.report)
    if args.split:
        chosen = existing(read(args.split), names, args.column)
        result = risk(chosen, records)
        result["links"] = [
            [r["a"], r["b"]] for r in records if chosen[r["a"]] != chosen[r["b"]]
        ]
    else:
        if args.trials < 1 or args.fail_if_shared:
            p.error("Use a positive trial count. The failure flag requires --split.")
        result = repeat(names, records, args.folds, args.trials)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.fail_if_shared and result["cross_fold_pairs"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
