"""Repeat the analysis excluding IDs present in the previous project's manifest."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

try:
    from .compare import KEYS, NAMES, compare
except ImportError:
    from compare import KEYS, NAMES, compare

HERE = Path(__file__).resolve().parent


def samples():
    plan = json.loads((HERE / "sampling.json").read_text(encoding="utf-8"))
    with (HERE.parent / "results/folds.csv").open(encoding="utf-8", newline="") as h:
        ids = {r["sample"] for r in csv.DictReader(h)}
    pool = sorted(ids.difference(plan["excluded"]))
    expected = (HERE / "validation.txt").read_text(encoding="utf-8").splitlines()
    if (
        len(pool) != 665
        or sorted(random.Random(plan["seed"]).sample(pool, 64)) != expected
    ):
        raise ValueError("Could not reproduce validation selection")
    prior = set(plan["previously_listed"])
    kept = sorted(set(expected) - prior)
    if len(kept) != 51 or len(prior) != 13:
        raise ValueError("Unexpected earlier manifest overlap")
    return expected, kept


def repeat(trial, ranking):
    ids, kept = samples()
    estimates = {}
    runs = []
    for name in NAMES:
        rank = []
        for seed in [441, 1163, 7081]:
            file = f"{name}_{seed}_1600.json"
            x, y = (
                json.loads((d / file).read_text(encoding="utf-8"))
                for d in [trial, ranking]
            )
            for obj in [x, y]:
                if (obj["variant"], obj["seed"], sorted(obj["by_crop"])) != (
                    name,
                    seed,
                    ids,
                ):
                    raise ValueError("Inconsistent records")
            r = x["by_crop"] = {k: x["by_crop"][k] for k in kept}
            x["overall"] = {key: sum(v[key] for v in r.values()) for key in KEYS}
            x["test_count"] = len(kept) * 8
            runs.append(x)
            rank.append(
                [
                    [y["by_crop"][s][m] for m in ["roc_auc", "ap", "prevalence"]]
                    for s in ids
                ]
            )
        q = np.array(rank)
        estimates[name] = {}
        for label, part in [("all", ids), ("subset", kept)]:
            m = q[:, [ids.index(k) for k in part]].mean((0, 1))
            estimates[name][label] = dict(
                zip(["roc_auc", "ap", "prevalence"], m.tolist(), strict=True)
            )
    return {"kept": kept, "subset": compare(runs), "ranking": estimates}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE.parent / "results/trial")
    cli.add_argument("--ranking", type=Path, default=HERE.parent / "results/ranking")
    cli.add_argument("--output", type=Path)
    a = cli.parse_args()
    result = repeat(a.trial, a.ranking)
    data = json.dumps(result, indent=2)
    if a.output:
        with a.output.open("x", encoding="utf-8") as f:
            f.write(data + "\n")
    print(data)
