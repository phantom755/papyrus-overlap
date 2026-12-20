"""Secondary analysis of score rankings, independent of a foreground threshold."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

BINS = 4096
LIMIT = 16


def histogram(logit, target):
    """Quantize logits to fixed bins and leave unknowns out of the histogram."""
    if target.shape != logit.shape or not np.isfinite(logit).all():
        raise ValueError("Expected matching finite scores")
    keep = target < 2
    idx = (
        ((logit[keep] + LIMIT) * (BINS / (2 * LIMIT)))
        .clip(0, BINS - 1)
        .astype(np.int32)
    )
    idx += BINS * target[keep].astype(np.int32)
    return np.bincount(idx, minlength=BINS * 2).reshape(2, BINS)


def metrics(counts):
    negative, positive = counts[:, ::-1].astype(np.float64)
    p, n = positive.sum(), negative.sum()
    if min(p, n) == 0:
        raise ValueError("Need both classes")
    tp, fp = np.cumsum(positive), np.cumsum(negative)
    area = np.dot(negative, tp - positive * 0.5) / (p * n)
    ap = np.dot(positive, tp / np.maximum(1, tp + fp)) / p
    return {"roc_auc": float(area), "ap": float(ap), "prevalence": float(p / (p + n))}


def rank_one(net, data, records, batch, device):
    import torch
    from network import inside

    counts = defaultdict(lambda: np.zeros((2, BINS), np.int64))
    with torch.inference_mode():
        for i in range(0, len(records), batch):
            block = torch.from_numpy(data[i : i + batch].copy())
            x = block[:, 0].to(device)
            scores = inside(net(x)).cpu().numpy()
            labels = inside(block[:, 1]).numpy()
            for j, (score, y) in enumerate(zip(scores, labels, strict=True)):
                counts[records[i + j]["sample"]] += histogram(score, y)
    per = {k: metrics(h) for k, h in counts.items()}
    return {
        "pooled": metrics(np.sum(list(counts.values()), axis=0)),
        "macro": {
            k: float(np.mean([v[k] for v in per.values()]))
            for k in ("roc_auc", "ap", "prevalence")
        },
        "by_crop": per,
    }


def main():
    import torch
    from network import Net

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--batch", type=int, default=2)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--steps", type=int, default=1600)
    cli.add_argument("--seeds", type=int, nargs="+", default=[441, 1163, 7081])
    a = cli.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    records = json.loads((a.data / "test.json").read_text(encoding="utf-8"))
    data = np.memmap(a.data / "test.bin", mode="r", dtype="u1").reshape(
        len(records), 2, 64, 64, 64
    )
    net = Net().to(a.device).eval()
    for seed in a.seeds:
        for name in ("original", "extra", "strict"):
            key = f"{name}_{seed}_{a.steps}"
            f = a.output / (key + ".json")
            if f.exists():
                print("Cached", key, flush=True)
                continue
            t = time.perf_counter()
            ck = torch.load(
                a.data / (key + ".pt"), weights_only=True, map_location="cpu"
            )
            if (ck["seed"], ck["steps"], ck["variant"]) != (seed, a.steps, name):
                raise ValueError("Wrong model")
            net.load_state_dict(ck["model"])
            result = rank_one(net, data, records, a.batch, a.device)
            result.update(
                variant=name,
                seed=seed,
                steps=a.steps,
                device=a.device,
                precision="float32",
                bins=BINS,
                logit_limit=LIMIT,
            )
            print(
                key, round(time.perf_counter() - t, 2), "s", result["macro"], flush=True
            )
            temp = f.with_suffix(".part")
            temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            temp.replace(f)


if __name__ == "__main__":
    main()
