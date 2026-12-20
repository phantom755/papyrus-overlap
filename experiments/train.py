"""Paired experiment. The only changed training input is the label channel."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from network import Net, inside, loss

VARIANTS = {"original": 1, "extra": 3, "strict": 9}


def read(data, name, device):
    records = json.loads((data / (name + ".json")).read_text())
    source = np.memmap(data / (name + ".bin"), mode="r", dtype="u1")
    view = source.reshape(len(records), 2, 64, 64, 64)
    result = torch.empty(view.shape, device=device, dtype=torch.uint8)
    for i in range(0, len(records), 32):
        result[i : i + 32].copy_(torch.from_numpy(view[i : i + 32].copy()))
    return records, result


def measure(counts):
    tp, fp, fn = map(int, counts)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "dice": 2 * tp / max(1, 2 * tp + fp + fn),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
    }


@torch.inference_mode()
def evaluate(net, records, test, batch):
    net.eval()
    counts = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    for i in range(0, len(records), batch):
        x = test[i : i + batch]
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            pred = inside(net(x[:, 0])) >= 0
        y = inside(x[:, 1])
        mask = torch.stack([pred & (y == 1), pred & (y == 0), ~pred & (y == 1)], 1)
        values = mask.sum((2, 3, 4)).cpu().numpy()
        for j, row in enumerate(values):
            counts[records[i + j]["sample"]] += row
    return {
        "overall": measure(np.sum(list(counts.values()), axis=0)),
        "mean_crop_dice": float(np.mean([measure(v)["dice"] for v in counts.values()])),
        "by_crop": {s: measure(v) for s, v in counts.items()},
    }


def fit_variant(train, test, records, variant, seed, args):
    path = args.data / f"{variant}_{seed}_{args.steps}"
    if path.with_suffix(".json").exists():
        print("Keeping previous run", path.name, flush=True)
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net().to(train.device)
    signature = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters())
    ).hexdigest()
    start = time.monotonic()
    amp = train.is_cuda
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.0015, weight_decay=0.01, foreach=False
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 0.002, total_steps=args.steps, pct_start=0.12, cycle_momentum=False
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=128)
    errors = []
    steps = 0
    for k in range(1, args.steps + 1):
        ix = rng.integers(0, len(train), size=args.batch, dtype="i8")
        x = train.index_select(0, torch.as_tensor(ix, device=train.device))
        order = rng.permutation([2, 3, 4]).tolist()
        flip = (np.flatnonzero(rng.integers(0, 2, size=3)) + 2).tolist()
        x = x.permute(0, 1, *order).flip(flip).contiguous()
        ct = x[:, 0]
        y = (x[:, 1] // VARIANTS[variant]) % 3
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            value = loss(net(ct), y)
        if not torch.isfinite(value):
            raise ValueError("Nonfinite loss")
        scaler.scale(value).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= before:
            schedule.step()
            steps += 1
        errors.append(value.item())
        if k in [1, 5, 20] or k % 100 == 0:
            print(
                variant,
                seed,
                k,
                round(float(np.mean(errors[-100:])), 5),
                "elapsed",
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
    state = path.with_suffix(".pt")
    torch.save(
        {
            "model": net.state_dict(),
            "seed": seed,
            "variant": variant,
            "steps": args.steps,
        },
        state,
    )
    score = evaluate(net, records, test, args.batch)
    score.update(
        {
            "seed": seed,
            "variant": variant,
            "batch": args.batch,
            "steps": args.steps,
            "updates": steps,
            "initial_sha256": signature,
            "fit_count": len(train),
            "test_count": len(test),
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name() if amp else "cpu",
        }
    )
    path.with_suffix(".json").write_text(
        json.dumps(score, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Final",
        variant,
        seed,
        score["overall"],
        "mean",
        score["mean_crop_dice"],
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[441, 1163, 7081])
    parser.add_argument(
        "--variants", choices=list(VARIANTS), nargs="+", default=list(VARIANTS)
    )
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()
    t = time.monotonic()
    parts, train = read(args.data, "fit", args.device)
    records, test = read(args.data, "test", args.device)
    if {r["sample"] for r in parts} & {r["sample"] for r in records}:
        raise ValueError("Fit and evaluation overlap")
    print(
        "Loaded",
        len(train),
        len(test),
        round(time.monotonic() - t, 1),
        "seconds",
        flush=True,
    )
    for seed in args.seeds:
        for variant in args.variants:
            fit_variant(train, test, records, variant, seed, args)


if __name__ == "__main__":
    main()
