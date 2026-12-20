"""Find reproducible landmarks independent of crop origin and signed axis order."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import tifffile

FORMAT = 1
LANDMARK = np.dtype([("key", "<u8"), ("point", "<i4", (3,)), ("frame", "i1", (3,))])
OFFSETS = np.indices((7,) * 3, dtype=np.int32).reshape(3, -1) - 3


def directions(a, point):
    """Choose three ordered signed rays by intensity, ignoring ambiguous points."""
    # point is a row-major linear index. Pack values along each half-axis
    # into three bytes so that comparisons are lexicographic.
    rays = np.array(a.strides, np.int64)[:, None] * np.array([1, -1])
    flat = a.ravel()
    steps = rays[None, :, :]
    origin = point[:, None, None]
    code = flat[origin + steps].astype(np.uint32)
    for distance in [2, 3]:
        code = (code << 8) + flat[origin + steps * distance]
    best = code.max(axis=2)
    valid = (code[:, :, 0] != code[:, :, 1]).all(1)
    order = np.argsort(best, axis=1)[:, ::-1]
    ranked = np.take_along_axis(best, order, axis=1)
    valid &= (ranked[:, 1:] != ranked[:, :-1]).all(1)
    signs = np.where(code[:, :, 0] > code[:, :, 1], 1, -1)
    return valid, ((order + 1) * np.take_along_axis(signs, order, axis=1)).astype(
        np.int8
    )


def detect(image):
    """Return local 7³ CT hashes. Only equality of verified source voxels is evidence."""
    if image.ndim != 3 or image.dtype != np.uint8:
        raise ValueError("An unsigned 8-bit ZYX image is required")
    a = np.ascontiguousarray(image)
    if min(a.shape) < 7:
        return np.empty(0, dtype=LANDMARK)
    stride = np.array(a.strides, dtype=np.int64)
    flat = a.ravel()
    parts = []
    for lo in range(3, a.shape[0] - 3, 24):
        hi = min(lo + 24, a.shape[0] - 3)
        # uint8 wraparound implements modulo 256. Both predicates are
        # invariant under all 48 axis permutations and reflections.
        selector = a[lo:hi, 3:-3, 3:-3] * np.uint8(29)
        for off in [-1, 1]:
            selector += a[lo + off : hi + off, 3:-3, 3:-3]
            selector += a[lo:hi, 3 + off : -3 + off, 3:-3]
            selector += a[lo:hi, 3:-3, 3 + off : -3 + off]
        z, y, x = np.nonzero(selector == 5)
        loc = (z + lo) * stride[0] + (y + 3) * stride[1] + (x + 3)
        check = flat[loc] * np.uint8(13)
        for step in stride:
            check += flat[loc + step * 2]
            check += flat[loc - step * 2]
        loc = loc[(check & 15) == 3]
        if not loc.size:
            continue
        valid, frame = directions(a, loc)
        loc, frame = loc[valid], frame[valid]
        for offset in range(0, len(loc), 1024):
            ix = slice(offset, offset + 1024)
            centers, axes = loc[ix], frame[ix]
            steps = stride[np.abs(axes) - 1] * np.sign(axes)
            patch = flat[centers[:, None] + steps @ OFFSETS]
            ok = np.ptp(patch, axis=1) >= 28
            if not ok.any():
                continue
            found = np.empty(int(ok.sum()), dtype=LANDMARK)
            found["point"] = np.array(np.unravel_index(centers[ok], a.shape)).T
            found["frame"] = axes[ok]
            found["key"] = [
                int.from_bytes(hashlib.blake2b(c, digest_size=8).digest(), "little")
                for c in patch[ok]
            ]
            parts.append(found)
    return np.concatenate(parts) if parts else np.empty(0, dtype=LANDMARK)


def read_image(file):
    a = tifffile.imread(file, maxworkers=1)
    if a.dtype != np.uint8 or a.ndim != 3:
        raise ValueError(f"Expected uint8 ZYX image at {file}")
    return a


def index_image(file: Path, directory: Path):
    """A cache hit requires the same input bytes, algorithm and file name."""
    data = file.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    dest = directory / (file.stem + ".npz")
    if dest.exists():
        with np.load(dest, allow_pickle=False) as archive:
            record = json.loads(archive["record"].item())
            if (
                record.get("sha256") == sha
                and record.get("format") == FORMAT
                and record.get("file") == file.name
            ) and len(archive["points"]) == record["count"]:
                return record
    a = read_image(io.BytesIO(data))
    hits = detect(a)
    entry = {
        "file": file.name,
        "sha256": sha,
        "shape": list(a.shape),
        "count": len(hits),
        "format": FORMAT,
    }
    directory.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as handle:
        np.savez(handle, points=hits, record=json.dumps(entry))
    tmp.replace(dest)
    return entry
