"""Read matched CT and recto windows. Pass this object directly to a DataLoader."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import zarr


def read_rows(file):
    with Path(file).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def assignments(folds):
    mapping = {}
    for row in read_rows(folds):
        name = row["sample"]
        if name in mapping or not row["fold"].strip():
            raise ValueError(f"Missing or duplicate fold for {name}")
        mapping[name] = row["fold"].strip()
    return mapping


class Windows:
    """A map-style dataset with explicit partitioning, independent of torch.

    Each sample has two uint8 arrays of shape [edge,edge,edge] in ZYX order.
    Target 2 is unknown. Give every source of the same tissue the same split.
    """

    def __init__(
        self, mosaics, windows, folds, *, edge, include_folds, spanning_only=False
    ):
        self.folder = Path(mosaics)
        self.edge = int(edge)
        if self.edge < 1:
            raise ValueError("Invalid edge")
        if isinstance(include_folds, (str, bytes)):
            raise TypeError("Pass a collection of folds")
        include = {str(v) for v in include_folds}
        mapping = assignments(folds)
        if not include or include - set(mapping.values()):
            raise ValueError("Unknown or empty set of folds")
        self.rows = []
        self.paths = {}
        group_folds = {}
        seen = set()
        for row in read_rows(windows):
            if int(row["edge"]) != self.edge or (
                spanning_only and int(row["spans_sources"]) == 0
            ):
                continue
            group = row["group"]
            if not group or group in {".", ".."} or Path(group).name != group:
                raise ValueError("Invalid group ID")
            if group not in group_folds:
                folder = self.folder / (group + ".zarr")
                root = zarr.open_group(str(folder), mode="r")
                if not root.attrs.get("complete", False):
                    raise ValueError("Incomplete mosaic")
                names = [v["name"] for v in root.attrs["sources"]]
                if group not in names or not all(n in mapping for n in names):
                    raise ValueError("Unexpected group or missing assignment")
                parts = {mapping[n] for n in names}
                if len(parts) != 1:
                    raise ValueError("Overlapping crops must share a fold")
                if root["ct"].shape != root["labels"].shape:
                    raise ValueError("Incompatible label shape")
                group_folds[group] = parts.pop()
                self.paths[group] = folder
            if group_folds[group] not in include:
                continue
            low = tuple(int(row[k]) for k in "zyx")
            key = (group, low)
            if min(low) < 0 or key in seen:
                raise ValueError("Invalid or duplicate window")
            seen.add(key)
            self.rows.append((group, low, int(row["known"]), int(row["surface"])))
        self.handles = {}
        self.pid = None

    def __getstate__(self):
        return {**self.__dict__, "handles": {}, "pid": None}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        group, low, known, surface = self.rows[i]
        if self.pid != os.getpid():
            self.handles = {}
            self.pid = os.getpid()
        if group not in self.handles:
            self.handles[group] = zarr.open_group(str(self.paths[group]), mode="r")
        src = self.handles[group]
        window = tuple(slice(k, k + self.edge) for k in low)
        ct = src["ct"][window]
        y = src["labels"][window]
        if (
            ct.shape != (self.edge,) * 3
            or y.shape != ct.shape
            or not src["owner"][window].all()
        ):
            raise ValueError("Missing CT coverage or invalid window")
        if (
            y.max() > 2
            or np.count_nonzero(y != 2) != known
            or np.count_nonzero(y == 1) != surface
        ):
            raise ValueError("Unexpected label counts for this window")
        return ct, y
