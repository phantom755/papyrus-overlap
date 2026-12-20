"""Propose and compose integer transforms using repeated texture landmarks."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .index import LANDMARK


def matrix(axes):
    """Each column contains the direction of a positive input axis in the output."""
    a = np.asarray(axes, dtype=np.int64)
    if a.shape != (3,) or sorted(abs(a).tolist()) != [1, 2, 3]:
        raise ValueError("Expected a signed permutation of 1, 2, 3")
    m = np.zeros((3, 3), np.int64)
    m[np.abs(a) - 1, np.arange(3)] = np.sign(a)
    return m


@dataclass(frozen=True, order=True)
class Pose:
    """Map voxels in the source volume to an integer reference frame, ZYX."""

    axes: tuple[int, int, int] = (1, 2, 3)
    delta: tuple[int, int, int] = (0, 0, 0)

    @property
    def rotation(self):
        return matrix(self.axes)

    @classmethod
    def from_matrix(cls, rotation, delta):
        axes = tuple(map(int, np.arange(1, 4) @ rotation))
        if not np.array_equal(matrix(axes), rotation):
            raise ValueError("Transforms must be signed permutations")
        shift = tuple(map(int, delta))
        if len(shift) != 3 or not np.array_equal(shift, delta):
            raise ValueError("Non-integer offset")
        return cls(axes, shift)

    def apply(self, positions):
        return np.asarray(positions) @ self.rotation.T + self.delta

    def inverse(self):
        r = self.rotation.T
        return Pose.from_matrix(r, -r @ self.delta)

    def then(self, outer):
        return Pose.from_matrix(outer.rotation @ self.rotation, outer.apply(self.delta))

    def orient(self, volume):
        """Axis-aligned view and reference coordinate of its first voxel."""
        r = self.rotation
        order = np.abs(r).argmax(axis=1)
        result = np.transpose(volume, order)
        neg = np.where(r.sum(axis=1) < 0)[0]
        origin = np.array(self.delta) + np.minimum(
            0, r @ (np.asarray(volume.shape) - 1)
        )
        return np.flip(result, axis=tuple(neg)), origin


def overlap(a, b, pose):
    """Corresponding views and their shared lower corner in image A's frame."""
    aligned, origin = pose.orient(b)
    low = np.maximum(origin, 0)
    high = np.minimum(a.shape, np.asarray(aligned.shape) + origin)
    if np.any(high <= low):
        raise ValueError("Images do not intersect")
    sa = tuple(map(slice, low, high))
    sb = tuple(map(slice, low - origin, high - origin))
    return a[sa], aligned[sb], low


def vote(left, right):
    r = matrix(left["frame"]) @ matrix(right["frame"]).T
    return Pose.from_matrix(r, left["point"] - r @ right["point"])


def candidates(names, cache: Path, max_repeat=8):
    """A shared key votes for one rigid registration. Frequent patterns are ignored."""
    if len(set(names)) != len(names):
        raise ValueError("Duplicate identifiers")
    arrays = []
    for name in names:
        with np.load(cache / (name + ".npz"), allow_pickle=False) as f:
            hits = f["points"]
            if hits.dtype != LANDMARK:
                raise ValueError("Incompatible landmark cache")
            arrays.append(hits)
    lengths = list(map(len, arrays))
    labels = np.repeat(np.arange(len(arrays), dtype=np.int32), lengths)
    table = np.concatenate(arrays)
    del arrays
    ix = np.argsort(table["key"])
    hashes = table["key"][ix]
    repeated = np.flatnonzero(hashes[1:] == hashes[:-1])
    votes = Counter()
    start = 0
    while start < len(repeated):
        end = start + 1
        while end < len(repeated) and repeated[end] == repeated[end - 1] + 1:
            end += 1
        if end - start + 1 <= max_repeat:
            group = ix[repeated[start] : repeated[end - 1] + 2]
            # A landmark with several occurrences in the same volume is ambiguous.
            unique, counts = np.unique(labels[group], return_counts=True)
            eligible = set(unique[counts == 1])
            for m, n in combinations((k for k in group if labels[k] in eligible), 2):
                if labels[m] > labels[n]:
                    m, n = n, m
                pose = vote(table[m], table[n])
                votes[names[labels[m]], names[labels[n]], pose] += 1
        start = end
    return votes


def connect(pairs):
    """Place all linked crops in their component's frame. Enforce cycle closure."""
    edges = defaultdict(list)
    for a, b, pose in pairs:
        edges[a].append((b, pose))
        edges[b].append((a, pose.inverse()))
    roots = {}
    poses = {}
    for root in sorted(edges):
        if root in poses:
            continue
        roots[root] = root
        poses[root] = Pose()
        todo = [root]
        while todo:
            node = todo.pop()
            for neighbor, transform in edges[node]:
                found = transform.then(poses[node])
                if neighbor in poses:
                    if roots[neighbor] != root or found != poses[neighbor]:
                        raise ValueError(
                            f"Conflicting registrations at {node}, {neighbor}"
                        )
                else:
                    poses[neighbor] = found
                    roots[neighbor] = root
                    todo.append(neighbor)
    return roots, poses
