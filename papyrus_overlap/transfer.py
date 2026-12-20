"""Project locally verified supervision back to source TIFFs without changing known labels."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile
import zarr
from scipy import ndimage as ndi

from .fusion import sources
from .registration import Pose


def transfer(ct, labels, composite, y, fg, bg, min_votes=1):
    """Augment unknown labels and report a leave-one-annotation-out check.

    Each input must be in the same ZYX frame. Copy labels only where the
    entire local CT block is identical, textured and free of contradictory votes.
    """
    if min_votes not in (1, 2):
        raise ValueError("Expected one or two required votes")
    if any(
        arr.shape != ct.shape or arr.dtype != np.uint8
        for arr in (labels, composite, y, fg, bg)
    ):
        raise ValueError("Aligned, equally shaped uint8 arrays are required")
    same = (
        ndi.minimum_filter(
            (ct == composite).view(np.uint8), size=7, mode="constant", cval=0
        )
        > 0
    )
    same &= ndi.maximum_filter(ct, 7) - ndi.minimum_filter(ct, 7) >= 28
    corroborated = ((y == 1) & (fg >= min_votes) & (bg == 0)) | (
        (y == 0) & (bg >= min_votes) & (fg == 0)
    )
    take = same & (labels == 2) & corroborated
    extra = np.where(take, y, labels)
    if np.any((extra != labels) & (labels != 2)):
        raise AssertionError("Changed an existing known label")
    clean = extra.copy()
    conflict = same & (fg > 0) & (bg > 0)
    clean[conflict] = 2

    # For known labels the current source contributed one vote. Remove it
    # *before* making a prediction. Never use the fused class in this check.
    valid = same & (labels != 2)
    if np.any(valid & (((labels == 1) & (fg == 0)) | ((labels == 0) & (bg == 0)))):
        raise ValueError("Recorded votes do not contain the source observation")
    other_fg = fg > (labels == 1)
    other_bg = bg > (labels == 0)
    comparable = valid & (other_fg | other_bg)
    accepted = comparable & (other_fg != other_bg)
    if min_votes > 1:
        # The target itself is a contributor on known labels. Its own vote
        # must not count toward corroboration, even in the case of agreement.
        accepted &= (fg >= min_votes + (labels == 1)) | (
            bg >= min_votes + (labels == 0)
        )

    def count(m):
        return int(np.count_nonzero(m))

    metrics = {
        "initial_known": count(labels != 2),
        "initial_surface": count(labels == 1),
        "added_surface": count(take & (y == 1)),
        "added_background": count(take & (y == 0)),
        "added_surface_multiple_votes": count(take & (y == 1) & (fg >= 2)),
        "strict_abstentions": count(conflict & (labels != 2)),
        "comparable": count(comparable),
        "accepted": count(accepted),
        "tp": count(accepted & other_fg & (labels == 1)),
        "tn": count(accepted & other_bg & (labels == 0)),
        "fp": count(accepted & other_fg & (labels == 0)),
        "fn": count(accepted & other_bg & (labels == 1)),
    }
    return extra, clean, metrics


def project(report, images, labels, mosaics, output, group, min_votes=1):
    members = sources(report, images, labels, group)
    poses = json.loads((report / "poses.json").read_text(encoding="utf-8"))
    cache = zarr.LRUStoreCache(
        zarr.DirectoryStore(str(mosaics / (group + ".zarr"))), max_size=384 * 1024**2
    )
    root = zarr.open_group(store=cache, mode="r")
    if not root.attrs.get("complete", False):
        raise ValueError("Incomplete training mosaic")
    origin = np.asarray(root.attrs["origin"])
    if [s.name for s in members] != [v["name"] for v in root.attrs["sources"]]:
        raise ValueError("Wrong mosaic or source set")
    for variant in ("extra", "strict"):
        (output / variant).mkdir(parents=True, exist_ok=True)
    rows = {}
    for s in members:
        loc = tuple(map(slice, s.origin - origin, s.end - origin))
        ct, y, fg, bg = [root[k][loc] for k in ("ct", "labels", "fg", "bg")]
        extra, clean, row = transfer(s.image, s.labels, ct, y, fg, bg, min_votes)
        info = poses[s.name]
        inv = Pose(tuple(info["axes"]), tuple(info["delta"])).inverse()
        for variant, result in [("extra", extra), ("strict", clean)]:
            native, _corner = inv.orient(result)
            dest = output / variant / (s.name + ".tif")
            if dest.exists():
                raise FileExistsError(dest)
            tmp = dest.with_suffix(".part")
            tifffile.imwrite(
                tmp,
                np.ascontiguousarray(native),
                photometric="minisblack",
                compression="deflate",
                metadata={"axes": "ZYX"},
            )
            tmp.replace(dest)
        rows[s.name] = row
        print(
            s.name,
            "added surface",
            row["added_surface"],
            "background",
            row["added_background"],
            flush=True,
        )
        del ct, y, fg, bg, extra, clean, native, result
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("images", "labels", "report", "mosaics", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument(
        "--min-votes",
        type=int,
        choices=(1, 2),
        default=1,
        help="Require this many agreeing sources per addition",
    )
    args = parser.parse_args()
    if args.output.resolve() in [args.labels.resolve(), args.images.resolve()]:
        parser.error("Choose a separate output directory")
    poses = json.loads((args.report / "poses.json").read_text(encoding="utf-8"))
    rows = {}
    for group in sorted({v["root"] for v in poses.values()}):
        rows.update(
            project(
                args.report,
                args.images,
                args.labels,
                args.mosaics,
                args.output,
                group,
                args.min_votes,
            )
        )
    totals = Counter()
    for row in rows.values():
        totals.update(row)
    result = {"crops": rows, "totals": dict(totals)}
    if args.min_votes > 1:
        result["min_votes"] = args.min_votes
    (args.output / "transfer.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["totals"], indent=2), flush=True)


if __name__ == "__main__":
    main()
