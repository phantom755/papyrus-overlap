"""Verify local TIFF files or fetch a specific snapshot from the public publisher."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/surfaces/kaggle/"
RESULTS = Path(__file__).resolve().parent / "results"


def read(file):
    with file.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def valid(path, entry):
    if not path.is_file() or path.stat().st_size != int(entry["bytes"]):
        return False
    with path.open("rb") as stream:
        h = hashlib.file_digest(stream, "sha256").hexdigest()
    return h == entry["sha256"]


def obtain(path, entry):
    """Never replace a pre-existing input if verification fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    url = BASE + entry["kind"] + "/" + entry["filename"]
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=path.parent) as directory:
                part = Path(directory) / "payload"
                with (
                    urllib.request.urlopen(url, timeout=120) as r,
                    part.open("wb") as f,
                ):
                    shutil.copyfileobj(r, f, 1024 * 1024)
                if not valid(part, entry):
                    raise ValueError(f"Unexpected file size or checksum at {url}")
                if path.exists():
                    raise FileExistsError(str(path))
                part.replace(path)
                return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** (1 + attempt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    subsets = parser.add_mutually_exclusive_group()
    subsets.add_argument(
        "--linked-only",
        action="store_true",
        help="Download or verify only the 25 previously identified crops",
    )
    subsets.add_argument(
        "--experiment",
        action="store_true",
        help="Include the 25 training and 64 evaluation crops used in the comparison",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing sources. Read the data terms first.",
    )
    args = parser.parse_args()
    entries = read(RESULTS / "files.csv")
    expected = 1784
    if args.linked_only or args.experiment:
        group = {k for r in read(RESULTS / "pairs.csv") for k in [r["a"], r["b"]]}
        expected = 50
        if args.experiment:
            more = (
                (RESULTS.parent / "experiments" / "validation.txt")
                .read_text(encoding="utf8")
                .splitlines()
            )
            if len(set(more)) != 64 or set(more) & group:
                raise ValueError("Invalid list of validation crops")
            group.update(more)
            expected = 178
        entries = [r for r in entries if Path(r["filename"]).stem in group]
    if len(entries) != expected:
        raise ValueError("Unexpected number of files in the audit manifest")
    print(
        len(entries),
        "files,",
        round(sum(int(r["bytes"]) for r in entries) / 1e9, 3),
        "GB in total",
        flush=True,
    )
    for i, entry in enumerate(entries, 1):
        kind, name = entry["kind"], entry["filename"]
        if kind not in {"images", "labels"} or not re.fullmatch(
            r"sample_[0-9]{5}\.tif", name
        ):
            raise ValueError("Unexpected path in manifest")
        path = args.data / kind / name
        if path.exists():
            if not valid(path, entry):
                raise ValueError(
                    f"Changed file at {path}. Use a separate directory for a fresh copy."
                )
        elif args.download:
            obtain(path, entry)
        else:
            raise FileNotFoundError(path)
        if i % 25 == 0 or i == len(entries):
            print("Verified", i, "of", len(entries), flush=True)


if __name__ == "__main__":
    main()
