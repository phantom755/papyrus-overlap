# Reproduce the training data

Run from the repository root with Python 3.12 and a writable work directory. The reconstruction, TIFF export, label check and window reader all run on CPU. The optional small segmentation experiment also uses PyTorch. See [data and rights](DATA.md) before obtaining files. The license on the software does not cover the scans.

```sh
python -m venv .venv
```

On Windows activate with `.venv\Scripts\Activate.ps1`. On Linux or macOS use `source .venv/bin/activate`. Then run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For exact versions of the direct dependencies used on Windows, see [constraints.txt](constraints.txt). Use `python -m pip install -r requirements.txt -c constraints.txt` in place of the install command above.

The optional `node tests/viewer_test.cjs` exercises the review controls on synthetic data without a browser. `python coverage.py` and `python plot.py` regenerate both SVG figures from public aggregate tables.

## Build two training volumes from 25 pairs

The fastest reconstruction uses the 25 already registered crops and the [published transforms](results/poses.json). Source images and labels total about 866 MB. Allow room for additional Zarr arrays, output TIFFs and intermediate reports. Use a fresh output directory for each build. If you already have both directories, omit `--download` to verify only.

```sh
python fetch.py --data data --linked-only --download
python -m papyrus_overlap.fuse --report results --images data/images --labels data/labels --output work/mosaics
python -m papyrus_overlap.context work/mosaics/sample_00826.zarr work/mosaics/sample_00848.zarr --windows work/windows.csv --output work/contexts.json
```

The build uses the SHA-256 table to check the selected sources. The two `.json` files beside the new groups should reproduce [fusion_00826.json](results/fusion_00826.json) and [fusion_00848.json](results/fusion_00848.json). The last command should match [contexts.json](results/contexts.json). Compare parsed JSON if line endings differ across systems. To build only one group, add `--group sample_00848` to the fusion command and pass only that group's Zarr path to the context command. Full transfer below requires both.

### Inspect a group

```python
import zarr

g = zarr.open_group("work/mosaics/sample_00826.zarr", mode="r")
assert g.attrs["complete"]
print(g.attrs["origin"], g["ct"].shape)
print(g.attrs["sources"][0])
print(g.attrs["summary"]["totals"])
```

These are **Zarr v2 groups** with Z, Y, X arrays and a common grid. All arrays are `uint8`. The groups have shapes `(768, 1216, 1216)` and `(544, 544, 320)`. The default storage chunk is 128³. Index 0, 0, 0 maps to the root-frame position `attrs["origin"]`. To convert a position in `windows.csv` to the root frame, add that origin. Source boxes in `attrs["sources"]` are already array-relative with exclusive upper corners.

| Array | Meaning |
|---|---|
| `ct` | Intensity from the deepest available crop at each position. Use `owner` to check coverage. |
| `labels` | Conservative consensus. Class 0 means background, 1 means recto and 2 means unknown. |
| `central` | Unchanged mask from the source chosen for `ct`. |
| `owner` | One-based index into `attrs["sources"]`. Zero means missing CT. |
| `fg`, `bg` | Numbers of locally verified foreground and background votes. |

Never interpret unobserved CT as measured air or treat class 2 as background. Read only groups marked complete. Inspect differences between `central` and `labels` when assessing abstentions.

### Use a fixed split in training

```python
from papyrus_overlap.dataset import Windows


def windows(folds):
    return Windows(
        "work/mosaics",
        "work/windows.csv",
        "results/folds.csv",
        edge=192,
        include_folds=folds,
        spanning_only=True,
    )


train = windows([0])
validation = windows([1])
assert (len(train), len(validation)) == (1199, 74)
ct, y = train[0]
print(ct.shape, (y != 2).sum(), (y == 1).sum())
```

The first window has 2,189,051 known positions and 323,243 foreground positions. This example separates the two recovered groups. Only the two linked groups produce mosaics, so this example demonstrates the reader on a limited sample. For broader work, include other training or evaluation crops according to the same `fold` column. Folds 2–4 contain only singleton crops. A group may occur on just one side of the split even if using both original and merged data.

Pass the dataset directly to a PyTorch `DataLoader`. Each item is a pair of 3D arrays. For a network expecting a batch of single-channel images and emitting two logits per position, the essential operations are

```python
import torch

loader = torch.utils.data.DataLoader(train, batch_size=1, shuffle=True, num_workers=0)
ct, y = next(iter(loader))
input_batch = ct[:, None].float() / 255
target = y.long()
criterion = torch.nn.CrossEntropyLoss(ignore_index=2)
# loss = criterion(model(input_batch), target)
```

The loader refuses a fold table that separates members of a mosaic. It checks CT coverage and target counts as it reads. Use `spanning_only=False` for every eligible window of that size. Start with `num_workers=0` when using a hard disk. Overlapping crops create highly correlated examples. Consider sampling groups before windows.

## Export labels to existing TIFF training code

```sh
python -m papyrus_overlap.transfer --report results --images data/images --labels data/labels --mosaics work/mosaics --output work/transfer
```

The command writes 25 matched, compressed TIFFs under each of `work/transfer/extra` and `work/transfer/strict`. It also produces `transfer.json`, which should match [the measured result](results/transfer.json). The base labels remain in place. To load any of the 892 original IDs in a full collection, use the override if present and fall back to the original mask otherwise.

```python
from pathlib import Path
import tifffile


def load_pair(sample, variant="extra"):
    file = sample + ".tif"
    target = Path("work/transfer") / variant / file
    if not target.exists():
        target = Path("data/labels") / file
    return tifffile.imread(Path("data/images") / file), tifffile.imread(target)
```

Keep the provided groups together, including when reading only original-sized volumes. An augmented mask can incorporate supervision from another member of the same group.

## Reconstruct the registrations from scratch

If `data` contains exactly the 25 linked pairs, the following small run reproduces the 90 verified pairs and both groups of poses without passing the precomputed registration. It gives different split statistics from the full collection. There are only two connected groups in this subset.

```sh
python -m papyrus_overlap --images data/images --labels data/labels --work work/subset --folds 2
```

To repeat the **full search**, download or verify the 1,784 files in the manifest (about 45.32 GB). The fetcher reuses matching existing files. Keep the source folders free of unrelated TIFFs. Registration examines all TIFFs in each folder. Use a separate directory if inputs change.

```sh
python fetch.py --data data --download
python -m papyrus_overlap --images data/images --labels data/labels --work work/all --workers 2 --folds 5 --seed 42
python -m papyrus_overlap.splits --report work/all/report --trials 1000
```

Compare `pairs.csv`, `poses.json`, `summary.json` and `folds.csv` in `work/all/report` with [results](results). The split simulation prints [random-splits.json](results/random-splits.json). The image index is cached in the work directory. Incomplete scans can be restarted with the same inputs. If `report/summary.json` already exists, choose a new directory. On custom data the detector can run without `--labels`, but the fusion, projection, and review commands need labels and their verified digests. Pass the locally generated report in place of `results` for new files.

### Check a proposed split

No CT download is needed for this check. Provide one `sample,fold` row per source ID. A training or validation label is a valid fold identifier.

```sh
python -m papyrus_overlap.splits --report results --split results/folds.csv --fail-if-shared
python -m papyrus_overlap.splits --report results --split results/folds.csv --column individual_fold
```

The first command should succeed with zero crossing pairs. The second shows all 66 crossing links in the individual-crop baseline. With `--fail-if-shared` it would return exit status 1.

### Inspect label disagreements

Generate a standalone private review from either completed search. This command assumes the 25-pair run was made.

```sh
python -m papyrus_overlap.review --report work/subset/report --images data/images --labels data/labels --output work/review.html
```

Open the resulting HTML locally. The page embeds cropped CT and labels. It operates offline, includes source coordinates and keeps annotations unchanged. Keep it private. The distributed `viewer.html` is a template without any scans. The shipped aggregate tables alone omit the review voxels, so this step needs a local registration run.

### Check new surface components and inspect transfers

Run these commands with the original labels and the output of the TIFF export above. The component check uses the 25 registered IDs and the released digest table.

```sh
python -m papyrus_overlap.connectivity --labels data/labels --extra work/transfer/extra --output work/guarded
python -m papyrus_overlap.examples --report results --images data/images --labels data/labels --extra work/transfer/extra --output work/transfers.html
```

The first command writes new TIFFs and [a connectivity report](results/connectivity.json). If the added foreground joins two or more formerly separate foreground components, all new foreground in that joined component reverts to unknown. This check considers both face neighbors and all 26 neighbors. It does not catch every possible surface defect.

The second command gives a **private local gallery**. The left, middle and right panels show the original mask, augmented mask and a source of the central label. Select a crop and use the plane control, slider or arrow keys. Click a panel to move all three cursors. Turn on `Review points` to isolate new foreground in the middle. Turn `Overlay` to zero to compare CT. The gallery centers on the added surface voxel closest to the coordinate-wise median of additions in each crop. All six centers must have a matching source that marks surface and agrees on every CT byte in the central 7³. The rest of a panel may draw labels from other contributors.

### Choose a minimum number of sources

```sh
python -m papyrus_overlap.peers work/mosaics/sample_00826.zarr work/mosaics/sample_00848.zarr --check-transfer work/transfer/transfer.json --output work/peers.json
python -m papyrus_overlap.transfer --report results --images data/images --labels data/labels --mosaics work/mosaics --output work/corroborated --min-votes 2
```

The first command cross-checks the default transfer counts using only mosaic vote counts and CT intensities. It will fail on a mismatch. The second command requires two or more agreeing observations before filling an unknown. Use `work/corroborated/extra` to retain every original known label, or `work/corroborated/strict` if you also want the abstentions on disagreements. When checking reconstruction on known labels, both of those votes must come from other files. Check [the tradeoff between agreement and coverage](METHOD.md#6-how-many-peers-support-a-label) before choosing a variant.
