# Papyrus Overlap

**Build larger CT training volumes and recover missing recto labels from the Vesuvius Challenge surface data.** The software registers repeated tissue, combines observations on a common grid and exports training targets in Zarr or TIFF. It runs on CPU.

A training crop can cut through an intact sheet. Its neighbor can contain more of the same surface, sometimes with annotations that the first file lacks. In 892 public crops we found **90 verified overlaps linking 25 files**. Their registered volumes support **1,273 training windows of size 192³ that cannot fit inside any single source crop**, and 1,213 such windows at 256³.

![Training windows and added surface labels computed from the two reconstructed volumes](docs/coverage.svg)

## Choose what to use

| Goal | What to use | Start here |
|---|---|---|
| Train with context that crosses crop boundaries | Two Zarr v2 groups, [8,882 eligible windows](results/windows.csv) and a fold-aware Python dataset | [Build and load the mosaics](REPRODUCE.md#build-two-training-volumes-from-25-pairs) |
| Add labels to an existing TIFF pipeline | New masks in native coordinates. Originals stay unchanged. | [Export TIFFs](REPRODUCE.md#export-labels-to-existing-tiff-training-code) |
| Require at least two agreeing source files | Recover 484,137 additional surface labels across five crops | [Select the source count](REPRODUCE.md#choose-a-minimum-number-of-sources) |
| Compare labels with their source in three planes | Private offline viewers for transfers and disagreements | [View additions](REPRODUCE.md#check-new-surface-components-and-inspect-transfers) · [View disagreements](REPRODUCE.md#inspect-label-disagreements) |
| Split the original collection without separating known overlaps | A [five-fold table](results/folds.csv) for all 892 IDs and a checker for custom folds | [Check a split](REPRODUCE.md#check-a-proposed-split) |

## A first run

Read the [data terms and credits](DATA.md). From this directory in a Python 3.12 environment, run the following commands. They use the released [registrations](results/poses.json) and download only the 25 linked image and label pairs, about 0.87 GB. The fetcher verifies each file against the [manifest](results/files.csv). You can omit `--download` if the inputs are already present.

```sh
python -m pip install -r requirements.txt
python fetch.py --data data --linked-only --download
python -m papyrus_overlap.fuse --report results --images data/images --labels data/labels --output work/mosaics
```

Load a 192³ training pair that spans multiple crops.

```python
from papyrus_overlap.dataset import Windows

data = Windows(
    "work/mosaics",
    "results/windows.csv",
    "results/folds.csv",
    edge=192,
    include_folds=[0],
    spanning_only=True,
)
ct, labels = data[0]
print(len(data), ct.shape, (labels == 1).sum())
# 1199 (192, 192, 192) 323243
```

The axes are Z, Y, X. Labels use 0 for background, 1 for recto surface and 2 for unknown. **Exclude 2 from the loss.** Keep each registered group together in any training and validation split. The windows share tissue. There are only two nontrivial groups.

## What changed on real data?

- **Larger training regions.** The joined grids contain 541,491,200 distinct measured CT positions. Each source vote requires exact agreement with the local 7³ CT neighborhood. The consensus target gains 1,908,813 known positions on balance, while abstaining on enough conflicting or unsupported foreground to reduce the net surface count by 270,612. [Mosaic results](METHOD.md#2-build-a-larger-recto-target).
- **Additional labels in original crops.** The default `extra` export keeps all original known classes. It fills 1,187,459 previously unknown surface positions and 12,930,310 background positions across crop views. Repeated views count separately. No added foreground joined previously separate components under either of two connectivity conventions. [Transfer results](results/transfer.json) · [Connectivity checks](results/connectivity.json).
- **Agreement with hidden annotations.** Remove a known label, keep its CT and let the other files predict its class. Unanimous peers achieved pooled surface Dice 0.93836 on 138.5 million answered cases. Requiring two or more peers gave 0.97019 on 58.3 million cases. This measures agreement on selected existing annotations. Accuracy at previously unknown positions remains uncertain. [All rules and denominators](METHOD.md#6-how-many-peers-support-a-label).
- **Training results.** A small 3D segmentation experiment on 64 other crop IDs found weak transfer and no consistent benefit from the additional labels. The registered data provide extra context and supervision. Their effect on downstream reading remains open. [Paired experiment and limitations](EXPERIMENT.md).

## Keep repeated tissue together

At the same five-fold split size and seed, an individual-file assignment separates 66 verified pairs. Grouping first separates zero. The diagram shows every detected overlap. Undetected overlap is possible, especially under deformation or resampling.

![The same overlapping images assigned individually and by group](docs/overlap.svg)

## Reproduction and release

[Methods and measured results](METHOD.md) · [Complete reconstruction instructions](REPRODUCE.md) · [Data provenance and limitations](DATA.md) · [Tests](tests)

```sh
python -m unittest discover -s tests -v
node tests/viewer_test.cjs
```

Node.js is optional and exercises the two viewers on synthetic data. The Python tests run without downloading scans or installing PyTorch.

The [MIT license](LICENSE) covers the original software. All scans and annotations remain subject to [their own terms](https://dl.ash2txt.org/LICENSE.txt). This repository contains code, transformations, training indices and numerical results. Locally generated review pages contain scan excerpts. Keep them private.
