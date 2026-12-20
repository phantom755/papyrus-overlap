# Does additional supervision help a small segmenter?

**The three runs show no consistent improvement.** The same small model learned from original and augmented masks. All variants transferred poorly to other crops. This limits what can be concluded from the increase in labeled extent. The experiment tests the exported TIFF masks on identical input boxes. It does not test the potential value of the larger 192³ and 256³ mosaic windows.

## Matched comparison

Training used the 25 linked crops. Evaluation used [64 other IDs](experiments/validation.txt) from the public collection. The pool excludes 227 IDs allocated to a separate local study of patch alignment, including all 25 training IDs. From the remaining 665 IDs, sorted by sample name, Python's Random(512029).sample selected 64 without replacement. The [sampling record](experiments/sampling.json) and [replay](experiments/subset.py) reproduce that list. No verified image link crosses the boundary. The registration procedure cannot exclude all shared tissue or identify distinct scrolls.

- [Preparation](experiments/prepare.py) samples 64 boxes per training crop and eight per evaluation crop, each 64³. All require at least 512 positive voxels and at least 10% of the box labeled in the original mask. The same inputs and locations are used across treatments. Of the 1,600 training boxes, 192 target added surface in six crops to expose the model to the changes. The other 1,408 use uniform start coordinates subject to the same label requirements. Evaluation uses 512 original-mask boxes with no targeting.
- [The network](experiments/network.py) has two downsampling steps, skip connections, group normalization and a single output logit. It standardizes CT per box. Loss combines masked binary cross-entropy and soft Dice, restricting supervision to the central 56³. The batch size is four.
- [Training](experiments/train.py) uses AdamW, a one-cycle schedule, random axis permutations and flips. Each run had 1,600 updates. Initialization and input sampling are paired across the three treatments at each seed. Initial parameter digests match within each seed. Results are for the final checkpoint with a fixed logit threshold of zero. The original mask supplies all evaluation labels. Unknown voxels are ignored.
- `original` uses unchanged labels. `extra` fills previously unknown positions. `strict` also masks conflicting known positions. The separately released `--min-votes 2` export was added after these runs and has no training result here.

### Surface Dice on the 64 evaluation crops

Each source crop contributes one Dice score from the combined counts of its eight boxes. The primary endpoint averages those scores equally. Boxes can overlap. No threshold was selected on the evaluation data.

| Seed | Original | Extra | Strict |
|---:|---:|---:|---:|
| 441 | 0.04628 | 0.03433 | 0.02707 |
| 1163 | 0.07904 | 0.09435 | 0.08307 |
| 7081 | 0.04193 | 0.03535 | 0.03312 |
| Mean across crops and seeds | **0.05575** | 0.05468 | 0.04776 |
| Pooled counts per seed, then mean | **0.05663** | 0.05567 | 0.04875 |

For `extra`, mean Dice changed by −0.00107. After averaging across seeds, 31 source crops improved and 33 worsened. A percentile interval from resampling the 64 paired crop differences was [−0.00352, +0.00134]. For `strict` the mean change was −0.00799, with 14 improved and 50 worse, and interval [−0.01065, −0.00541]. The calculation takes 10,000 draws with seed 918105 and keeps seeds together within a crop. These are descriptive 95% intervals conditional on these three trained starts. They omit training uncertainty, unidentified tissue overlap and other sources of dependence.

[Per-crop counts and run metadata](results/trial) · [Paired analysis](results/comparison.json) · [Analysis code](experiments/compare.py)

### Threshold-free follow-up

After observing low recall, we evaluated [score ranking](experiments/ranking.py) for every saved network in float32 on CPU. The secondary analysis groups logits into 4,096 equal bins between −16 and +16, clipping at either end. Equal bins receive half credit in ROC AUC and a common threshold in average precision. Metrics are averaged across the same crops and seeds.

| Metric | Original | Extra | Strict |
|---|---:|---:|---:|
| ROC AUC | 0.68633 | 0.68705 | 0.68582 |
| Average precision | 0.20034 | 0.20055 | 0.19984 |
| Mean labeled foreground fraction | 0.11813 | 0.11813 | 0.11813 |

The network provided some ranking signal despite missing most surface voxels at the fixed threshold. The label variants were very close on these metrics. See [all nine ranking reports](results/ranking).

### Sensitivity to earlier use of these crops

Thirteen of the 64 evaluation IDs also occur in the [published Papyrus Gap Repair manifest](https://github.com/phantom755/papyrus-gap-repair/blob/cb8a6f29eef74330b3d6db1bdce94914f0ab1da4/benchmarks/reference/files.csv). That separate project did not train any of the networks used here. To check whether those IDs affect the conclusion, we repeated the analysis after excluding them. On the other 51 IDs, mean Dice was 0.05818 for original, 0.05733 for extra and 0.04997 for strict. Extra improved 24 and worsened 27. This is an additional analysis of the existing runs, with no new training or threshold selection. The conclusion was unchanged. [Subset results and full ranking means](results/subset.json).

## Limits

The training crops come from only two detected groups. In the evaluated central boxes, foreground accounts for 15.69% of originally known training positions versus 11.20% on evaluation when pooling counts. Background CT has mean intensity 101.2 in training and 81.9 in evaluation. Those differences and the small patch size could matter. This experiment cannot assign cause. These small networks are measurement tools. The data builder, registration and label transfer use none of their weights.

## Reproduce

To rerun just the paired analysis from the released counts, use the project environment and a new output name.

```sh
python experiments/compare.py --data results/trial --output comparison-local.json
python experiments/subset.py --output subset-local.json
```

To include the training, install the [base requirements](requirements.txt) and a PyTorch build for your hardware. The recorded runs used PyTorch 2.9.1 with ROCm 7.2.1 on an AMD Radeon RX 7900 XTX. The PyTorch device name is `cuda` on that build. Use `--device cpu` on the training command to run without GPU acceleration. Mixed precision and hardware differences can change results. The additional usage instructions and data requirements appear in [REPRODUCE.md](REPRODUCE.md) and [DATA.md](DATA.md).

```sh
python fetch.py --data data --experiment --download
python -m papyrus_overlap.fuse --report results --images data/images --labels data/labels --output work/mosaics
python -m papyrus_overlap.transfer --report results --images data/images --labels data/labels --mosaics work/mosaics --output work/transfer
python experiments/prepare.py --data data --transfer work/transfer --out work/trial
python experiments/train.py --data work/trial
python experiments/compare.py --data work/trial --output work/comparison.json
python experiments/ranking.py --data work/trial --output work/ranking
```

The experiment download comprises 178 files (4.26 GB). If the default mosaics and transfers already exist, skip those two build commands. The training command saves checkpoints locally. It reuses existing result files with the same variant, seed and step count. Use a fresh work directory for a changed setup.
