# Methods and evidence

## Can two crops teach each other?

One labeled CT crop may end before the surface does. If the same tissue appears in another file, a layer recorded as unknown in the first may be annotated in the second. We look for exact agreement in the **CT** before we compare or transfer labels. Surface masks never participate in image matching. No tissue, missing CT or ink is synthesized.

An unknown target has value 2. Background is 0 and the recto surface is 1. A positive vote means one file marked that position as surface. Several files can repeat an annotator's work. Vote counts describe the number of contributing files, without implying independent human judgments.

## 1. Find and register the shared tissue

- [Indexing](papyrus_overlap/index.py) uses deterministic intensity tests on the center and its six axis neighbors at distances one and two. The selection is unchanged by any of 48 signed permutations of the three axes. This permits sparse matching even when two crop origins fall on different grids.
- Each selected position needs a local orientation. Read the three bytes along each of the six rays through the center. The lexicographically larger direction sets the sign of each axis. Sort those three preferred ray values to order the axes. Discard ties. Map the 7 × 7 × 7 neighborhood into that frame. Keep it only when its intensity range is at least 28. Index its bytes with a 64-bit BLAKE2b digest.
- [Registration](papyrus_overlap/registration.py) ignores digests occurring more than eight times across the index. Within a crop the digest must occur once to take part. A matching pair of oriented anchors votes for a signed permutation and integer translation. At least eight votes must agree. A hash hit alone cannot accept a pair.
- [Verification](papyrus_overlap/audit.py) compares every byte in the predicted intersection. At least 70% of all voxels must match, with at least 4,096 sites having a complete, byte-identical 7³ neighborhood with intensity range ≥28. Each connected component uses a common local coordinate system. Inconsistent transform cycles stop the build.

In [pairs.csv](results/pairs.csv), a pose maps B into A. In [poses.json](results/poses.json), it maps each file into the root frame. Coordinates use array order Z, Y, X. `axes[j]` gives the signed, one-based destination axis for increasing source axis `j`. Apply the permutation and add `delta`. With identity axes, `p_root = p_source + delta`. On this collection, all 90 accepted transforms were translations. The tests additionally cover flips and axis swaps.

The full search indexed 6,100,564 anchors across 892 images and confirmed 90 pairs involving 25 crops. The two nontrivial components contain 22 and 3 files. Only 9 intersections are identical in their entirety. All 90 pass the rich neighborhood test. [Summary](results/summary.json) and [per-pair evidence](results/pairs.csv).

This procedure can miss overlap when a region is tiny, textureless, warped, resampled or intensity-normalized independently. Lack of a detected link cannot prove that two samples belong to different scrolls.

## 2. Build a larger recto target

[Volume fusion](papyrus_overlap/fusion.py) maps each crop into its group's coordinate system without interpolation. The output grid covers their bounding box. A missing CT position has owner 0. At a covered position, pick the crop with the greatest minimum distance from a face. Ties go to the first sample ID in sorted order. Copy its CT byte and record its original class in `central`.

At each position, check every possible contributor against the assembled CT. Its own 7³ neighborhood must lie completely in that file and match the corresponding CT bytes in the mosaic. A three-voxel halo makes the result independent of internal output tile boundaries. A known class is a vote. Unknown labels never vote. The 28-unit texture requirement applies to registration and transfer to original files. The mosaic itself requires exact CT agreement, including in smooth regions.

Use a known class only if at least one vote is present, every known vote agrees, and the result is compatible with the central label. Otherwise abstain. A known central class can become unknown when evidence is insufficient or contradictory. Neither class can flip to the other.

| Distinct positions in the two mosaic grids | Count |
|---|---:|
| Observed CT | 541,491,200 |
| Known in the central crop | 135,582,039 |
| Newly supported surface | 530,101 |
| Newly supported background | 4,411,016 |
| Previously labeled surface now unknown | 800,713 |
| Previously labeled background now unknown | 2,231,591 |
| Known after agreement checks | 137,490,852 |
| Net change in known positions | +1,908,813 |
| Net change in surface positions | −270,612 |
| Direct changes between foreground and background | 0 |

The conservative mosaic gives up some labeled surface. For a training run that needs all existing labels, use the `extra` targets below. See the two build records for [group 826](results/fusion_00826.json) and [group 848](results/fusion_00848.json).

On a grid of starting positions every 32 voxels, require full CT coverage, at least 25% known labels and at least 1% surface. A window spans sources when **no single original crop contains its entire box**. The [counter](papyrus_overlap/context.py) uses block sums and tests containment against every source, including those contributing relatively few labels.

| Side | Full CT coverage | Eligible using central | Eligible using consensus | Consensus spanning sources |
|---:|---:|---:|---:|---:|
| 128 | 8,575 | 4,063 | 4,126 | 0 |
| 192 | 4,695 | 3,052 | 3,108 | 1,273 |
| 256 | 2,007 | 1,587 | 1,648 | 1,213 |

These [overlapping windows](results/contexts.json) give a model choices of spatial context. They share observations. Keep a whole component together when splitting data.

## 3. Transfer known labels back to the original files

[Transfer](papyrus_overlap/transfer.py) inspects each original crop in the shared frame. Require an exact 7³ local match with the mosaic and a CT range of at least 28. For `extra`, copy a known consensus class only into a previously unknown position. For `strict`, also mask a known class when the neighborhood passes the same checks but there are votes on both sides. Transform back to native Z, Y, X order, writing new TIFFs under separate directories.

| Count across source files | Original | Added by extra | Total with extra |
|---|---:|---:|---:|
| Surface | 33,392,850 | 1,187,459 | 34,580,309 |
| Background | 197,195,082 | 12,930,310 | 210,125,392 |
| All known | 230,587,932 | 14,117,769 | 244,705,701 |

Twenty crops gain some labels and six gain foreground. Of the added surface positions, 484,137 have at least two contributing labels. The optional strict mode abstains at 4,674,688 formerly known positions. These totals count separate views of the same physical region separately. Adding them to the mosaic totals would double-count evidence. [Per-file results](results/transfer.json).

### Hide a known annotation and reconstruct it from its peers

At every eligible known position, subtract the file's own vote from the foreground or background count **before** determining the candidate class. Keep CT registration fixed. Ignore the fused target, which could contain the held label. Exclude positions with no peer vote. If peers disagree, abstain.

Of 140,616,808 comparable positions, 138,524,628 have a unanimous peer answer (98.51%). Those accepted cases represent 60.07% of known labels across the 25 crops.

| Peer answer | Held surface | Held background |
|---|---:|---:|
| Surface | 19,657,905 | 1,278,003 |
| Background | 1,304,505 | 116,284,215 |

Pooled surface Dice is **0.93836**, precision 0.93896 and recall 0.93777 on answered positions. Median per-crop Dice is 0.94289, ranging from 0.88307 to 1.00000 after rounding. This measures repeatability of existing annotations. Newly filled positions can differ systematically from the positions that were already labeled. The check does not establish their true error rate.

## 4. Keep overlapping tissue out of different folds

Use connected components as indivisible groups. [Assignment](papyrus_overlap/folds.py) orders groups by decreasing size, with seeded shuffling of ties. Each goes to a currently smallest fold. Unmatched files are singletons. With five folds and seed 42, the resulting sizes are 179, 179, 178, 178 and 178.

In the same procedure with individual files as units, 66 of the 90 pairs cross folds. In the grouped split none do. Across [1,000 seeds](results/random-splits.json), the individual approach sends a median of 73 pairs across folds, with a range of 52 to 81. These results measure repeated tissue across a split. They do not quantify bias in any published model.

![Verified shared crops in individual and grouped folds](docs/overlap.svg)

### Local review

Among matched, textured neighborhoods, both masks have a known class at 126,750,941 pair positions. The class differs at 3,341,978. Most changes are near another positive voxel. Require no matching foreground within Chebyshev distance two and a fully known 5³ label neighborhood in each view. This leaves 215 pair observations, representing 134 distinct positions grouped into 22 regions by 26-connectivity. The largest has 104 positions. The [private viewer](REPRODUCE.md#inspect-label-disagreements) puts the registered CT and labels side by side. These cases warrant inspection. Neither annotation is presumed wrong.

## 5. Check whether transfers connect separate components

An accidental connection between neighboring layers could make a training mask misleading. The [connectivity check](papyrus_overlap/connectivity.py) maps every original foreground component to its containing component after transfer. It flags any resulting component with two or more such predecessors. It also counts how much of the extra surface lies beyond the original labeled region.

| Foreground connectivity across six changed crops | Before | After | New components separate from old ones | Merges |
|---|---:|---:|---:|---:|
| Face neighbors | 25 | 54 | 29 | 0 |
| Face, edge or corner neighbors | 24 | 42 | 18 | 0 |

For these data the guard withheld zero additions. Of the 1,187,459 new foreground positions, 826,205 (69.6%) were more than eight voxels from **any** known label in their own source crop. For distance to an original **surface** voxel, the count was 977,329 (82.3%). Distance here is the largest absolute coordinate difference to the nearest marked voxel. [Results by crop](results/connectivity.json) include thresholds from 1 to 64 voxels.

These checks establish a change in labeled extent without joining previously separate foreground components. They cannot certify anatomical sheet identity, rule out one annotation spanning multiple layers, or validate all new background labels. The [transfer gallery](REPRODUCE.md#check-new-surface-components-and-inspect-transfers) allows direct inspection on real data.

## 6. How many peers support a label?

A single verified contributor suffices in the default export. A second pass through the mosaics provides a separate [implementation of the annotation check](papyrus_overlap/peers.py). Each grid location has `f` foreground observations and `b` background observations whose local CT matches. Count `f` held positives with peers `(f−1, b)` and `b` held negatives with peers `(f, b−1)`. Exclude neighborhoods with range below 28 and locations with fewer than two votes. This histogram-based computation recovers every confusion count of the original crop-by-crop check exactly.

| Rule for answering after hiding one known label | Answered | Surface Dice | Disagreement among answers |
|---|---:|---:|---:|
| Uniformly sampled peer | 140,616,808 | 0.91656 | 2.61% |
| Majority, abstain on ties | 139,654,919 | 0.92395 | 2.34% |
| Unanimous, one or more | 138,524,628 | 0.93836 | 1.86% |
| Unanimous, at least two | 58,291,852 | 0.97019 | 0.86% |

The uniform baseline uses the exact expected confusion counts from the foreground fraction, so it has no sampling noise. The 80,232,776 cases with exactly one peer had Dice 0.91720. In the 2,092,180 cases where peers disagreed, a uniformly sampled peer disagreed with the hidden file 51.86% of the time.

This is a **coverage and agreement tradeoff**. Selection changes which locations are answered. A unanimous decision and a random peer always agree on the same unanimous subset. Requiring multiple contributors also selects areas with more overlapping annotations. The improvement between rows cannot be read as an accuracy gain on a fixed set. The 140.6 million cases come from 57,015,030 distinct textured positions in the two groups. [Full counts by rule and group](results/peers.json) include the underlying histogram as rows of `[foreground votes, background votes, distinct positions]`.

The [two-source export](results/corroborated.json) adds 484,137 surface positions in five source views and 2,841,303 background positions across the collection of 25. Its crop-by-crop recovery check reproduced all four confusion counts of the corresponding histogram calculation.
