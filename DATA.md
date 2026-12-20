# Data, provenance and limits

The [Vesuvius Challenge surface labels](https://scrollprize.org/data/datasets/surface-labels-README.md) include cropped pairs of 3D X-ray CT and recto surface annotations. This project uses the `surfaces/kaggle` subset of the [publisher's public bucket](https://huggingface.co/buckets/scrollprize/datasets/tree/surfaces/kaggle). Read the [data terms](https://dl.ash2txt.org/LICENSE.txt) before downloading or using these materials. The [dataset listing](https://scrollprize.org/data_datasets) explains how the resources relate to the challenge.

The [manifest](results/files.csv) pins the bytes and SHA-256 of 892 CT images and 892 labels. Names such as `sample_00826` refer to the publisher's sample IDs. Gaps in numbering are intentional. The manifest was built from the files on which these results were measured. The download command stops on missing or changed files. It will not replace a different local version of a file.

## How to credit the data

Data used in the preparation of this article were obtained from the EduceLab-Scrolls dataset.

- Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). arXiv.
- Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. [Vesuvius Challenge - CT Scans of Herculaneum Papyri](https://scrollprize.org/data). Vesuvius Challenge.

## Release scope

The [MIT license](LICENSE) covers the original implementation. The repository provides code, relative coordinate transforms, fold assignments, numerical summaries and instructions for reconstructing training targets at the user's site. It contains no scan pixels, source annotations, merged CT volumes or corrected TIFFs. The local review page embeds excerpts of the original data. Keep that page, training outputs and regenerated data under their upstream terms.

The group roots identify relative coordinate systems. This work does not establish scroll identities, global coordinates, physical scale, or which crop was annotated first. Different identifiers or groups can still describe tissue on the same scroll. In particular these groups cannot by themselves establish eligibility for a contest that excludes certain physical regions from training. The data products in this project are for surface research. No ink model uses this project's experimental weights.

The earlier [Papyrus Gap Repair](https://github.com/phantom755/papyrus-gap-repair) project uses local geometry and CT evidence to propose edits at small holes within a crop. The present project uses correspondences between separate images. Its training targets come from aligned existing annotations. No gap repair, interpolated surface, or human review decision determines a transferred class.

This is an individual contribution developed with OpenAI Codex at the submitter's request. Codex designed and implemented the software, ran the experiments and drafted the documentation. The source images and original annotations belong to their respective contributors. No new expert verdict or transcription is claimed.
