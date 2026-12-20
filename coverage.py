"""Make the two coverage charts directly from released numerical summaries."""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
INK = "#163937"
GREEN = "#007561"
BLUE = "#5c737c"
MINT = "#c3e2d9"


def main():
    c = json.loads((HERE / "results/contexts.json").read_text())
    t = json.loads((HERE / "results/transfer.json").read_text())
    src = t["totals"]
    recto = src["added_surface"]
    surface_change = recto / src["initial_surface"]
    labels = [
        (k.split("_")[1], v["added_surface"], v["added_surface_multiple_votes"])
        for k, v in t["crops"].items()
        if v["added_surface"]
    ]
    labels.sort(key=lambda q: -q[1])
    g = [
        '<svg viewBox="0 0 1160 658" width="1160" height="658" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc">',
        '<title id="title">Where overlapping crops add training data</title>',
        '<desc id="desc">The left chart shows training windows in the two joined volumes. The right shows additional labeled surface positions in each original crop. A position can appear in multiple crops.</desc>',
        '<rect x="0" y="0" width="1160" height="658" rx="15" fill="#f4f6f1"/>',
        '<g font-family="Segoe UI,Arial,sans-serif">',
    ]

    def label(x, y, s, size=17, color=INK, wt=400, align="start"):
        g.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{wt}" text-anchor="{align}">{escape(str(s))}</text>'
        )

    def box(x, y, w, h, color):
        g.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>')

    label(42, 43, "PAPYRUS OVERLAP    /    SURFACE TRAINING DATA", 15, GREEN, 700)
    label(41, 90, "What can we learn by aligning 25 overlapping crops?", 36, INK, 650)
    label(
        42,
        126,
        "Two ways to use the same evidence on the public Vesuvius Challenge surface collection",
        20,
        BLUE,
    )
    box(42, 154, 1076, 1, "#cbd9ce")
    box(580, 185, 1, 357, "#cbd9ce")
    label(42, 202, "Larger fields of view", 26, INK, 650)
    label(42, 232, "Eligible windows inside the two merged Zarr volumes", 17, BLUE)
    label(615, 202, "More labeled surface", 26, INK, 650)
    label(615, 232, "New recto positions in six of the 25 source TIFFs", 17, BLUE)
    for x, s, color in [
        (43, "Spans crops", GREEN),
        (236, "Fits in one crop", MINT),
        (616, "Two or more votes", GREEN),
        (880, "One vote", MINT),
    ]:
        box(x, 260, 16, 16, color)
        label(x + 26, 274, s, 16)
    data = []
    for edge in [128, 192, 256]:
        values = [d[str(edge)]["consensus"] for d in c.values()]
        data.append(
            (
                edge,
                sum(x["all"] for x in values),
                sum(x["spans_sources"] for x in values),
            )
        )
    for j, (edge, total, spanning) in enumerate(data):
        y = 306 + 82 * j
        scale = 365 / max(t[1] for t in data)
        label(43, y + 21, str(edge) + "³", 20, INK, 650)
        box(117, y, total * scale, 26, MINT)
        box(117, y, spanning * scale, 26, GREEN)
        label(546, y + 20, f"{total:,}", 17, INK, 600, "end")
        label(
            117, y + 48, f"{spanning:,} span crops ({spanning / total:.0%})", 16, BLUE
        )
    for j, (index, n, multiple) in enumerate(labels):
        y = 303 + 39 * j
        scale = 319 / max(x[1] for x in labels)
        label(615, y + 16, index, 17, INK, 550)
        box(691, y, n * scale, 19, MINT)
        box(691, y, multiple * scale, 19, GREEN)
        label(1117, y + 16, f"{n:,}", 17, INK, 600, "end")
    box(42, 550, 1076, 1, "#cbd9ce")
    label(42, 586, "Every window has complete CT coverage.", 18, INK, 600)
    label(42, 615, "At least 25% of voxels have a label and 1% mark recto.", 16, BLUE)
    label(
        615,
        586,
        f"{recto:,} added surface positions (+{surface_change:.2%})",
        18,
        INK,
        600,
    )
    label(
        615,
        615,
        "Repeated views count separately. All known labels stay fixed.",
        16,
        BLUE,
    )
    g.append("</g></svg>")
    (HERE / "docs/coverage.svg").write_text("\n".join(g) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
