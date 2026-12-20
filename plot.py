"""Rebuild the public figure from the two tables. No CT data are needed."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / "results" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    pairs = read("pairs.csv")
    folds = {r["sample"]: r for r in read("folds.csv")}
    names = sorted({k for r in pairs for k in (r["a"], r["b"])})
    n = len(names)
    step = 16
    steel = "#203938"
    teal = "#047867"
    red = "#ca4d25"
    page = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 700" width="1100" height="700" role="img" aria-labelledby="title desc">',
        '<title id="title">Shared CT tissue across five folds</title>',
        '<desc id="desc">The same pairs are compared under individual and grouped assignments. Each matrix is symmetric. Orange squares mean an overlap crosses folds. Green dots stay within the same fold.</desc>',
        '<rect width="1100" height="700" rx="15" fill="#f5f6f1"/>',
        '<g font-family="Segoe UI,Arial,sans-serif">',
    ]

    def label(x, y, s, size=17, bold=400, color=steel, align="start"):
        page.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{color}" text-anchor="{align}">{escape(str(s))}</text>'
        )

    label(47, 43, "PAPYRUS OVERLAP    /    VESUVIUS SURFACE LABELS", 15, 700, teal)
    label(46, 86, "How often does the same tissue cross folds?", 34, 650)
    label(
        47,
        118,
        f"Five balanced folds  ·  Seed 42  ·  {len(folds)} crops  ·  {len(pairs)} verified pairs involving {n} crops",
        18,
    )
    for k, (column, title) in enumerate(
        [("individual_fold", "Individual crops"), ("fold", "Grouped crops")]
    ):
        x0 = 100 + 536 * k
        y0 = 204
        count = sum(folds[r["a"]][column] != folds[r["b"]][column] for r in pairs)
        label(x0, 166, title, 21, 650)
        label(
            x0 + step * n,
            166,
            f"{count} crossing",
            21,
            700,
            red if count else teal,
            "end",
        )
        for i, name in enumerate(names):
            if i % 5 == 0 or i == n - 1:
                short = int(name.split("_")[-1])
                label(x0 - 12, y0 + step * i + 13, short, 13, 500, steel, "end")
                label(x0 + step * i + 8, y0 - 10, short, 13, 500, steel, "middle")
            for j in range(n):
                x = x0 + i * step
                y = y0 + j * step
                shade = "#c2cdc7" if i == j else "#e4e9e5"
                page.append(
                    f'<rect x="{x}" y="{y}" width="15" height="15" fill="{shade}"/>'
                )
        for r in pairs:
            a, b = r["a"], r["b"]
            for i, j in (
                (names.index(a), names.index(b)),
                (names.index(b), names.index(a)),
            ):
                x = x0 + i * step
                y = y0 + j * step
                if folds[a][column] != folds[b][column]:
                    page.append(
                        f'<rect x="{x + 1}" y="{y + 1}" width="13" height="13" rx="1" fill="{red}"/>'
                    )
                else:
                    page.append(
                        f'<circle cx="{x + 7.5}" cy="{y + 7.5}" r="5.8" fill="{teal}"/>'
                    )
    page.extend(
        [
            f'<rect x="49" y="631" width="14" height="14" fill="{red}"/>',
            f'<circle cx="274" cy="638" r="7" fill="{teal}"/>',
        ]
    )
    label(74, 644, "Different folds", 17, 650)
    label(291, 644, "Same fold", 17, 650)
    label(
        47,
        676,
        "Rows and columns follow the 25 linked sample IDs. Each pair appears twice and is counted once.",
        16,
    )
    page.append("</g></svg>")
    (HERE / "docs" / "overlap.svg").write_text("\n".join(page), encoding="utf-8")


if __name__ == "__main__":
    main()
