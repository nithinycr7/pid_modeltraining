"""Run structural exploration over the full P&ID corpus.

Outputs (written to ``data/exploration/``):
    - sheet_stats.csv     : one row per drawing
    - text_corpus.csv     : every text string, with sheet + classification
    - text_summary.csv    : counts per category across the corpus
    - tag_examples.txt    : sample matches for each tag pattern
    - colors.csv          : stroke/fill colours seen across the corpus
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

# Allow running as a script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from svg_utils import (  # noqa: E402
    EQUIPMENT_RE,
    INSTRUMENT_RE,
    LINE_SIZE_RE,
    classify_text,
    iter_svgs,
    parse_sheet,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--svg-root",
        type=Path,
        default=Path("PDAPO_SPID"),
        help="Directory containing the extracted SVGs (recursively).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/exploration"),
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optionally limit the number of SVGs processed (for quick runs).",
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    svgs = list(iter_svgs(args.svg_root))
    if args.limit:
        svgs = svgs[: args.limit]
    print(f"Found {len(svgs)} SVG files under {args.svg_root}")

    sheet_rows: list[dict] = []
    text_rows: list[dict] = []
    category_counter: Counter[str] = Counter()
    stroke_color_counter: Counter[str] = Counter()
    fill_color_counter: Counter[str] = Counter()

    for i, svg_path in enumerate(svgs, 1):
        try:
            summary = parse_sheet(svg_path)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] failed to parse {svg_path}: {exc}")
            continue

        rel = svg_path.relative_to(args.svg_root)
        sheet_rows.append(
            {
                "sheet": str(rel),
                "width": summary.width,
                "height": summary.height,
                "n_paths": summary.n_paths,
                "n_texts": summary.n_texts,
                "n_groups": summary.n_groups,
                "n_use": summary.n_use,
                "n_image": summary.n_image,
                "n_stroke_colors": len(summary.unique_stroke_colors),
                "n_fill_colors": len(summary.unique_fill_colors),
            }
        )

        for c in summary.unique_stroke_colors:
            stroke_color_counter[c] += 1
        for c in summary.unique_fill_colors:
            fill_color_counter[c] += 1

        for tn in summary.texts:
            cat = classify_text(tn.text)
            category_counter[cat] += 1
            text_rows.append(
                {
                    "sheet": str(rel),
                    "text": tn.text,
                    "category": cat,
                    "fill": tn.fill or "",
                    "x": tn.x if tn.x is not None else "",
                    "y": tn.y if tn.y is not None else "",
                    "font_size": tn.font_size if tn.font_size is not None else "",
                }
            )

        if i % 100 == 0:
            print(f"  parsed {i}/{len(svgs)}")

    # --- write outputs -----------------------------------------------------
    sheet_csv = args.out_dir / "sheet_stats.csv"
    with sheet_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet_rows[0].keys()))
        w.writeheader()
        w.writerows(sheet_rows)
    print(f"wrote {sheet_csv}")

    text_csv = args.out_dir / "text_corpus.csv"
    with text_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["sheet", "text", "category", "fill", "x", "y", "font_size"],
        )
        w.writeheader()
        w.writerows(text_rows)
    print(f"wrote {text_csv}  ({len(text_rows)} text strings)")

    summary_csv = args.out_dir / "text_summary.csv"
    with summary_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "count"])
        for cat, n in category_counter.most_common():
            w.writerow([cat, n])
    print(f"wrote {summary_csv}")

    colors_csv = args.out_dir / "colors.csv"
    with colors_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["color", "kind", "n_sheets"])
        for c, n in stroke_color_counter.most_common():
            w.writerow([c, "stroke", n])
        for c, n in fill_color_counter.most_common():
            w.writerow([c, "fill", n])
    print(f"wrote {colors_csv}")

    # Tag examples — pull a handful of distinct matches per pattern.
    examples_path = args.out_dir / "tag_examples.txt"
    with examples_path.open("w") as f:
        for label, regex in [
            ("INSTRUMENT", INSTRUMENT_RE),
            ("EQUIPMENT", EQUIPMENT_RE),
            ("LINE_SIZE", LINE_SIZE_RE),
        ]:
            seen: set[str] = set()
            for r in text_rows:
                for m in regex.finditer(r["text"]):
                    seen.add(m.group(0))
                    if len(seen) >= 50:
                        break
                if len(seen) >= 50:
                    break
            f.write(f"## {label} (up to 50 unique matches)\n")
            for s in sorted(seen):
                f.write(f"  {s}\n")
            f.write("\n")
    print(f"wrote {examples_path}")

    print()
    print("=== top-line numbers ===")
    print(f"sheets parsed       : {len(sheet_rows)}")
    print(f"text strings total  : {len(text_rows)}")
    print(f"unique strings      : {len({r['text'] for r in text_rows})}")
    print("category breakdown  :")
    for cat, n in category_counter.most_common():
        print(f"  {cat:18s} {n}")


if __name__ == "__main__":
    main()
