"""Rasterize SVG drawings to PNG.

Used in two modes:
    - Sample mode (default) : render N evenly-spaced sheets at low DPI,
      so you can flip through them and confirm the data looks right.
    - Full mode            : render every sheet at training DPI, into a
      flat directory ready to feed a YOLO dataset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cairosvg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svg_utils import iter_svgs  # noqa: E402


def _flat_name(svg_path: Path, root: Path) -> str:
    """Turn ``root/A/B/page_001.svg`` into ``A__B__page_001.png``."""
    rel = svg_path.relative_to(root).with_suffix("")
    return "__".join(rel.parts) + ".png"


def render(svg_path: Path, out_path: Path, dpi: int, background: str = "white") -> None:
    """Rasterize one SVG to PNG.

    P&ID SVGs in this dataset have no explicit background. cairosvg renders
    that as transparent, which most viewers display as black — confusing for
    a human reviewer and bad for ML models trained on white-background
    drawings. We force a white background by default.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cairosvg.svg2png(
        url=str(svg_path),
        write_to=str(out_path),
        dpi=dpi,
        background_color=background,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--svg-root", type=Path, default=Path("PDAPO_SPID"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/sample_renders"))
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument(
        "--samples",
        type=int,
        default=12,
        help="Render this many evenly-spaced sheets. Use --all for the full corpus.",
    )
    ap.add_argument("--all", action="store_true", help="Render every sheet.")
    args = ap.parse_args()

    svgs = list(iter_svgs(args.svg_root))
    if not svgs:
        raise SystemExit(f"No SVGs found under {args.svg_root}")

    if args.all:
        targets = svgs
    else:
        n = min(args.samples, len(svgs))
        step = max(1, len(svgs) // n)
        targets = svgs[::step][:n]

    print(f"Rendering {len(targets)} of {len(svgs)} sheets to {args.out_dir} @ {args.dpi} dpi")
    for i, svg in enumerate(targets, 1):
        out = args.out_dir / _flat_name(svg, args.svg_root)
        try:
            render(svg, out, args.dpi)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] {svg}: {exc}")
            continue
        if i % 25 == 0 or i == len(targets):
            print(f"  rendered {i}/{len(targets)}")


if __name__ == "__main__":
    main()
