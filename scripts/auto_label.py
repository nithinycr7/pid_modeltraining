"""Auto-label P&ID drawings from SVG structure.

Approach (Tier-1, deliberately simple)
--------------------------------------

We don't try to recognise symbol *shapes* yet. Instead, we exploit the
fact that every symbol in a P&ID has a tag string typeset right next to
it (the whole point of a P&ID is to be human-readable). For every text
node that looks like an instrument or equipment tag, we drop a
heuristic bounding box around the tag's location and assign it the
matching Tier-1 class.

Rules
-----

* `instrument_tag` text  ->  one ``instrument_bubble`` box centred on
  the text. Most instrument tags sit inside or directly under their
  bubble, so this gets the bubble most of the time.
* `equipment_tag` text   ->  one box of the equipment class implied by
  the prefix letter. Mapping comes from ``configs/taxonomy.yaml``-aware
  ``EQUIPMENT_PREFIX_MAP`` below.

Box sizes are configurable. The output is intentionally noisy: it is a
*starting point* for human cleanup in Label Studio, not a final dataset.

Outputs (per ``--out-root``)
----------------------------

::

    images/<flat-name>.png           rasterized sheet
    labels/<flat-name>.txt           YOLO labels (cls cx cy w h, normalised)
    overlays/<flat-name>.png         optional debug overlay (when --overlay)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cairosvg
from PIL import Image, ImageDraw
from svgelements import SVG, Group, Path as SvgPath, Text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svg_utils import (  # noqa: E402
    EQUIPMENT_RE,
    is_instrument_combined,
    is_instrument_function,
)

# ---------------------------------------------------------------------------
# Class indices — must match configs/taxonomy.yaml
# ---------------------------------------------------------------------------
CLS_INSTRUMENT_BUBBLE = 0
CLS_CONTROL_VALVE = 1
CLS_MANUAL_VALVE = 2
CLS_CHECK_VALVE = 3
CLS_SAFETY_VALVE = 4
CLS_PUMP = 5
CLS_VESSEL = 6
CLS_HEAT_EXCHANGER = 7

# Single-letter equipment prefix -> Tier-1 class id.
# Anything not in this map is skipped at the auto-label stage and left to
# the human reviewer.
EQUIPMENT_PREFIX_MAP: dict[str, int] = {
    # Single-letter ISO standard
    "P": CLS_PUMP,
    "V": CLS_VESSEL,
    "T": CLS_VESSEL,
    "D": CLS_VESSEL,
    "R": CLS_VESSEL,
    "C": CLS_VESSEL,
    "E": CLS_HEAT_EXCHANGER,
    "H": CLS_HEAT_EXCHANGER,
    "K": CLS_PUMP,
    "F": CLS_VESSEL,
    # Multi-letter codes seen in this corpus
    "VES": CLS_VESSEL,
    "FLT": CLS_VESSEL,
    "CMP": CLS_PUMP,
    "RF":  CLS_HEAT_EXCHANGER,   # reflux / refrigeration heat exchanger
}

# Heuristic bounding-box sizes, in SVG units. P&IDs in this dataset are
# drawn at ~3024x2160 SVG units; an instrument bubble is typically
# ~25-35 units across.
INSTRUMENT_BOX_SVG = 36.0
EQUIPMENT_BOX_SVG = 140.0


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
@dataclass
class BBox:
    """Axis-aligned box in SVG user-space coordinates."""

    cls: int
    cx: float
    cy: float
    w: float
    h: float
    source_text: str = ""

    def to_yolo(self, img_w: float, img_h: float) -> str:
        return (
            f"{self.cls} "
            f"{self.cx / img_w:.6f} {self.cy / img_h:.6f} "
            f"{self.w / img_w:.6f} {self.h / img_h:.6f}"
        )


def _walk(node, out: list):
    """Yield (Text|Path, transform) tuples from an svgelements tree."""
    if isinstance(node, (Text, SvgPath)):
        out.append(node)
    if isinstance(node, (SVG, Group)):
        for child in node:
            _walk(child, out)


def extract_text_positions(svg: SVG) -> list[tuple[str, float, float]]:
    """Return ``(text, x, y)`` for every text node, in SVG user space."""
    nodes: list = []
    _walk(svg, nodes)
    out: list[tuple[str, float, float]] = []
    for n in nodes:
        if not isinstance(n, Text):
            continue
        text = (n.text or "").strip()
        if not text or text == "None":
            continue
        # ``bbox()`` returns the text anchor point with the cumulative
        # transform applied (the raw ``n.x``/``n.y`` are pre-transform).
        try:
            x0, y0, x1, y1 = n.bbox()
        except Exception:
            continue
        out.append((text, (x0 + x1) / 2, (y0 + y1) / 2))
    return out


# ---------------------------------------------------------------------------
# Per-sheet labeling
# ---------------------------------------------------------------------------
# If a function-code text (e.g. "ZSC") has a small number text directly
# beneath it (e.g. "0003"), they belong to the same instrument bubble.
# We snap the bbox to the union of the two so it actually covers the
# circle.
_PAIR_DX_MAX = 12.0   # SVG units of horizontal slop for pairing
_PAIR_DY_MAX = 30.0   # number sits within this many units below the code


def _is_short_number(s: str) -> bool:
    s = s.strip()
    return s.isdigit() or (
        len(s) <= 5 and s[:-1].isdigit() and s[-1].isalpha()
    )


def label_sheet(svg_path: Path) -> tuple[list[BBox], float, float]:
    """Auto-label one SVG. Returns (boxes, image_width, image_height)."""
    svg = SVG.parse(str(svg_path))
    img_w = float(svg.width)
    img_h = float(svg.height)

    texts = extract_text_positions(svg)
    boxes: list[BBox] = []

    # 1) Equipment — straightforward, one box per well-formed equipment tag.
    for text, x, y in texts:
        m = EQUIPMENT_RE.match(text)
        if not m:
            continue
        cls = EQUIPMENT_PREFIX_MAP.get(m.group(1))
        if cls is None:
            continue
        boxes.append(
            BBox(cls=cls, cx=x, cy=y, w=EQUIPMENT_BOX_SVG, h=EQUIPMENT_BOX_SVG, source_text=text)
        )

    # 2) Instrument bubbles. Two text patterns coexist in this corpus:
    #    (a) combined "PI-101" -> single text node, drop a box on it.
    #    (b) split — "ZSC" function code on one line, "0003" beneath.
    #        Find each function code and look for a short numeric text
    #        immediately below it; if found, the bubble centre is the
    #        midpoint of the two.
    short_numbers = [(t, x, y) for t, x, y in texts if _is_short_number(t)]
    for text, x, y in texts:
        if is_instrument_combined(text):
            boxes.append(
                BBox(
                    cls=CLS_INSTRUMENT_BUBBLE,
                    cx=x,
                    cy=y,
                    w=INSTRUMENT_BOX_SVG,
                    h=INSTRUMENT_BOX_SVG,
                    source_text=text,
                )
            )
            continue

        if not is_instrument_function(text):
            continue

        # Look for a paired number directly below. SVG y grows downward
        # in svgelements' bbox space.
        partner = None
        best_dy = _PAIR_DY_MAX + 1
        for nt, nx, ny in short_numbers:
            if abs(nx - x) > _PAIR_DX_MAX:
                continue
            dy = ny - y
            if 0 < dy < best_dy:
                partner = (nt, nx, ny)
                best_dy = dy
        if partner is None:
            continue

        ny = partner[2]
        cy = (y + ny) / 2
        h = max(INSTRUMENT_BOX_SVG, (ny - y) + 16)
        boxes.append(
            BBox(
                cls=CLS_INSTRUMENT_BUBBLE,
                cx=x,
                cy=cy,
                w=INSTRUMENT_BOX_SVG,
                h=h,
                source_text=f"{text}/{partner[0]}",
            )
        )

    return boxes, img_w, img_h


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------
def _flat_name(svg_path: Path, root: Path) -> str:
    rel = svg_path.relative_to(root).with_suffix("")
    return "__".join(rel.parts)


_CLASS_COLORS = {
    CLS_INSTRUMENT_BUBBLE: "red",
    CLS_CONTROL_VALVE: "purple",
    CLS_MANUAL_VALVE: "orange",
    CLS_CHECK_VALVE: "magenta",
    CLS_SAFETY_VALVE: "cyan",
    CLS_PUMP: "blue",
    CLS_VESSEL: "green",
    CLS_HEAT_EXCHANGER: "brown",
}
_CLASS_NAMES = {
    CLS_INSTRUMENT_BUBBLE: "instr",
    CLS_CONTROL_VALVE: "ctrl_v",
    CLS_MANUAL_VALVE: "man_v",
    CLS_CHECK_VALVE: "chk_v",
    CLS_SAFETY_VALVE: "saf_v",
    CLS_PUMP: "pump",
    CLS_VESSEL: "vessel",
    CLS_HEAT_EXCHANGER: "hx",
}


def render_overlay(
    svg_path: Path,
    boxes: list[BBox],
    out_path: Path,
    dpi: int,
    img_w_svg: float,
    img_h_svg: float,
) -> None:
    """Rasterize the SVG and draw the auto-generated boxes on top.

    cairosvg renders unit-less SVGs at their native pixel dimensions and
    ignores ``dpi``, so we compute the SVG->PNG scale from the actual
    output image size rather than trusting the dpi argument.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    png_tmp = out_path.with_suffix(".tmp.png")
    cairosvg.svg2png(
        url=str(svg_path),
        write_to=str(png_tmp),
        dpi=dpi,
        background_color="white",
    )
    img = Image.open(png_tmp).convert("RGB")
    png_tmp.unlink(missing_ok=True)

    sx = img.size[0] / img_w_svg
    sy = img.size[1] / img_h_svg
    draw = ImageDraw.Draw(img)
    for b in boxes:
        x0 = (b.cx - b.w / 2) * sx
        y0 = (b.cy - b.h / 2) * sy
        x1 = (b.cx + b.w / 2) * sx
        y1 = (b.cy + b.h / 2) * sy
        color = _CLASS_COLORS.get(b.cls, "black")
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
    img.save(out_path)


def write_yolo_labels(boxes: list[BBox], img_w: float, img_h: float, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(b.to_yolo(img_w, img_h) for b in boxes) + "\n")


def write_image(svg_path: Path, out_path: Path, dpi: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cairosvg.svg2png(
        url=str(svg_path),
        write_to=str(out_path),
        dpi=dpi,
        background_color="white",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--svg-root", type=Path, default=Path("PDAPO_SPID"))
    ap.add_argument("--out-root", type=Path, default=Path("data/auto_labels"))
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--overlay",
        action="store_true",
        help="Also render PNG overlays for visual QA. Slower.",
    )
    ap.add_argument(
        "--skip-images",
        action="store_true",
        help="Don't write the rasterized images (useful when iterating on labels).",
    )
    args = ap.parse_args()

    images_dir = args.out_root / "images"
    labels_dir = args.out_root / "labels"
    overlays_dir = args.out_root / "overlays"

    svgs = sorted(args.svg_root.rglob("*.svg"))
    if args.limit:
        svgs = svgs[: args.limit]

    print(f"Auto-labeling {len(svgs)} sheets")
    cls_counter: Counter[int] = Counter()
    n_skipped = 0
    for i, svg_path in enumerate(svgs, 1):
        try:
            boxes, w, h = label_sheet(svg_path)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] {svg_path}: {exc}")
            n_skipped += 1
            continue

        flat = _flat_name(svg_path, args.svg_root)
        write_yolo_labels(boxes, w, h, labels_dir / f"{flat}.txt")
        if not args.skip_images:
            write_image(svg_path, images_dir / f"{flat}.png", args.dpi)
        if args.overlay:
            render_overlay(
                svg_path, boxes, overlays_dir / f"{flat}.png", args.dpi, w, h,
            )

        for b in boxes:
            cls_counter[b.cls] += 1

        if i % 25 == 0 or i == len(svgs):
            print(f"  {i}/{len(svgs)}")

    print()
    print(f"skipped: {n_skipped}")
    print("class breakdown (auto-labels):")
    for cls, n in sorted(cls_counter.items()):
        print(f"  {cls}  {_CLASS_NAMES[cls]:8s} {n}")


if __name__ == "__main__":
    main()
