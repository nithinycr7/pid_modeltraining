"""SVG parsing utilities for P&ID drawings.

These drawings store every shape and every text label as XML elements with
absolute coordinates, so we can pull a lot of structural information out
without ever rasterizing the file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from lxml import etree

SVG_NS = "http://www.w3.org/2000/svg"
NS = {"svg": SVG_NS}


@dataclass
class TextNode:
    text: str
    x: float | None
    y: float | None
    font_size: float | None
    fill: str | None
    transform: str | None


@dataclass
class SheetSummary:
    path: Path
    width: float
    height: float
    n_paths: int
    n_texts: int
    n_groups: int
    n_use: int
    n_image: int
    unique_stroke_colors: list[str]
    unique_fill_colors: list[str]
    texts: list[TextNode]


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _first_number(value: str | None) -> float | None:
    if not value:
        return None
    m = _NUM_RE.search(value)
    return float(m.group(0)) if m else None


def parse_sheet(svg_path: Path) -> SheetSummary:
    """Parse a single SVG and return a structural summary."""
    tree = etree.parse(str(svg_path))
    root = tree.getroot()

    width = _first_number(root.get("width")) or 0.0
    height = _first_number(root.get("height")) or 0.0
    if (width == 0 or height == 0) and root.get("viewBox"):
        parts = root.get("viewBox").split()
        if len(parts) == 4:
            width = width or float(parts[2])
            height = height or float(parts[3])

    paths = root.findall(f".//{{{SVG_NS}}}path")
    text_els = root.findall(f".//{{{SVG_NS}}}text")
    groups = root.findall(f".//{{{SVG_NS}}}g")
    uses = root.findall(f".//{{{SVG_NS}}}use")
    images = root.findall(f".//{{{SVG_NS}}}image")

    stroke_colors: set[str] = set()
    fill_colors: set[str] = set()
    for el in paths:
        if (s := el.get("stroke")):
            stroke_colors.add(s.lower())
        if (f := el.get("fill")) and f.lower() != "none":
            fill_colors.add(f.lower())

    texts: list[TextNode] = []
    for t in text_els:
        # Text can be split across <tspan> children — concatenate.
        chunks: list[str] = []
        x_val: float | None = None
        y_val: float | None = None
        for tspan in t.iter(f"{{{SVG_NS}}}tspan"):
            if tspan.text:
                chunks.append(tspan.text)
            if x_val is None:
                x_val = _first_number(tspan.get("x"))
            if y_val is None:
                y_val = _first_number(tspan.get("y"))
        if t.text and not chunks:
            chunks.append(t.text)
        text_value = "".join(chunks).strip()
        if not text_value:
            continue
        texts.append(
            TextNode(
                text=text_value,
                x=x_val if x_val is not None else _first_number(t.get("x")),
                y=y_val if y_val is not None else _first_number(t.get("y")),
                font_size=_first_number(t.get("font-size")),
                fill=(t.get("fill") or "").lower() or None,
                transform=t.get("transform"),
            )
        )

    return SheetSummary(
        path=svg_path,
        width=width,
        height=height,
        n_paths=len(paths),
        n_texts=len(text_els),
        n_groups=len(groups),
        n_use=len(uses),
        n_image=len(images),
        unique_stroke_colors=sorted(stroke_colors),
        unique_fill_colors=sorted(fill_colors),
        texts=texts,
    )


def iter_svgs(root: Path) -> Iterator[Path]:
    yield from sorted(root.rglob("*.svg"))


# ---------------------------------------------------------------------------
# Tag pattern recognition
#
# These regexes capture the most common P&ID tag shapes. They are intentionally
# permissive — false positives are fine at the exploration stage; we just want
# to see what kinds of strings appear and at what scale.
# ---------------------------------------------------------------------------

# Instrument tag, ISA-style: 2-4 capital letters, optional dash, digits,
# optional A/B/C suffix. Examples: PI-101, FIC-2034A, TT 305, LAH-12B.
INSTRUMENT_RE = re.compile(r"\b([A-Z]{2,4})[\s\-_]?(\d{2,5})([A-Z]?)\b")

# Equipment tag: single letter prefix (P pump, V vessel, E exchanger,
# C compressor, T tank, R reactor, K compressor, F filter), dash, digits,
# optional A/B suffix. Example: P-101A, V-205.
EQUIPMENT_RE = re.compile(r"\b([PVECTRKFHD])-(\d{2,5})([A-Z]?)\b")

# Line tag: digits-letters-digits-…, often pipe class, size, fluid code.
# Example: 6"-P-1011-1A1A-N. We just look for an inch-quoted size.
LINE_SIZE_RE = re.compile(r"\b(\d{1,3})\s*\"")


def classify_text(s: str) -> str:
    """Bucket a raw text string into a coarse category."""
    s = s.strip()
    if not s:
        return "empty"
    if EQUIPMENT_RE.search(s):
        return "equipment_tag"
    if INSTRUMENT_RE.search(s):
        return "instrument_tag"
    if LINE_SIZE_RE.search(s):
        return "line_tag"
    if s.isdigit():
        return "number"
    if len(s) == 1:
        return "single_char"
    return "other"
