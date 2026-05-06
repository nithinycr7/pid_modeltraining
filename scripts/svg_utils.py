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

# Instrument tag, ISA-style. Two patterns occur in this corpus:
#   (a) Combined:  PI-101, FIC2034A, TT305         (function + number in
#                                                   one string)
#   (b) Split:     "ZSC" on one line, "0003" below (function code in its
#                                                   own text node)
# We match either, but always anchored to the WHOLE string to avoid
# matching substrings of long line tags like "1011-EN-PID-M-SR-0001".
INSTRUMENT_COMBINED_RE = re.compile(r"^([A-Z]{2,4})[\s\-_]?(\d{2,5})([A-Z]?)$")
INSTRUMENT_FUNCTION_RE = re.compile(r"^[A-Z]{2,4}$")

# Equipment tag. Two forms occur in this corpus:
#   "P-415"          plain
#   "1011-P-415"     with a loop / system prefix
#   "VES-5003"       multi-letter equipment code
#   "1011-VES-5003"  with prefix + multi-letter code
# We anchor the regex to the WHOLE string so longer line specs like
# "1011-P-415-50-6CB2B01-N" are rejected.
EQUIPMENT_RE = re.compile(
    r"^(?:\d{2,5}-)?([A-Z]{1,4})-(\d{2,5})([A-Z]?)$"
)

# Strings that look like ISA codes but aren't instruments. Drawn from
# inspection of the most-frequent short alpha strings in this corpus.
INSTRUMENT_STOPWORDS = frozenset(
    {
        "NOTE", "NONE", "NC", "NO", "MIN", "MAX", "HOLD", "STOP", "SEAL",
        "INST", "XXX", "MCC", "VFD", "UCP", "FOB", "MPR", "MW", "PP",
        "BL", "RS", "FL", "FO", "BF", "LO", "AG", "UG", "SJ", "NNF",
        "HC", "TP", "DRG", "OFF", "ON", "TYP", "REF", "REV", "PIPE",
        "AT", "BY", "OR", "AND", "TO", "OF", "IS", "IN", "ON", "UP",
        "DN", "SP",
    }
)

# Allowed first letters of an ISA function code (process variable).
ISA_PROCESS_VARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ") - frozenset({"O"})

# Line tag: digits-letters-digits-…, often pipe class, size, fluid code.
# Example: 6"-P-1011-1A1A-N. We just look for an inch-quoted size.
LINE_SIZE_RE = re.compile(r"\b(\d{1,3})\s*\"")


def is_instrument_function(s: str) -> bool:
    """A bare ISA function code (e.g. 'PI', 'ZSC', 'PSV')."""
    s = s.strip()
    if not INSTRUMENT_FUNCTION_RE.match(s):
        return False
    if s in INSTRUMENT_STOPWORDS:
        return False
    if s[0] not in ISA_PROCESS_VARS:
        return False
    return True


def is_instrument_combined(s: str) -> bool:
    """A combined function+number tag (e.g. 'PI-101')."""
    m = INSTRUMENT_COMBINED_RE.match(s.strip())
    if not m:
        return False
    if m.group(1) in INSTRUMENT_STOPWORDS:
        return False
    return True


def classify_text(s: str) -> str:
    """Bucket a raw text string into a coarse category."""
    s = s.strip()
    if not s:
        return "empty"
    if EQUIPMENT_RE.match(s):
        return "equipment_tag"
    if is_instrument_combined(s):
        return "instrument_tag"
    if is_instrument_function(s):
        return "instrument_function"
    if LINE_SIZE_RE.search(s):
        return "line_tag"
    if s.isdigit():
        return "number"
    if len(s) == 1:
        return "single_char"
    return "other"
