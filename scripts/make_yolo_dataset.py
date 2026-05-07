"""Build a YOLO-format dataset from rasterized PNGs and auto-label .txt files.

Takes the auto-labeled output and arranges it into the directory layout
Ultralytics expects::

    data/yolo/<dataset_name>/
        images/train/*.png
        images/val/*.png
        labels/train/*.txt
        labels/val/*.txt
        dataset.yaml      # YOLO dataset config

The actual files can be either copied or symlinked. On Colab we'll
unzip into ``/content/data`` and copying is fine; for local iteration
symlinks are a lot faster.

Usage
-----

::

    # default: instrument-only, 90/10 split, symlinks
    python3 scripts/make_yolo_dataset.py

    # all Tier-1 classes, 80/20 split, copy
    python3 scripts/make_yolo_dataset.py --all-classes --val 0.2 --copy
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Order must match configs/taxonomy.yaml
TIER1_NAMES = [
    "instrument_bubble",
    "control_valve",
    "manual_valve",
    "check_valve",
    "safety_valve",
    "pump",
    "vessel",
    "heat_exchanger",
]


def _load_label_lines(label_path: Path, allowed_classes: set[int] | None) -> list[str]:
    """Read a YOLO label file, optionally keeping only classes in ``allowed_classes``."""
    out: list[str] = []
    for line in label_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        cls = int(line.split()[0])
        if allowed_classes is not None and cls not in allowed_classes:
            continue
        out.append(line)
    return out


def _materialize(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", type=Path, default=Path("data/auto_labels/images"))
    ap.add_argument("--labels-dir", type=Path, default=Path("data/auto_labels/labels"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/yolo/v1"))
    ap.add_argument(
        "--all-classes",
        action="store_true",
        help="Keep all Tier-1 classes. Default keeps only instrument_bubble (cls 0).",
    )
    ap.add_argument(
        "--val",
        type=float,
        default=0.1,
        help="Validation split fraction (per sheet, not per box).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for the train/val split — keep stable across runs.",
    )
    ap.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of symlinking. Use this when zipping for Colab.",
    )
    ap.add_argument(
        "--min-labels",
        type=int,
        default=1,
        help="Drop sheets with fewer than this many usable labels.",
    )
    args = ap.parse_args()

    if not args.images_dir.exists():
        raise SystemExit(
            f"Images dir {args.images_dir} not found. Run "
            f"`python3 scripts/auto_label.py` (without --skip-images) first, or "
            f"`python3 scripts/rasterize.py --all` and pass --images-dir to point at it."
        )

    allowed = {0} if not args.all_classes else None
    keep_classes = sorted(allowed) if allowed else list(range(len(TIER1_NAMES)))

    # Pair each image with its label file.
    pairs: list[tuple[Path, Path, list[str]]] = []
    for label_path in sorted(args.labels_dir.glob("*.txt")):
        lines = _load_label_lines(label_path, allowed)
        if len(lines) < args.min_labels:
            continue
        img_path = args.images_dir / (label_path.stem + ".png")
        if not img_path.exists():
            continue
        pairs.append((img_path, label_path, lines))

    print(f"Eligible sheets: {len(pairs)}")
    if not pairs:
        raise SystemExit("Nothing to write — check --images-dir / --labels-dir paths.")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val))
    val_set = pairs[:n_val]
    train_set = pairs[n_val:]
    print(f"Split: train={len(train_set)}  val={len(val_set)}")

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)

    for split_name, items in [("train", train_set), ("val", val_set)]:
        for img_path, _, lines in items:
            stem = img_path.stem
            _materialize(
                img_path,
                args.out_dir / "images" / split_name / f"{stem}.png",
                copy=args.copy,
            )
            label_dst = args.out_dir / "labels" / split_name / f"{stem}.txt"
            label_dst.parent.mkdir(parents=True, exist_ok=True)
            label_dst.write_text("\n".join(lines) + "\n")

    # YOLO dataset config. We write an ABSOLUTE path here because
    # ultralytics resolves ``path:`` relative to the current working
    # directory, not relative to the yaml's location — so a ``path: .``
    # entry breaks the moment training is launched from anywhere other
    # than the dataset directory.
    yaml_text = (
        f"# YOLO dataset config — generated by scripts/make_yolo_dataset.py\n"
        f"path: {args.out_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
    )
    for cls in keep_classes:
        yaml_text += f"  {cls}: {TIER1_NAMES[cls]}\n"
    (args.out_dir / "dataset.yaml").write_text(yaml_text)

    # Per-class label counts.
    cls_counts: dict[int, int] = {c: 0 for c in keep_classes}
    for _, _, lines in pairs:
        for line in lines:
            cls = int(line.split()[0])
            cls_counts[cls] = cls_counts.get(cls, 0) + 1

    print()
    print(f"Dataset written to {args.out_dir}")
    print("Per-class label counts:")
    for cls in keep_classes:
        print(f"  {cls}  {TIER1_NAMES[cls]:18s} {cls_counts.get(cls, 0)}")


if __name__ == "__main__":
    main()
