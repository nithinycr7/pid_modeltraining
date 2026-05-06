# P&ID Model Training

Training an object-detection model that finds and classifies symbols
(instruments, valves, pumps, vessels, heat exchangers, ...) in
Piping & Instrumentation Diagrams.

## Source data

`PDAPO_SPID.zip` — 966 SVG drawings across three batches:

| Batch              | Sheets |
| ------------------ | -----: |
| `PDAPO__PDA-PO/`   |        |
| `PDAPO2__PDA-PO/`  |        |
| `Test__MPH/`       |        |

Sheets are `~3024 × 2160` px when rasterized. Median 364 vector paths
and 180 text labels per sheet. About 108 sheets are blank or near-blank
(`page_002.svg` placeholders) and get filtered out.

The zip and extracted SVGs are gitignored — they live on Google Drive
for the Colab workflow (see below).

## Repo layout

```
scripts/
  svg_utils.py      # SVG parsing primitives (text + structure)
  explore.py        # corpus-wide stats → data/exploration/*.csv
  rasterize.py      # SVG → PNG (samples or full corpus)

notebooks/
  01_explore_svgs.ipynb       # local — look at the data, lock taxonomy
  02_auto_label.ipynb         # local — bootstrap bboxes from SVG (TODO)
  03_rasterize.ipynb          # local — full corpus → PNG (TODO)
  04_train_yolo_colab.ipynb   # COLAB — training (TODO)

configs/
  taxonomy.yaml     # the class list — single source of truth

data/
  exploration/      # CSV summaries (gitignored after first commit)
  sample_renders/   # PNG previews (gitignored)
  images/           # training PNGs (gitignored)
  labels/           # YOLO-format labels (gitignored)
```

## Quick start (local)

```bash
pip install cairosvg lxml Pillow pandas matplotlib

# Make sure PDAPO_SPID/ exists (unzip PDAPO_SPID.zip)
unzip -q PDAPO_SPID.zip

# 1. Run corpus stats
python3 scripts/explore.py

# 2. Render a few sample sheets to eyeball
python3 scripts/rasterize.py --samples 12 --dpi 120
open data/sample_renders/   # or: ls

# 3. Open the exploration notebook
jupyter lab notebooks/01_explore_svgs.ipynb
```

## Class taxonomy (Tier 1)

Defined in `configs/taxonomy.yaml`. Eight classes — chosen to cover the
most common P&ID symbols while keeping annotation cost manageable.

```
0  instrument_bubble    5  pump
1  control_valve        6  vessel
2  manual_valve         7  heat_exchanger
3  check_valve
4  safety_valve
```

Tier 2 splits the lumped classes (`pump` → centrifugal / PD / etc.)
and is added later by appending to the yaml.

## Pipeline (planned)

```
SVGs ──► parse text + shapes ──► auto bboxes ──► human cleanup
            │                                          │
            ▼                                          ▼
         OCR pass                              labeled dataset
            │                                          │
            └──────────────► detector training ◄───────┘
                                    │
                                    ▼
                          predictions on new sheets
```

## Compute: Google Colab

Local laptop drives the workflow; Colab provides the GPU.

| Plan          | What we'll use it for                      |
| ------------- | ------------------------------------------ |
| Free tier     | First experiments, verifying the pipeline  |
| Pro (~$10/mo) | Real training runs — longer sessions, L4   |

### Drive layout

```
MyDrive/pid/
├── dataset_v1.zip       # zipped images + labels (uploaded from local)
├── runs/                # YOLO training outputs synced back here
└── checkpoints/         # best.pt files we want to keep
```

### Colab session pattern

```python
from google.colab import drive
drive.mount('/content/drive')
!pip install -q ultralytics
!git clone https://github.com/nithinycr7/pid_modeltraining /content/repo
!unzip -q /content/drive/MyDrive/pid/dataset_v1.zip -d /content/data
%cd /content/repo
from ultralytics import YOLO
YOLO('yolov8m.pt').train(data='configs/pid.yaml', epochs=100, imgsz=1280, batch=8)
!cp -r runs/detect/train /content/drive/MyDrive/pid/runs/
```

## Status

- [x] Extract SVGs from `PDAPO_SPID.zip`
- [x] Build SVG parsing utilities
- [x] Run corpus exploration (stats, text categories, tag patterns)
- [x] Sample rendering with white background
- [x] Lock Tier-1 taxonomy
- [x] Auto-label bootstrap from SVG text (Notebook 02 + `scripts/auto_label.py`)
  - 21,265 instrument bubbles, 99 vessels, 36 pumps across 699 sheets.
- [x] YOLO dataset builder (`scripts/make_yolo_dataset.py`)
  - Splits train/val, writes `dataset.yaml`, instrument-only by default.
- [x] Colab training notebook (`notebooks/04_train_yolo_colab.ipynb`)
- [ ] Run first training pass on Colab
- [ ] Human cleanup of ~50 seed sheets in Label Studio
- [ ] Active-learning loop (retrain on cleaned + auto-labeled mix)
