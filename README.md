# Human Silhouette SVG

A computer vision pipeline that converts photos of people into clean **SVG** vector silhouettes suitable for laser cutting/engraving, plotting, or vector illustration.

Standard edge detectors (Canny/Sobel) and running Potrace directly over raw photographs break down quickly on real-world portraits: fabric textures, shadows, and cluttered backgrounds produce thousands of noisy paths. This project splits the problem into four stages: foreground person segmentation with **SAM (ViT-H)**, image-to-line-art translation with a custom **U-Net** trained using L1 + VGG-19 perceptual loss, classical morphological cleanup with thinning, and final SVG path export.

---

## Pipeline architecture

The headless orchestration lives in `silhouette_svg.pipeline.runner` (`run_pipeline`) and is shared by both the FastAPI web service and the interactive desktop tool:

```text
Input RGB Photo (file path or in-memory buffer)
   │
   ▼
1. Preprocessing (silhouette_svg.pipeline.segmentation)
   ├─ Subject segmentation with SAM (ViT-H): interactive click mode or automatic mode
   ├─ Background removal via binary mask (bitwise AND)
   ├─ Aspect-ratio-preserving letterbox to 512x512
   └─ Tensor normalization [3, 512, 512] in [-1, 1]
   │
   ▼
2. Line-Art Inference (silhouette_svg.models.unet)
   ├─ Symmetric Encoder-Decoder (64 → 128 → 256 → 512 → 1024) with skip connections
   └─ Continuous single-channel output [1, 512, 512] in [-1, 1] (Tanh)
   │
   ▼
3. Postprocessing (silhouette_svg.pipeline.postprocess)
   ├─ Percentile contrast stretching (p1 – p99)
   ├─ Gaussian adaptive thresholding (block_size=31, C=-5)
   ├─ Connected-component noise filtering (area >= 25 px)
   ├─ Elliptical morphological closing (3x3)
   └─ Skeletonization / thinning (cv2.ximgproc.thinning)
   │
   ▼
4. Vectorization (silhouette_svg.pipeline.vectorize)
   ├─ Raster smoothing pass via Potrace (--pgm) inside an isolated temp directory
   ├─ Contour extraction (cv2.findContours) and area filtering (area >= 8.0)
   ├─ Douglas-Peucker polygonal simplification (epsilon = 0.0015 * perimeter)
   └─ SVG serialization (<svg><path d="M ... L ... Z"/></svg>)
```

---

## Key design choices

- **Decoupling segmentation from line-art generation (SAM + U-Net):** training a U-Net directly on unsegmented photos requires a much larger dataset just to teach the model to ignore arbitrary backgrounds. Using SAM ViT-H up front strips background clutter so the U-Net only has to learn the mapping from an isolated person to clean strokes, making training viable with a small custom dataset (72 paired training samples).
- **Decoupled package boundaries:** `models/unet.py` has zero training or GUI dependencies; `pipeline/runner.py` is completely headless (no Tkinter imports); `apps/api.py` loads models inside FastAPI's `lifespan` hook so endpoints can be tested with dependency injection without loading multi-gigabyte checkpoints.
- **512x512 letterboxing instead of direct resizing:** preserving aspect ratio with black padding avoids stretching or squashing body proportions across portrait and landscape inputs.
- **Combined L1 + Perceptual Loss (`L1 + 0.1 * PerceptualLoss`):** pixel-wise L1 or MSE alone tends to blur or break thin strokes under slight spatial misalignment. Adding a perceptual term computed over the first 16 frozen layers of VGG-19 (`IMAGENET1K_V1` weights) encourages structural continuity along contours.
- **Classical CV postprocessing before vectorization:** U-Net predicts a continuous grayscale map in `[-1, 1]`, not a clean 1-pixel binary stroke map. Percentile normalization, adaptive thresholding, area filtering, and thinning normalize line width before feeding Potrace and `approxPolyDP`.

---

## Model & training setup

Training modules live under `src/silhouette_svg/training/` (`dataset.py`, `losses.py`, `train.py`).

### U-Net architecture

| Stage | Operations | Channels | Spatial size |
| :--- | :--- | :---: | :---: |
| Encoder (x4) | `2x (Conv3x3 → BatchNorm → ReLU)` + `MaxPool2d(2)` | `3 → 64 → 128 → 256 → 512` | `512 → 32` |
| Bottleneck | `2x (Conv3x3 → BatchNorm → ReLU)` | `512 → 1024` | `32x32` |
| Decoder (x4) | `ConvTranspose2d(2)` + `concat(skip)` + `ConvBlock` | `1024 → 512 → 256 → 128 → 64` | `32 → 512` |
| Output head | `Conv1x1` + `Tanh` | `64 → 1` | `512x512` |

The trained `state_dict` (`checkpoints/best_model.pth`) is ~142 MB in `float32`.

### Default training configuration

| Parameter | Default | CLI flag |
| :--- | :--- | :--- |
| Input / Output resolution | `512x512` RGB → `512x512` grayscale | — |
| Normalization | `[-1, 1]` (`mean=0.5, std=0.5`) | — |
| Loss function | `L1Loss + 0.1 * PerceptualLoss(VGG19[:16])` | `--perceptual-weight` |
| Optimizer | `Adam` (`lr = 1e-3`) | `--lr` |
| Scheduler | `ReduceLROnPlateau(factor=0.1, patience=4)` | `--scheduler-patience` |
| Early stopping | `patience = 10` on validation loss | `--early-stopping-patience` |
| Batch size / Max epochs | `8` / `500` | `--batch-size`, `--epochs` |
| Reproducibility seed | `42` | `--seed` |
| Checkpointing | Every `5` epochs (`checkpoint_epoch_<N>.pth`) + `best_model.pth` | `--save-every`, `--no-resume` |

### Data augmentation

Applied synchronously to `(image, mask)` pairs with `albumentations` on the training split only:
- Random rotation (`±10°`, `p=0.5`).
- Affine scale `(0.9, 1.1)` and translation `(-5%, +5%)` (`p=0.5`).
- Random brightness/contrast adjustment (`±15%`, `p=0.5`).

---

## Repository layout

```text
human_silhouette_svg/
├── .github/workflows/ci.yml        # Ruff linting + pytest CI workflow
├── .editorconfig                   # Consistent LF line endings and indentation
├── .env.example                    # Supported environment variable overrides
├── Dockerfile                      # Container image for the FastAPI inference service
├── pyproject.toml                  # Package metadata, optional dependency groups, ruff/pytest config
├── requirements.txt                # Flat dependency reference
├── src/
│   └── silhouette_svg/
│       ├── config.py               # Settings dataclass with env var overrides & device resolution
│       ├── models/
│       │   └── unet.py             # UNet architecture and checkpoint loader
│       ├── pipeline/
│       │   ├── segmentation.py     # SAM loader, interactive/auto segmentation, letterboxing
│       │   ├── transforms.py       # Shared input/output tensor transforms and denormalize
│       │   ├── postprocess.py      # Contrast stretching, adaptive thresholding, cleanup, thinning
│       │   ├── vectorize.py        # Isolated Potrace smoothing, contour extraction, SVG writer
│       │   └── runner.py           # Headless end-to-end run_pipeline orchestrator
│       ├── training/
│       │   ├── dataset.py          # SilhouetteDataset and synchronized augmentations
│       │   ├── losses.py           # PerceptualLoss (VGG-19) and CombinedLoss
│       │   └── train.py            # Training loop, validation, checkpoints, CLI entry point
│       └── apps/
│           ├── api.py              # FastAPI app (lifespan model loading, /health, /api/vectorize)
│           └── desktop.py          # Interactive Tkinter + OpenCV desktop entry point
├── scripts/
│   ├── build_dataset.py            # Assisted SAM labeling tool for paired training data
│   └── download_weights.py         # Downloads official SAM ViT-H checkpoint
├── frontend/
│   ├── index.html                  # Web UI (Tailwind CSS via CDN)
│   └── app.js                      # Drag-and-drop upload, API call, SVG preview & download
└── tests/                          # Unit tests for model, transforms, postprocessing, vectorize, training, API
```

---

## Setup

### Prerequisites

- **Python:** 3.10+
- **GPU (optional, recommended for training & SAM):** NVIDIA GPU with CUDA support.
- **Potrace:**
  - Linux: `sudo apt install potrace`
  - macOS: `brew install potrace`
  - Windows: place `potrace.exe` on `PATH` or set `SILHOUETTE_POTRACE_PATH` (see `.env.example`).

### Installation

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate

# Optional: install CUDA-enabled PyTorch first from https://pytorch.org/get-started/locally/
pip install -e ".[api,train,dev]"
```

### Required weights

1. **SAM ViT-H:** download into `segment_anything/sam_vit_h_4b8939.pth` using the helper script:
   ```bash
   python scripts/download_weights.py
   ```
2. **Trained U-Net:** place your trained weights at `checkpoints/best_model.pth` (or generate them via `silhouette-train`).

All paths and runtime parameters can be overridden via environment variables (see `.env.example`).

---

## Usage

### 1. Web UI & REST API

```bash
silhouette-api
# or
uvicorn silhouette_svg.apps.api:app --host 127.0.0.1 --port 8000 --reload
```

- Web UI: `http://127.0.0.1:8000` (supports interactive SAM click selection with live mask preview, left-click include / right-click exclude, or one-click automatic mode)
- Health check: `GET http://127.0.0.1:8000/health`
- Live mask preview: `POST http://127.0.0.1:8000/api/segment-preview` (`file` + `points` JSON)
- OpenAPI docs (Swagger): `http://127.0.0.1:8000/docs`

Direct API call (automatic mode or with explicit SAM points):

```bash
# Automatic mode
curl -X POST "http://127.0.0.1:8000/api/vectorize" \
  -F "file=@path/to/photo.jpg"

# Interactive point prompts (label: 1=include, 0=exclude)
curl -X POST "http://127.0.0.1:8000/api/vectorize" \
  -F "file=@path/to/photo.jpg" \
  -F 'points=[{"x": 320, "y": 240, "label": 1}, {"x": 20, "y": 20, "label": 0}]'
```

### 2. Docker

Build and run the API container with your local checkpoints mounted read-only:

```bash
docker build -t silhouette-svg .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/checkpoints:/app/checkpoints:ro" \
  -v "$(pwd)/segment_anything:/app/segment_anything:ro" \
  silhouette-svg
```

### 3. Desktop mode (interactive segmentation)

```bash
silhouette-desktop
```

1. Pick an image in the file dialog.
2. Left-click on regions of the person in the OpenCV window (`Z` undo, `S` confirm, `ESC` cancel).
3. Final SVG is written to `outputs/vectorization/<name>.svg`, with debug stages saved under `outputs/`.

### 4. Dataset curation & training

```bash
# Assisted dataset curation with SAM
python scripts/build_dataset.py

# Train U-Net (resumes from latest checkpoint by default)
silhouette-train --epochs 200 --batch-size 8 --lr 1e-3
```

### 5. Running tests

```bash
pytest
# or with stdlib unittest
python -m unittest discover -s tests -v
```

---

## Remaining limitations & roadmap

- **Automatic SAM prompts:** automatic mode currently injects three fixed vertical points assuming a centered single subject. Adding a lightweight person detector (e.g., bounding box prompt fed into SAM) would handle off-center and multi-person photos reliably.
- **Native Bézier vector export:** `vectorize.py` currently uses Potrace for raster smoothing (`--pgm`) and exports simplified polylines (`M`, `L`, `Z`). Switching to Potrace's native cubic Bézier SVG output (`potrace -s`) would reduce node count and yield smoother laser-cutting paths.
- **Dataset scale & quantitative validation:** 72 training pairs limit generalization to unusual poses and occlusions. Expanding the dataset and logging validation IoU/Dice on binarized strokes are the next modeling priorities.
