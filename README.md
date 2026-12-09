# Human Silhouette SVG

A computer vision pipeline that converts photos of people (or any user-selected object) into clean **SVG** vector silhouettes suitable for laser cutting/engraving, plotting, or vector illustration.

Standard edge detectors (Canny/Sobel) and running Potrace directly over raw photographs break down quickly on real-world portraits: fabric textures, shadows, and cluttered backgrounds produce thousands of noisy paths. This project splits the problem into four stages: foreground segmentation with **SAM (ViT-H, `fp16` on CUDA)**, image-to-line-art translation (supporting **Informative Drawings + PatchGAN**, **ResNet34-UNet**, or the baseline **U-Net**), probability-gated ridge extraction with Zhang-Suen thinning, and single-pass open-polyline SVG vectorization.

---

## Pipeline architecture

The headless orchestration lives in `silhouette_svg.pipeline.runner` (`run_pipeline`) and is shared by both the FastAPI web service and the interactive desktop tool:

```text
Input RGB Photo (file path or in-memory buffer)
   │
   ▼
1. Preprocessing (silhouette_svg.pipeline.segmentation)
   ├─ Subject segmentation with SAM (ViT-H, fp16 on CUDA):
   │    • Web interactive clicks (additive include + subtractive exclude, live preview)
   │    • Desktop OpenCV interactive clicks
   │    • Headless automatic mode (3 vertical center guide points)
   ├─ Background removal via binary mask (bitwise AND)
   ├─ Aspect-ratio-preserving letterbox to 512x512
   └─ Tensor normalization [3, 512, 512] in [-1, 1]
   │
   ▼
2. Line-Art Inference (silhouette_svg.models.*)
   ├─ InformativeDrawingsGenerator (4.29M params, output_mode="prob")      [default if present]
   ├─ ResNet34UNet                 (24.54M params, output_mode="logits")
   └─ Legacy UNet                  (36.96M params, output_mode="tanh")
   │
   ▼
3. Postprocessing (silhouette_svg.pipeline.postprocess)
   ├─ Prob/logits models: GaussianBlur(3x3) + adaptiveThreshold(15, -8) gated by P >= t
   ├─ Legacy tanh model:  p1–p99 contrast stretch + adaptiveThreshold(31, -5)
   ├─ Connected-component noise filtering + elliptical closing (3x3)
   └─ 1-px Zhang-Suen skeletonization (cv2.ximgproc or vectorized pure-NumPy fallback)
   │
   ▼
4. Vectorization (silhouette_svg.pipeline.vectorize)
   ├─ Skeleton mode (default for prob/logits):
   │    8-neighbor graph with redundant diagonal pruning → open chains & pure loops
   │    → Chaikin smoothing → Douglas-Peucker (ε = 1.2 px) → single-pass SVG (M/L)
   └─ Potrace mode (legacy tanh):
        Isolated temp-dir Potrace (--pgm) → findContours → approxPolyDP → closed SVG (M/L/Z)
```

---

## Model iterations & benchmark

Three line-art architectures were implemented and benchmarked on an NVIDIA RTX 4050 Laptop GPU (`5.64 GiB` VRAM, `512x512` inputs, `fp16` autocast):

| Model | Pretraining | Params / Size | FLOPs (`512²`) | GPU Latency | `val_Dice` / `val_F1@3px` | Unseen SVG Nodes (`prueba` / `DSC08436` / `imagen_81`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `UNet` (baseline, `L1 + VGG19`) | None (scratch) | `36.96 M` (`141.1 MiB`) | `480.3 G` | — | — | `1578` / `1609` / `2318` (closed double-contours) |
| `ResNet34UNet` (`BCE + SoftDice`) | ImageNet-1K | `24.54 M` (`93.8 MiB`) | `92.2 G` | `~20 ms` | **`0.594` / `0.894`** | `665` / `772` / `1147` (open polylines) |
| `InformativeDrawings` (zero-shot) | Line-art (`sk_model.pth`) | **`4.29 M` (`16.4 MiB`)** | `161.5 G` | `~25 ms` | `0.360` / `0.807` | `681` / `708` / `1267` (open polylines) |
| `InformativeDrawings + PatchGAN` (fine-tuned) | Line-art + 70×70 LSGAN | **`4.29 M` (`16.4 MiB`)** | `161.5 G` | `~25 ms` | `0.565` / `0.859` | **`553`** / `790` / **`1027`** (open polylines) |

### Key design choices

- **Domain-matched pretraining (`Informative Drawings` + PatchGAN) over ImageNet:** ImageNet classification encoders learn invariance to fine facial geometry, whereas *Informative Drawings* (Chan et al., CVPR 2022) is pretrained specifically for photo-to-line-art translation (`4.29 M` params — 8.6× smaller than the original U-Net). Fine-tuning with a conditional 70×70 `PatchGANDiscriminator` (LSGAN) + `L1` + `SoftDice` increases stroke contrast and cuts node count while keeping facial fidelity.
- **6 GB GPU VRAM optimization (`fp16`):** `load_sam()` casts SAM ViT-H to `fp16` (`sam.half()`) before moving to CUDA, runs both SAM and line-art inference under `torch.inference_mode()` + `torch.autocast("cuda", dtype=torch.float16)`, and releases `predictor.reset_image()` + CUDA cache in `finally`. On an RTX 4050 (`5.64 GiB`), steady VRAM drops from OOM (`>5.64 GiB`) to `1.33 GiB` loaded / `2.92 GiB` peak allocated, with `~1.17 s` end-to-end latency.
- **Probability-gated local ridge extraction + pure-NumPy Zhang-Suen:** extracting local ridges (`GaussianBlur + adaptiveThreshold`) gated by model probability prevents solid hair/beard masses from collapsing into a single stick during thinning, and the vectorized NumPy Zhang-Suen implementation guarantees 1-px skeletons even when `opencv-contrib` (`cv2.ximgproc`) is unavailable.
- **Single-pass open-polyline SVG vectorization:** `extract_skeleton_polylines()` prunes redundant 8-connected diagonal edges at L-corners, traces open branches (preserving junction bridges), smooths pixel staircases via Chaikin subdivision, and simplifies with Douglas-Peucker—cutting SVG node count by 50–58% and removing hollow double-pass contours.
- **Additive/subtractive web SAM selection:** `segment_with_points()` runs SAM's image encoder once and replays clicks in chronological order (`label=1` unions via `bitwise_or` so new clicks never erase prior selections; `label=0` subtracts unwanted regions).
- **Decoupled package boundaries:** `models/` has zero training or GUI dependencies; `pipeline/runner.py` is headless (no Tkinter imports); `apps/api.py` uses FastAPI `lifespan`, `asyncio.Lock` + `run_in_threadpool`, and `NoCacheStaticFiles`.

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
├── ANALISIS_TECNICO_MODELOS.md     # Detailed mathematical & empirical architecture analysis (Spanish)
├── src/
│   └── silhouette_svg/
│       ├── config.py               # Settings dataclass, env overrides, automatic checkpoint resolution
│       ├── models/
│       │   ├── unet.py             # Baseline UNet + architecture-aware checkpoint loader
│       │   ├── resnet_unet.py      # ImageNet-pretrained ResNet34UNet with bilinear decoder & skip0
│       │   └── informative_drawings.py # InformativeDrawingsGenerator + 70x70 PatchGANDiscriminator
│       ├── pipeline/
│       │   ├── segmentation.py     # SAM fp16 loader, interactive/point/auto segmentation, letterbox
│       │   ├── transforms.py       # Shared input/output tensor transforms and denormalize
│       │   ├── postprocess.py      # Ridge extraction, cleanup, pure-NumPy Zhang-Suen thinning
│       │   ├── vectorize.py        # Open-polyline skeleton tracer + legacy Potrace SVG writer
│       │   └── runner.py           # Headless end-to-end run_pipeline orchestrator
│       ├── training/
│       │   ├── dataset.py          # SilhouetteDataset and baseline augmentations
│       │   ├── losses.py           # PerceptualLoss (VGG-19), CombinedLoss, SoftDiceLoss, EdgeBCEDiceLoss
│       │   ├── train.py            # Baseline UNet trainer (L1 + Perceptual)
│       │   ├── train_resnet.py     # AMP fp16 ResNet34UNet trainer (BCE + Dice, Boundary F1@3px)
│       │   └── train_informative.py # AMP fp16 Informative Drawings + PatchGAN LSGAN fine-tuner
│       └── apps/
│           ├── api.py              # FastAPI app (lifespan, /health, /api/segment-preview, /api/vectorize)
│           └── desktop.py          # Interactive Tkinter + OpenCV desktop entry point
├── scripts/
│   ├── build_dataset.py            # Assisted SAM labeling tool for paired training data
│   └── download_weights.py         # Downloads official SAM ViT-H checkpoint
├── frontend/
│   ├── index.html                  # Web UI with interactive SAM canvas (Tailwind CSS via CDN)
│   └── app.js                      # Click selection (+/-), live mask preview, API calls, SVG download
└── tests/                          # Unit tests (21 tests across models, pipeline, training, API)
```

---

## Setup

### Prerequisites

- **Python:** 3.10+
- **GPU (recommended):** NVIDIA GPU with CUDA support (fits comfortably on 6 GB VRAM GPUs with `fp16`).
- **Potrace (only needed for legacy `mode="potrace"` vectorization):**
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

1. **SAM ViT-H:** download into `segment_anything/sam_vit_h_4b8939.pth`:
   ```bash
   python scripts/download_weights.py
   ```
2. **Line-art model checkpoint:** `config.py` automatically resolves the first available checkpoint in `checkpoints/`:
   1. `best_model_informative.pth` (`InformativeDrawings + PatchGAN`)
   2. `best_model_resnet34.pth` (`ResNet34UNet`)
   3. `best_model.pth` (legacy `UNet`)

   You can override the active model at any time with `SILHOUETTE_BEST_MODEL_PATH` (for example, to run zero-shot pretrained `checkpoints/informative_drawings_pretrained.pth`).

---

## Usage

### 1. Web UI & REST API

```bash
silhouette-api
# or specify a custom port / model checkpoint
SILHOUETTE_API_PORT=8001 SILHOUETTE_BEST_MODEL_PATH=checkpoints/best_model_informative.pth silhouette-api
```

- Web UI: `http://127.0.0.1:8000` (interactive SAM click canvas with live mask preview: left-click include `+`, right-click exclude `−`, undo/clear, adjust selection, or one-click automatic mode)
- Health check: `GET http://127.0.0.1:8000/health`
- Live mask preview: `POST http://127.0.0.1:8000/api/segment-preview` (`file` + `points` JSON)
- OpenAPI docs (Swagger): `http://127.0.0.1:8000/docs`

Direct API calls:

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

### 3. Desktop mode (interactive OpenCV segmentation)

```bash
silhouette-desktop
```

1. Pick an image in the file dialog.
2. Left-click on regions of the person/object in the OpenCV window (`Z` undo, `S` confirm, `ESC` cancel).
3. Final SVG is written to `outputs/vectorization/<name>.svg`, with debug stages saved under `outputs/`.

### 4. Dataset curation & training

```bash
# Assisted dataset curation with SAM
python scripts/build_dataset.py

# Fine-tune Informative Drawings with conditional PatchGAN (recommended, ~9 min on RTX 4050)
silhouette-train-informative --epochs 60 --batch-size 6

# Train pretrained ResNet34UNet with BCE + Soft Dice (~6 min on RTX 4050)
silhouette-train-resnet --epochs 100 --batch-size 6

# Train baseline UNet from scratch (L1 + VGG-19 Perceptual Loss)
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

- **Dataset scale & hair-density artifacts in fine-tuning:** the current private dataset has 71 unique pairs with mixed stroke styles; dilating standardized targets to `3×3` during fine-tuning can slightly merge dense hair strands into solid blocks compared to zero-shot `Informative Drawings`. Curating a larger, uniform 1–2 px paired dataset (or combining with public portrait sketch datasets such as **APDrawing** / **FS2K**) is the highest-leverage next step.
- **SAM embedding caching for web previews:** `/api/segment-preview` currently re-runs SAM's image encoder on each click (`~0.7 s` on GPU) to keep VRAM minimal; caching the compact `[1, 256, 64, 64]` `fp16` image embedding (`~2 MiB`) per uploaded image hash would make subsequent clicks near-instant (`<20 ms`).
- **Cubic Bézier curve fitting:** `vectorize_skeleton()` emits simplified open polylines (`M`/`L`) after Chaikin smoothing; fitting cubic Bézier curves (`C`) to extracted chains would reduce node counts even further for CNC/laser cutters.
- **Automatic person detection:** automatic mode still uses three vertical center guide points; replacing them with a lightweight detector box prompt into SAM would handle off-center and multi-person photos without manual clicks.
