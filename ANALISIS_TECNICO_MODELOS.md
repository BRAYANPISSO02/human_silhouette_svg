# Análisis Técnico de Modelos y Pipeline — `human_silhouette_svg`

> **Propósito del documento:** Especificación técnica autosuficiente, derivada directamente del código fuente, pesos y experimentos ejecutados sobre el repositorio `human_silhouette_svg` (versión `0.2.0`, rama principal `main` en `62878a3` y rama experimental activa `exp/fidelity-improvements`), preparada como fuente única de verdad para el análisis comparativo de arquitecturas a nivel de maestría (*Tópicos Avanzados de Visión Artificial*).
>
> **Convención de rigor:** Todo parámetro, ecuación, métrica y dimensión proviene del código fuente citado o de mediciones empíricas ejecutadas en PyTorch sobre el hardware local (`NVIDIA GeForce RTX 4050 Laptop GPU`, `5.64 GiB` VRAM). Cuando un dato no puede determinarse de forma verificable en el repositorio ni en sus artefactos locales, se declara explícitamente como **`NO DISPONIBLE EN EL REPOSITORIO`**.

---

## 1. Resumen del sistema

### 1.1 Formulación del problema
El sistema resuelve una tarea de **traducción de imagen a gráficos vectoriales (*photo-to-SVG line-art*)** centrada en figuras humanas y objetos seleccionados por el usuario: dada una fotografía RGB arbitraria $I \in \{0,\dots,255\}^{H \times W \times 3}$, genera un archivo vectorial SVG apto para corte/grabado láser, *plotting* o ilustración digital (`src/silhouette_svg/pipeline/runner.py → run_pipeline`).

El pipeline descompone el problema en **cuatro etapas secuenciales**:
1. **Segmentación del sujeto** con *Segment Anything Model* (SAM ViT-H en `fp16` sobre CUDA) en modo automático, escritorio interactivo o selección web interactiva por clics aditivos/sustractivos + *letterbox* a $512 \times 512$.
2. **Traducción imagen RGB segmentada $\to$ mapa de trazos** mediante uno de **tres modelos soportados con auto-detección de checkpoint** (`src/silhouette_svg/models/unet.py → load_unet_model`):
   - **Baseline (`UNet`, `output_mode="tanh"`):** U-Net desde cero (`36.96 M` params, $L_1 + 0.1\,\mathcal{L}_{\text{VGG19}}$).
   - **Experimento 1 (`ResNet34UNet`, `output_mode="logits"`):** U-Net con *encoder* ResNet-34 preentrenado en ImageNet + *decoder* bilineal + `skip0` a $512^2$ (`24.54 M` params, `BCEWithLogits + SoftDice`).
   - **Experimento 2 (`InformativeDrawingsGenerator`, `output_mode="prob"`):** generador de *Informative Drawings* (Chan et al., CVPR 2022, `4.29 M` params) evaluado tanto en *zero-shot* como en *fine-tuning* con discriminador condicional **PatchGAN 70×70 (LSGAN)**.
3. **Postprocesado clásico:** extracción de crestas locales acotadas por probabilidad (`GaussianBlur + adaptiveThreshold`) o estiramiento `p1–p99` (modelo legacy), filtrado por componentes conexas, cierre morfológico y esqueletización **Zhang-Suen** (`cv2.ximgproc` o implementación vectorizada en NumPy puro).
4. **Vectorización SVG:** dos modos seleccionables (`src/silhouette_svg/pipeline/vectorize.py → vectorize`):
   - `mode="skeleton"` (por defecto para modelos `prob`/`logits`): trazado de grafo del esqueleto de 1 px con poda de diagonales redundantes + suavizado Chaikin + Douglas-Peucker, emitiendo **polilíneas abiertas (`M ... L ...` sin `Z`)** sin doble pasada.
   - `mode="potrace"` (legacy para modelo `tanh`): suavizado raster `potrace --pgm` + `cv2.findContours` + `approxPolyDP`, emitiendo polígonos cerrados (`M ... L ... Z`).

### 1.2 Flujo de tensores extremo a extremo

```text
Entrada: Fotografía RGB/BGR (archivo o buffer HTTP)
         I_bgr ∈ uint8[H, W, 3]
         │
         ▼  [Etapa 1: Segmentación SAM ViT-H (fp16 en CUDA) + Preprocesado]
            (src/silhouette_svg/pipeline/segmentation.py → preprocess)
         ├─ SAM ResizeLongestSide(1024) + pad  → x_sam ∈ fp16[1, 3, 1024, 1024]
         ├─ SAM ImageEncoderViT (patch 16)     → emb   ∈ fp16[1, 256, 64, 64]
         ├─ SAM MaskDecoder (multimask=True)   → masks ∈ bool[3, H, W], scores ∈ fp32[3]
         ├─ Modo web/escritorio: unión/resta secuencial (bitwise_or / bitwise_and ~mask)
         │  Modo automático: 3 puntos centrales en una sola llamada conjunta
         ├─ Bitwise AND + Letterbox 512×512    → I_512 ∈ uint8[512, 512, 3] (BGR→RGB)
         └─ input_transform (ToTensor + Norm)  → X ∈ fp32[1, 3, 512, 512] ∈ [-1, 1]
         │
         ▼  [Etapa 2: Traducción Imagen → Line-Art (fp16 autocast en CUDA)]
            (src/silhouette_svg/models/{unet,resnet_unet,informative_drawings}.py)
         ├─ Legacy UNet:                Ŷ ∈ [-1, 1]   [1, 1, 512, 512] (output_mode="tanh")
         ├─ ResNet34UNet:               Ŷ ∈ (-∞, +∞)  [1, 1, 512, 512] (output_mode="logits")
         └─ InformativeDrawingsGen:     Ŷ ∈ [0, 1]    [1, 1, 512, 512] (output_mode="prob")
         │
         ▼  [Etapa 3: Postprocesado Clásico + Esqueletización Zhang-Suen]
            (src/silhouette_svg/pipeline/postprocess.py → postprocess)
         ├─ (logits/prob) GaussianBlur(3×3) + adaptiveThreshold(15, -8) ∩ (P ≥ t)
         │  (tanh legacy) denormalize → stretch p1..p99 → adaptiveThreshold(31, -5)
         ├─ Connected Components (área ≥ 10 ó 25 px) + Cierre elíptico 3×3
         └─ thin_binary (ximgproc o Zhang-Suen NumPy) → B ∈ uint8[512, 512] ∈ {0, 255}
         │
         ▼  [Etapa 4: Vectorización SVG]
            (src/silhouette_svg/pipeline/vectorize.py → vectorize)
         ├─ (skeleton) Grafo 8-vecinos sin diagonales redundantes → Chaikin → approxPolyDP(ε=1.2)
         │             → <svg viewBox="0 0 512 512"> trazados abiertos M/L (y Z solo en lazos puros)
         └─ (potrace)  255-B → potrace --pgm → threshold(127) → findContours → approxPolyDP(0.0015·P)
                       → <svg viewBox="0 0 512 512"> contornos cerrados M/L/Z
```

---

## 2. Etapa 1 – Segmentación (SAM ViT-H)

### 2.1 Variante exacta, arquitectura, parámetros y optimización VRAM (`fp16`)
Carga implementada en `src/silhouette_svg/pipeline/segmentation.py → load_sam()`, instanciando `sam_model_registry["vit_h"]` (`segment_anything/build_sam.py → build_sam_vit_h`, `_build_sam`).

- **Checkpoint:** `segment_anything/sam_vit_h_4b8939.pth`, tamaño en disco: `2,564,550,879` bytes (`2.388 GiB` / `2.565 GB`).
- **Conteo exacto de parámetros (verificado en PyTorch):**

| Submódulo SAM (`segment_anything/build_sam.py → _build_sam`) | Configuración exacta | Parámetros exactos | % |
| :--- | :--- | :---: | :---: |
| `image_encoder` (`ImageEncoderViT`) | `depth=32`, `embed_dim=1280`, `num_heads=16`, `mlp_ratio=4`, `patch_size=16`, `img_size=1024`, `window_size=14`, `global_attn_indexes=[7, 15, 23, 31]`, `out_chans=256` | `637,026,048` | 99.37% |
| `prompt_encoder` (`PromptEncoder`) | `embed_dim=256`, `image_embedding_size=(64, 64)`, `mask_in_chans=16` | `6,220` | 0.001% |
| `mask_decoder` (`MaskDecoder`) | `TwoWayTransformer(depth=2, dim=256, mlp=2048, heads=8)`, `num_multimask_outputs=3`, `iou_head_depth=3` | `4,058,340` | 0.63% |
| **Total SAM ViT-H** | `mask_threshold=0.0`, `pixel_mean=[123.675, 116.28, 103.53]`, `pixel_std=[58.395, 57.12, 57.375]` | **`641,090,608`** | **100%** |

- **Optimización de VRAM en GPU (`segmentation.py → load_sam`, `_sam_inference_context`, `_release_cuda_cache`):**
  - En `float32`, SAM ViT-H (`2.39 GiB` pesos) + activaciones de atención global a $1024^2$ provocaba *CUDA Out of Memory* en GPUs de 6 GB (`5.64 GiB` utilizables en RTX 4050).
  - En `load_sam()`, cuando `target_device.type == "cuda"` se ejecuta `sam.half()` **antes** de `sam.to(device)`, reduciendo el peso en VRAM a `~1.20 GiB`, y todas las llamadas `set_image`/`predict` corren dentro de `torch.inference_mode()` + `torch.autocast("cuda", dtype=torch.float16)`, liberando `predictor.reset_image()` + `torch.cuda.empty_cache()` en un bloque `finally`.
  - **Medición real en RTX 4050 (`5.64 GiB`):** VRAM tras cargar SAM (`fp16`) + U-Net = **`1.33 GiB` asignados / `1.45 GiB` reservados**; pico durante inferencia completa = **`2.92 GiB` asignados / `4.36 GiB` reservados**; latencia total sobre `prueba.jpg` (`612×408`) = **`1.17 s`**.

### 2.2 Modos de segmentación (automático, escritorio y web interactivo)
Implementados en `src/silhouette_svg/pipeline/segmentation.py`:

| Modo / Función | Cómo opera exactamente | Prompts y combinación de máscaras | Limpieza morfológica |
| :--- | :--- | :--- | :--- |
| **Web interactivo (`segment_with_points`)** | Recibe clics secuenciales `(x, y, label)` desde `/api/segment-preview` o `/api/vectorize`. Ejecuta `set_image` **una sola vez** y reproduce cada clic en orden cronológico. | Cada clic corre `predict(point_coords=[[x, y]], point_labels=[1], multimask_output=True)`: si `label==1` **suma** (`bitwise_or`), garantizando monotonía aditiva $M_t = M_{t-1} \cup \Delta M_t$; si `label==0` **resta** (`bitwise_and(M, ~ΔM)`). | Por región: `clean_mask(k=5)`; final: `clean_mask(k=7)` (`CLOSE` + `OPEN`, kernel de unos). |
| **Escritorio interactivo (`segment_person_interactive`)** | Ventana OpenCV (`display_size=800`). Controles: clic izquierdo (sumar), `Z` (deshacer), `S` (confirmar), `ESC` (cancelar). | Pila `masks_stack` de clics positivos (`label=1`) combinados con `combine_masks` (`bitwise_or`). No soporta puntos negativos. | Por clic: `k=5`; combinación final: `k=7`. |
| **Automático headless (`segment_person_automatic`)** | Usado cuando no se pasan `points` y `interactive=False`. | 3 puntos positivos fijos en una sola llamada conjunta: `[(w//2, h//2), (w//2, h//3), (w//2, 2*(h//3))]`, `labels=[1, 1, 1]`, `multimask_output=True`, elige `argmax(scores)`. | `clean_mask(k=7)`. |

### 2.3 Remoción de fondo, *letterbox* y normalización
En `src/silhouette_svg/pipeline/segmentation.py → apply_mask`, `resize_image` y `transforms.py → input_transform`:
1. `apply_mask`: `cv2.bitwise_and(image_bgr, image_bgr, mask=mask)` fija el fondo a `(0, 0, 0)`.
2. `resize_image` (`TARGET_SIZE = 512`): $s = \min(512/W, 512/H)$, $W' = \lfloor W s \rfloor$, $H' = \lfloor H s \rfloor$, interpolación `cv2.INTER_AREA`, centrado sobre lienzo negro `512×512` con `x_offset = (512 - W') // 2`, `y_offset = (512 - H') // 2`.
3. `input_transform`: `BGR → RGB` $\to$ `ToTensor()` $\to$ `Normalize(mean=0.5, std=0.5)` $\implies X \in [-1, 1]^{3 \times 512 \times 512}$.

### 2.4 Limitaciones remanentes de la Etapa 1
- El modo automático sigue dependiendo de 3 puntos centrales fijos (falla en sujetos descentrados o múltiples personas).
- En la vista previa web (`/api/segment-preview`), cada nuevo clic vuelve a ejecutar el encoder `set_image` porque se libera la caché por seguridad de VRAM (`~0.7 s` por clic en GPU en lugar de `~5 ms` si se cacheara el embedding `[1, 256, 64, 64]` de `~2 MiB`).
- Costo desproporcionado del backbone ViT-H (`641M` params) para segmentación binaria frente a MobileSAM / FastSAM / SAM ViT-B.

---

## 3. Etapa 2 – Modelos de traducción Imagen → Line-Art (núcleo de IA)

El repositorio actual (`exp/fidelity-improvements`) implementa y compara **tres arquitecturas** bajo una interfaz unificada en `src/silhouette_svg/models/`.

### 3.1 Comparativa arquitectónica y de complejidad (entrada `512×512`, $B=1$)

| Arquitectura (`src/silhouette_svg/models/`) | Preentrenamiento | Modo de salida | Parámetros exactos | Buffers | Checkpoint en disco | MACs (`512²`) | FLOPs (`2×MACs`) | Activaciones hoja (`fp32`, $B=1$) | Campo receptivo teórico |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`UNet`** (`unet.py`) | Ninguno (desde cero) | `tanh` (`[-1, 1]`) | `36,957,313` | `11,794` | `141.06 MiB` (`best_model.pth`) | `240.170 G` | `480.340 G` | `1,736.00 MiB` | `215 × 215 px` |
| **`ResNet34UNet`** (`resnet_unet.py`) | ImageNet-1K (`ResNet34_Weights.IMAGENET1K_V1`) | `logits` (`(-∞, +∞)`) | `24,541,121` (`21.28 M` enc + `3.26 M` dec) | `19,382` | `93.79 MiB` (`best_model_resnet34.pth`) | **`46.079 G`** | **`92.158 G`** | **`841.00 MiB`** | $> 512 \times 512$ px (`stride=32`) |
| **`InformativeDrawingsGenerator`** (`informative_drawings.py`) | **Line-Art** (`lllyasviel/Annotators/sk_model.pth`, Chan et al. CVPR 2022) | `prob` (`[0, 1]`) | **`4,290,945`** | `0` | **`16.38 MiB`** (`best_model_informative.pth`) | `80.757 G` | `161.514 G` | `1,033.60 MiB` | `73 × 73 px` |
| **`PatchGANDiscriminator`** *(solo entrenamiento)* (`informative_drawings.py`) | Ninguno (desde cero) | Logits de parches `[1, 1, 62, 62]` | `2,764,865` | `0` | No persistido | `12.929 G` | `25.858 G` | `91.27 MiB` | `70 × 70 px` (`stride=8`) |

### 3.2 Detalle capa por capa — Arquitectura A: `UNet` baseline (`src/silhouette_svg/models/unet.py`)
- Bloques: `ConvBlock` = $2\times(\text{Conv3×3, } s=1, p=1, \text{bias=False} \to \text{BatchNorm2d} \to \text{ReLU})$; `EncoderBlock` = `ConvBlock + MaxPool2d(2, 2)`; `DecoderBlock` = `ConvTranspose2d(in, in, k=2, s=2, bias=True)` (**sin reducir canales** $\implies$ concatenación de $3\times$ canales: `1536`, `768`, `384`, `192`, lo que agrega `+5.9M` params y `+38.65 GMACs` frente a la U-Net clásica) + `ConvBlock`; salida `Conv1×1(64→1) + Tanh`.
- Desglose exacto (`36,957,313` params entrenables, `240.170 GMACs`):

| Bloque (`unet.py`) | Operación | Canales ($C_{\text{in}}\!\to\!C_{\text{out}}$) | Salida ($H\times W$) | Parámetros entrenables | MACs ($B=1$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `enc1` | 2×(Conv3×3+BN+ReLU) + MaxPool(2) | $3 \to 64 \to 64$ | $512^2 \to 256^2$ | `38,848` | `10.184 G` |
| `enc2` | 2×(Conv3×3+BN+ReLU) + MaxPool(2) | $64 \to 128 \to 128$ | $256^2 \to 128^2$ | `221,696` | `14.529 G` |
| `enc3` | 2×(Conv3×3+BN+ReLU) + MaxPool(2) | $128 \to 256 \to 256$ | $128^2 \to 64^2$ | `885,760` | `14.512 G` |
| `enc4` | 2×(Conv3×3+BN+ReLU) + MaxPool(2) | $256 \to 512 \to 512$ | $64^2 \to 32^2$ | `3,540,992` | `14.504 G` |
| `bottleneck` | 2×(Conv3×3+BN+ReLU) | $512 \to 1024 \to 1024$ | $32^2$ | `14,159,872` | `14.500 G` |
| `dec4` | ConvT(1024→1024) + cat(`skip4`) + ConvBlock | $1536 \to 512 \to 512$ | $64^2$ | `13,634,560` | `42.958 G` |
| `dec3` | ConvT(512→512) + cat(`skip3`) + ConvBlock | $768 \to 256 \to 256$ | $128^2$ | `3,409,408` | `42.966 G` |
| `dec2` | ConvT(256→256) + cat(`skip2`) + ConvBlock | $384 \to 128 \to 128$ | $256^2$ | `852,736` | `42.983 G` |
| `dec1` | ConvT(128→128) + cat(`skip1`) + ConvBlock | $192 \to 64 \to 64$ | $512^2$ | `213,376` | `43.017 G` |
| `output_conv` + `tanh` | Conv1×1(bias=True) + Tanh | $64 \to 1$ | $512^2$ | `65` | `0.017 G` |
| **Total `UNet`** | **23 conv/deconv + 18 BN** | — | — | **`36,957,313`** | **`240.170 G`** |

Verificación de checkpoint `best_model.pth`: $36{,}957{,}313\times 4 + 11{,}776\times 4 + 18\times 8 = 147{,}876{,}500\text{ B} = 141.03\text{ MiB}$ (en disco: `141.06 MiB`); checkpoints con Adam (`checkpoint_epoch_{5..25}.pth`): `423.08 MiB` ($\approx 3\times$).

### 3.3 Detalle arquitectónico — Arquitectura B: `ResNet34UNet` (`src/silhouette_svg/models/resnet_unet.py`)
- Normalización ImageNet interna a partir de la entrada `[-1, 1]`: $X_{\text{imgnet}} = ((X+1)/2 - \mu_{\text{IN}})/\sigma_{\text{IN}}$.
- **Skip de resolución completa (`skip0`):** `ConvBlock(3 → 32)` a $512 \times 512$ para evitar la pérdida de precisión de 1–2 px causada por el `stride=2` inicial de ResNet-34.
- **Encoder preentrenado (`21,284,672` params):** `enc0` (`conv1+bn1+relu`, $256^2$, 64 ch), `enc1` (`maxpool+layer1`, $128^2$, 64 ch), `enc2` (`layer2`, $64^2$, 128 ch), `enc3` (`layer3`, $32^2$, 256 ch), `enc4` (`layer4`, $16^2$, 512 ch).
- **Decoder bilineal (`UpBlock`, `3,256,449` params junto con `skip0`):** 5 bloques `Upsample(scale_factor=2, mode="bilinear", align_corners=False) + concat(skip) + ConvBlock` (`dec4: 512+256→256`, `dec3: 256+128→128`, `dec2: 128+64→64`, `dec1: 64+64→64`, `dec0: 64+32→32`) + `Conv1×1(32 → 1)` sin activación (logits).
- **Reducción de cómputo:** `46.079 GMACs` (`92.158 GFLOPs`) — **$5.2\times$ menos cómputo** y **$34\%$ menos parámetros** que la `UNet` baseline, eliminando artefactos de tablero de ajedrez.

### 3.4 Detalle arquitectónico — Arquitectura C: `InformativeDrawingsGenerator` + `PatchGANDiscriminator` (`src/silhouette_svg/models/informative_drawings.py`)
- **`InformativeDrawingsGenerator` (`4,290,945` params, `80.757 GMACs`, `0` buffers):**
  - `model0`: `ReflectionPad2d(3) → Conv7×7(3→64) → InstanceNorm2d → ReLU` ($512^2$).
  - `model1`: `Conv3×3(64→128, s=2) → IN → ReLU` ($256^2$) $\to$ `Conv3×3(128→256, s=2) → IN → ReLU` ($128^2$).
  - `model2`: **3 bloques residuales** `ResidualBlock(256)` (`ReflectionPad(1) → Conv3×3 → IN → ReLU → ReflectionPad(1) → Conv3×3 → IN`, suma residual) a resolución $128^2$.
  - `model3`: `ConvTranspose2d(256→128, k=3, s=2, p=1, out_p=1) → IN → ReLU` ($256^2$) $\to$ `ConvTranspose2d(128→64, k=3, s=2, p=1, out_p=1) → IN → ReLU` ($512^2$).
  - `model4`: `ReflectionPad2d(3) → Conv7×7(64→1) → Sigmoid` ($512^2$).
  - Conversión interna de entrada `[-1, 1] → [0, 1]` y polaridad invertida (`1.0 - raw`, porque los pesos *upstream* producen `0 = trazo tinta`, `1 = papel blanco`), devolviendo probabilidad de trazo $P \in [0, 1]$ (`1 = trazo`).
  - Campo receptivo teórico (ruta más profunda): $7 + 2\cdot 1 + 2\cdot 2 + 6\cdot(2\cdot 4) + 2\cdot 2 + 2\cdot 1 + 6\cdot 1 = \mathbf{73 \times 73\text{ px}}$.
- **`PatchGANDiscriminator` (`2,764,865` params, `12.929 GMACs`, solo entrenamiento):**
  - Discriminador condicional (Isola et al., CVPR 2017): recibe `[input_rgb, line_art]` de 4 canales (`[B, 4, 512, 512]`), 5 capas `Conv4×4` (canales `4→64→128→256→512→1`, strides `2, 2, 2, 1, 1`, `InstanceNorm2d` + `LeakyReLU(0.2)`), salida de grilla de parches `[B, 1, 62, 62]` con campo receptivo exacto **$70 \times 70\text{ px}$** (`stride` acumulado $= 8$).

---

## 4. Entrenamiento

El repositorio contiene **tres pipelines de entrenamiento**: el original (`src/silhouette_svg/training/train.py`), el de `ResNet34UNet` (`train_resnet.py`) y el de `InformativeDrawings + PatchGAN` (`train_informative.py`).

### 4.1 Dataset y auditoría empírica (`data/` y `scripts/build_dataset.py`)
- **Construcción (`scripts/build_dataset.py`):** utiliza SAM interactivo para recortar la persona de `data/input_segmentation/foto{N}.png` y la empareja con un objetivo preexistente en `data/output_segmentation/foto{N}.png`. El origen/herramienta que generó los line-arts objetivo es **`NO DISPONIBLE EN EL REPOSITORIO`**.
- **Auditoría empírica sobre los 72 pares locales (`data/input_train/` y `data/output_train/`):**
  - Resolución uniforme `512×512`, modo `RGB` en disco (incluso `output_train`, con `254–256` niveles continuos de luminancia).
  - **Desbalance extremo:** píxeles de trazo ($>127$): **media `4.82%`**, **mediana `3.89%`** (mín `0.79%`, máx `12.92%`) vs. **`95.18%` fondo negro** ($\approx 19.7 : 1$).
  - **Defectos estructurales detectados mediante inspección visual y cuantitativa:**
    1. *Marcos rectangulares blancos* en el borde exterior de numerosos targets (`imagen_1.png`, `imagen_10.png`, `imagen_15.png`, `imagen_35.png`, `imagen_60.png`, `imagen_70.png`), generando hasta `12.0%` de trazos fuera de la silueta de entrada (`imagen_64`, `imagen_8`, `imagen_57`).
    2. *Inconsistencia severa de grosor/estilo* entre etiquetas: trazos ultra-finos de ~1 px (`imagen_60`, `imagen_61`) mezclados con trazos gruesos de 3–5 px y rellenos (`imagen_15`, `imagen_70`).
    3. *Duplicado prácticamente exacto:* `imagen_11.png` y `imagen_30.png` (`MAE = 0.04` a `64×64`).
    4. *Desajustes de recorte:* `imagen_40.png` contiene una bandeja blanca no dibujada en el target; `imagen_20.png` conserva pasto sin segmentar; `imagen_50.png` está en blanco y negro.
  - **`data/input_val/` y `data/output_val/`:** `input_val/` tiene 13 PNGs (`imagen_73..85`, sin solapamiento de nombre con train) + 4 archivos ajenos (`GUIA_PMBok.pdf`, `images.jpg`, `prueba.jpg`, `prueba2.jpg`); **`data/output_val/` es `NO DISPONIBLE EN EL REPOSITORIO`**.
- **Limpieza al vuelo en `train_resnet.py` y `train_informative.py` (`load_cleaned_pairs`, `clean_and_standardize_target`):** sin modificar los archivos originales, descarta `imagen_30.png`, enmascara los targets con la silueta de entrada dilatada (`19×19`) para borrar marcos rectangulares, binariza ($\ge 65$), esqueletiza con Zhang-Suen y dilata uniformemente (`MORPH_ELLIPSE 3×3`), dividiendo determinísticamente (`seed=42`, `85/15`) en **`60` pares de entrenamiento y `11` de validación**.

### 4.2 Aumentación de datos
- **Pipeline original (`training/dataset.py → build_train_augmentation`):** `A.Rotate(±10°, p=0.5)`, `A.Affine(scale=(0.9, 1.1), translate=±5%, p=0.5)`, `A.RandomBrightnessContrast(±0.15, p=0.5)`. Sin `HorizontalFlip`.
- **Pipeline mejorado (`training/train_resnet.py → build_rich_augmentation`, usado también en `train_informative.py`):** aplicado sincronizadamente solo a train (`augmentation=None` en validación):
  - `A.HorizontalFlip(p=0.5)`
  - `A.Rotate(limit=15, border_mode=BORDER_CONSTANT, fill=0, fill_mask=0, p=0.6)`
  - `A.Affine(scale=(0.85, 1.15), translate_percent=(-0.06, 0.06), border_mode=BORDER_CONSTANT, fill=0, fill_mask=0, p=0.6)`
  - `A.RandomBrightnessContrast(0.2, 0.2, p=0.6)`
  - `A.HueSaturationValue(hue=10, sat=20, val=15, p=0.4)`

### 4.3 Funciones de pérdida (formulación matemática)

1. **Baseline `CombinedLoss` (`training/losses.py → PerceptualLoss`, `CombinedLoss`):**
   $$\mathcal{L}_{\text{combined}}(\hat{Y}, Y) = \frac{1}{BHW}\|\hat{Y} - Y\|_1 + \lambda\,\frac{1}{B C_f H_f W_f}\|\phi_{16}(\hat{Y}_{\text{vgg}}) - \phi_{16}(Y_{\text{vgg}})\|_1, \quad \lambda = 0.1$$
   donde $\phi_{16}$ son las primeras 16 capas congeladas de `vgg19(IMAGENET1K_V1).features[:16]` hasta `relu3_3` (`1,735,488` params congelados, salida `[B, 256, 128, 128]`), con $\hat{Y}_{\text{vgg}} = ((\text{repeat}_3(\hat{Y}) + 1)/2 - \mu_{\text{IN}})/\sigma_{\text{IN}}$.

2. **`ResNet34UNet` — `EdgeBCEDiceLoss` (`training/losses.py → SoftDiceLoss`, `EdgeBCEDiceLoss`):**
   Dados logits $Z \in \mathbb{R}^{B\times 1\times H\times W}$, $P = \sigma(Z) \in (0, 1)$ y objetivo binario $T \in \{0, 1\}^{B\times 1\times H\times W}$:
   $$\mathcal{L}_{\text{BCE}}(Z, T) = -\frac{1}{BHW}\sum \Big[ w_+ \, T \log \sigma(Z) + (1 - T)\log(1 - \sigma(Z)) \Big], \quad w_+ = 10.0$$
   $$\mathcal{L}_{\text{Dice}}(Z, T) = 1 - \frac{1}{B}\sum_{b=1}^{B} \frac{2\sum_{y,x} P_{b,y,x} T_{b,y,x} + 1}{\sum_{y,x} P_{b,y,x} + \sum_{y,x} T_{b,y,x} + 1}$$
   $$\mathcal{L}_{\text{edge}}(Z, T) = 1.0 \cdot \mathcal{L}_{\text{BCE}}(Z, T) + 1.5 \cdot \mathcal{L}_{\text{Dice}}(Z, T)$$

3. **`InformativeDrawings + PatchGAN` (`training/train_informative.py → train_informative_patchgan`):**
   Con generador $G(X) = P \in [0, 1]$ y discriminador PatchGAN condicional $D(X, Y) \in \mathbb{R}^{B\times 1\times 62\times 62}$ bajo **Least-Squares GAN (LSGAN)**:
   $$\mathcal{L}_D = \frac{1}{2}\,\mathbb{E}\!\left[\|D(X, T) - \mathbf{1}\|_2^2\right] + \frac{1}{2}\,\mathbb{E}\!\left[\|D(X, G(X)) - \mathbf{0}\|_2^2\right]$$
   $$\mathcal{L}_G = 5.0\,\|G(X) - T\|_1 + 1.5\,\mathcal{L}_{\text{Dice}}(G(X), T) + 0.05\,\mathbb{E}\!\left[\|D(X, G(X)) - \mathbf{1}\|_2^2\right]$$

### 4.4 Configuración y resultados de las tres corridas de entrenamiento

| Aspecto | Corrida 1: `UNet` baseline (`train.py`, pre-refactor) | Corrida 2: `ResNet34UNet` (`train_resnet.py`) | Corrida 3: `InformativeDrawings + PatchGAN` (`train_informative.py`) |
| :--- | :--- | :--- | :--- |
| **Optimizador** | `Adam(lr=1e-3, β=(0.9, 0.999), wd=0)` | `AdamW(lr_enc=1e-4, lr_dec=5e-4, wd=1e-4)` | `Adam(lr_G=5e-5, lr_D=1e-4, β=(0.5, 0.999))` |
| **Scheduler** | `ReduceLROnPlateau(factor=0.1, patience=4)` *(en corrida previa era `patience=10` con `early_stopping=5`)* | `CosineAnnealingLR(T_max=100, eta_min=1e-6)` | `CosineAnnealingLR(T_max=60, eta_min=5e-6)` |
| **AMP `fp16` / Grad clipping** | No / No | Sí (`GradScaler`) / `clip_grad_norm_(1.0)` | Sí (`GradScaler`) / `clip_grad_norm_(1.0)` |
| **Batch size / Épocas** | `8` / `500` máx. (checkpoints guardados hasta ep 25) | `6` / `100` | `6` / `60` |
| **Tiempo real y hardware** | `NO DISPONIBLE EN EL REPOSITORIO` | **`373.5 s` (6m 24s)** en RTX 4050 | **`534.1 s` (9m 04s)** en RTX 4050 |
| **Mejor resultado en validación (`n=11`)** | `val_loss`: `NO DISPONIBLE EN EL REPOSITORIO` (train loss ep 5→25: `0.416 → 0.236`; sobre 4 muestras de *train* dio `Dice=0.24–0.41`, `F1@3px=0.70–0.79`) | **`val_F1@3px = 0.894`**, **`val_Dice = 0.594`** @ época 59 (`val_loss: 2.405 → 1.315`) | Zero-shot: `Dice=0.360`, `F1@3px=0.807` $\to$ **Fine-tuned: `val_F1@3px = 0.859`**, **`val_Dice = 0.565`** @ época 15 (`D=0.24` en equilibrio LSGAN) |

### 4.5 Análisis crítico del entrenamiento
- **Colapso a negro resuelto:** el baseline `UNet + Tanh + L1` colapsaba a `p99 = 10–18 / 255` por el desbalance `19.7:1`; tanto `ResNet34UNet` (`BCE+Dice`) como `InformativeDrawings + PatchGAN` alcanzan `p99 = 251–255 / 255`.
- **Diferencia entre métrica píxel (`F1@3px`) y fidelidad visual en retratos:** `ResNet34UNet` logró mayor `val_F1@3px` (`0.894` vs `0.859`), pero `InformativeDrawings` —al estar preentrenado específicamente en *line-art* y no en clasificación ImageNet— produce rostros, cabellos y manos visualmente superiores en fotos no vistas.
- **Sobreajuste temprano del PatchGAN en 60 pares:** `InformativeDrawings + PatchGAN` alcanzó su pico de generalización en la época `15` (`val_F1@3px = 0.859`, `D ≈ 0.24`); a partir de la época 30 el discriminador comenzó a dominar (`D: 0.21 → 0.11`) y `val_F1@3px` descendió a `0.835`. Además, dilatar los targets a `3×3` en zonas de cabello denso causó que el *fine-tuning* engrosara el pelo en bloques sólidos (generando pequeñas texturas celulares tras `adaptiveThreshold`), fenómeno ausente en *Informative Drawings zero-shot*.

---

## 5. Etapa 3 – Postprocesado clásico

Implementada en `src/silhouette_svg/pipeline/postprocess.py → postprocess()`, `thin_binary()`, `zhang_suen_thinning()`.

| Paso | Camino moderno (`output_mode ∈ {"logits", "prob"}`) | Camino legacy (`output_mode = "tanh"`) | Complejidad ($N=512^2$) |
| :--- | :--- | :--- | :---: |
| **3.1 Conversión a `[0, 255]`** | `probs = sigmoid(Z)` (si `logits`) o directo `P` (si `prob`) $\to$ `uint8` | `denormalize` + estiramiento de contraste `p1..p99` ($\varepsilon=10^{-8}$) | $O(N)$ |
| **3.2 Binarización / extracción de crestas** | `GaussianBlur(3×3)` + `adaptiveThreshold(block=15, C=-8)` intersectado con puerta de probabilidad `prob_u8 >= round(t * 255)` (`t = 0.35` por defecto; `0.16` en zero-shot). Evita que masas sólidas de pelo colapsen a un solo segmento. | `cv2.adaptiveThreshold(GAUSSIAN_C, block=31, C=-5)` | $O(N \cdot b)$ |
| **3.3 Filtrado de ruido** | `connectedComponentsWithStats(connectivity=8)`, `min_area = 10` px | `connectedComponentsWithStats(connectivity=8)`, `min_area = 25` px | $O(N\,\alpha(N))$ |
| **3.4 Cierre morfológico** | `MORPH_CLOSE` con `MORPH_ELLIPSE (3, 3)` | `MORPH_CLOSE` con `MORPH_ELLIPSE (3, 3)` + chequeo de polaridad `mean > 127` | $O(N \cdot k^2)$ |
| **3.5 Esqueletización** | `thin_binary`: usa `cv2.ximgproc.thinning` si existe, o **fallback vectorizado en NumPy puro de Zhang-Suen** (`zhang_suen_thinning`, `max_iterations=100`). Garantiza esqueletos de 1 px sin depender de `opencv-contrib`. | Igual (`thin_binary`) | $O(t \cdot N)$ |

---

## 6. Etapa 4 – Vectorización

Implementada en `src/silhouette_svg/pipeline/vectorize.py`. Soporta dos modos:

### 6.1 Modo `skeleton` (nuevo por defecto para modelos `prob`/`logits` — `vectorize_skeleton`, `extract_skeleton_polylines`)
1. Garantiza esqueleto de 1 px (`thin_binary`).
2. **Construcción del grafo de esqueleto con poda de diagonales redundantes:** para cada píxel activo $(r, c)$ y vecino diagonal $(r+\Delta r, c+\Delta c)$, se omite la arista diagonal si existe un paso ortogonal de 4 vecinos $((r+\Delta r, c) \in F \lor (r, c+\Delta c) \in F)$. Esto elimina los triángulos falsos de grado 3 en esquinas en "L" (redujo el conteo de trazados de `~3,000` micro-segmentos a `~170–360` cadenas continuas).
3. **Extracción de cadenas abiertas y lazos cerrados:** recorre aristas desde nodos de grado $\neq 2$ (extremos y bifurcaciones) hacia cadenas abiertas; conserva siempre puentes entre dos bifurcaciones (`deg ≥ 3`) para evitar micro-cortes y filtra espolones cortos (`len < min_points`, `min_points = 5`); luego recorre lazos puros de grado 2 (`closed=True`).
4. **Suavizado Chaikin (`_chaikin_smooth`, `passes=1`):** suaviza el escalonado discreto de píxeles manteniendo fijos los extremos en cadenas abiertas: $Q_i = \frac{3}{4}P_i + \frac{1}{4}P_{i+1},\; R_i = \frac{1}{4}P_i + \frac{3}{4}P_{i+1}$.
5. **Simplificación Douglas-Peucker (`cv2.approxPolyDP`):** $\varepsilon = 1.2\text{ px}$ fijo (`closed=is_closed`).
6. **Serialización SVG (`polyline_to_svg_path`, `save_svg`):** `stroke-width="1.2"`, emite **`M x0 y0 L x1 y1 ...`** (sin `Z` en trazos abiertos $\implies$ **cero doble pasada de láser** y reducción del **49% al 58%** de nodos totales frente al pipeline anterior).

### 6.2 Modo `potrace` (legacy — `vectorize(..., mode="potrace")`)
- Invierte el bitmap (`255 - B`), ejecuta `potrace --pgm` dentro de un `tempfile.TemporaryDirectory()` aislado, re-umbraliza a `127`, extrae contornos cerrados (`cv2.findContours`, `RETR_LIST`), filtra `cv2.contourArea < 8.0` y simplifica con $\varepsilon_k = 0.0015 \cdot P_k$, escribiendo polígonos cerrados `M/L/Z`.
- *Limitación persistente en ambos modos:* las curvas SVG se serializan como segmentos rectos `L` en vez de curvas Bézier cúbicas `C`.

---

## 7. Inferencia y despliegue

- **Orquestación (`src/silhouette_svg/pipeline/runner.py → run_pipeline`):** completamente *headless*, auto-adapta postprocesado (`output_mode`, `default_prob_threshold`) y vectorización (`skeleton` vs `potrace`) según el modelo cargado, con `torch.inference_mode()` + `torch.autocast("cuda", dtype=torch.float16)` y `torch.cuda.empty_cache()`.
- **Selección automática de pesos (`src/silhouette_svg/config.py → Settings.best_model_path`):** respeta `SILHOUETTE_BEST_MODEL_PATH`; si no está definida, busca en orden `best_model_informative.pth` $\to$ `best_model_resnet34.pth` $\to$ `best_model.pth`.
- **API Web (`src/silhouette_svg/apps/api.py`) + Frontend interactivo (`frontend/index.html`, `frontend/app.js`):**
  - Carga modelos en `lifespan` de FastAPI; serializa inferencia con `asyncio.Lock` + `run_in_threadpool` (resuelve el bloqueo del *event loop* y la condición de carrera sobre el estado mutable de `SamPredictor`).
  - Endpoints: `GET /health`, `POST /api/segment-preview` (devuelve overlay RGBA PNG en base64 de la máscara de SAM al hacer clic), `POST /api/vectorize` (acepta `points` JSON opcional con `label ∈ {0, 1}`), y estáticos servidos por `NoCacheStaticFiles` (`Cache-Control: no-store`).
  - Frontend con canvas interactivo: clic izquierdo incluir (`+`), clic derecho excluir (`−`), vista previa en vivo, deshacer, limpiar, vectorizar selección o automático, y botón *Ajustar selección*.
- **Latencias reales medidas en RTX 4050 (`5.64 GiB` VRAM, `fp16`):**
  - Carga inicial SAM (`fp16`) + modelo: **`~9.1 s`** (`1.33 GiB` VRAM asignados).
  - Inferencia end-to-end (`prueba.jpg`, SAM + modelo + postprocesado + SVG): **`1.17 s`** (modelo neuronal puro tras *warmup*: **`18–23 ms`** para `ResNet34UNet`, **`25–26 ms`** para `InformativeDrawingsGenerator`).
  - Latencia en CPU puro: **`NO DISPONIBLE EN EL REPOSITORIO`**.

---

## 8. Evaluación existente y comparativa empírica

### 8.1 Pruebas automatizadas (`tests/`, CI en `.github/workflows/ci.yml`)
Suite de **21 tests unitarios** (`20` ejecutables localmente en `4.7 s`, `1` de API ejecutado en CI con `fastapi`/`httpx`):
- `test_unet.py`: contratos de `UNet`, `ResNet34UNet`, `InformativeDrawingsGenerator`, `PatchGANDiscriminator`, carga real del checkpoint por defecto y verificación en subproceso de no-importación de `tkinter`/`albumentations`.
- `test_postprocess.py`: `resize_image`, `postprocess` (`tanh` y `logits`), `zhang_suen_thinning` y acumulación/resta secuencial de `segment_with_points`.
- `test_vectorize.py`: `potrace` sin archivos residuales y `vectorize_skeleton` emitiendo polilíneas abiertas sin `Z`.
- `test_training.py`: defaults de scheduler/early-stopping, orden numérico de checkpoints, reproducibilidad de `set_seed`, `SilhouetteDataset` y gradientes de `EdgeBCEDiceLoss`.
- `test_transforms.py` y `test_api.py`: normalización/desnormalización y endpoints `/health`, `/api/segment-preview` y `/api/vectorize` (automático, con puntos válidos e inválidos).

### 8.2 Comparativa empírica de los 4 modelos sobre 5 fotos no vistas (`outputs/preprocessing/`)

| Foto no vista (`512²`) | `1. UNet` baseline (`L1` + Potrace) | `2. ResNet34UNet` (`BCE+Dice` + Skel) | `3. Informative` *Zero-Shot* (`t=0.16` + Skel) | `4. Informative + PatchGAN` *FT* (`t=0.35`, blur + Skel) |
| :--- | :---: | :---: | :---: | :---: |
| **`prueba`** | `63p / 1578n` (`16.4 KB`, manchas pecho) | `210p / 665n` (`11.7 KB`) | `681n` (pelo/cara muy fluidos) | **`168p / 553n`** (cara y ropa más limpias) |
| **`prueba2`** | `46p / 1093n` (`11.5 KB`, manchas brazo) | `186p / 559n` (`10.0 KB`) | `812n` (pelo más natural) | `303p / 837n` |
| **`DSC08436`** | `62p / 1609n` (`16.7 KB`, manchas manga) | `270p / 772n` (`13.9 KB`) | **`708n`** (retrato/barba más fiel) | `283p / 790n` |
| **`imagen_81`** | `74p / 2318n` (`23.4 KB`, sin narices) | `364p / 1147n` (`20.0 KB`) | `1267n` | **`332p / 1027n`** (rostros más nítidos) |
| **`foto5.1`** | `67p / 1766n` (`18.4 KB`) | `271p / 766n` (`13.8 KB`) | `1072n` (pelo/copa más fieles) | `347p / 960n` |

**Evaluaciones que siguen faltando (`NO DISPONIBLE EN EL REPOSITORIO`):** conjunto de test externo etiquetado independiente de los 72 pares iniciales, métricas perceptuales (LPIPS/SSIM), distancia de Chamfer/Hausdorff sobre vectores SVG, y validación física en cortadora láser.

---

## 9. Tabla resumen de hiperparámetros

| Categoría | Hiperparámetro | Valor | Archivo y símbolo de origen |
| :--- | :--- | :--- | :--- |
| **SAM** | Variante / precisión GPU | `vit_h` (`641.09 M` params), `fp16` (`sam.half()` + `autocast`) en CUDA | `src/silhouette_svg/pipeline/segmentation.py → load_sam`, `_sam_inference_context` |
| **SAM** | Selección interactiva web | Unión aditiva (`label=1`, `bitwise_or`) / resta (`label=0`), `clean_mask(5)` y `(7)` | `src/silhouette_svg/pipeline/segmentation.py → segment_with_points` |
| **SAM** | Automático | 3 puntos centrales `[(w//2, h//2), (w//2, h//3), (w//2, 2*(h//3))]`, `multimask=True` | `src/silhouette_svg/pipeline/segmentation.py → segment_person_automatic` |
| **Preprocesado** | Resolución / normalización | `512×512` letterbox (`INTER_AREA`), `mean=0.5, std=0.5` (`[-1, 1]`) | `segmentation.py → resize_image`; `transforms.py → input_transform` |
| **UNet (baseline)** | Canales / salida / pérdida | `64→128→256→512→1024`, `Tanh`, `L1 + 0.1*VGG19[:16]`, `Adam(1e-3)` | `models/unet.py`; `training/losses.py`; `training/train.py` |
| **ResNet34UNet** | Encoder / pérdida / training | `ResNet34(IMAGENET1K_V1)`, `UpBlock(bilinear)`, `skip0(32)`, `BCE(w+=10) + 1.5*Dice`, `AdamW(1e-4/5e-4, wd=1e-4)`, `Cosine(100 ep)`, `bs=6`, `AMP fp16` | `models/resnet_unet.py`; `training/losses.py`; `training/train_resnet.py` |
| **Informative + PatchGAN** | Generador / discriminador / training | `Generator(3 ResBlocks, IN, Sigmoid, 4.29M)` + `PatchGAN 70×70 (2.76M, LSGAN)`, `5·L1 + 1.5·Dice + 0.05·Adv`, `Adam(lr_G=5e-5, lr_D=1e-4, β=(0.5,0.999))`, `60 ep`, `bs=6`, `AMP fp16` | `models/informative_drawings.py`; `training/train_informative.py` |
| **Dataset higiene** | Limpieza al vuelo / split | Máscara dilatada `19×19`, `thresh=65`, `thin_binary`, `dilate(3×3)`, sin `imagen_30`, split `85/15` (`seed=42`) | `training/train_resnet.py → clean_and_standardize_target`, `load_cleaned_pairs` |
| **Augmentación** | Pipeline enriquecido | `HFlip(0.5)`, `Rotate(±15°, 0.6)`, `Affine(0.85..1.15, ±6%, 0.6)`, `BC(±0.2, 0.6)`, `HSV(0.4)` | `training/train_resnet.py → build_rich_augmentation` |
| **Postprocesado** | Modo `logits`/`prob` | `GaussianBlur(3×3)`, `adaptiveThreshold(15, -8)`, gate `0.35` (`0.16` en ZS), `min_area=10`, `CLOSE(3×3)`, `thin_binary` | `pipeline/postprocess.py → postprocess`, `zhang_suen_thinning` |
| **Vectorización** | Modo `skeleton` | Poda diagonales redundantes, `min_points=5`, puentes `deg≥3` preservados, `Chaikin(1)`, `approxPolyDP(ε=1.2)` | `pipeline/vectorize.py → vectorize_skeleton`, `extract_skeleton_polylines` |
| **Vectorización** | Modo `potrace` (legacy) | `potrace --pgm`, `threshold=127`, `min_area=8.0`, `epsilon=0.0015*perim` | `pipeline/vectorize.py → vectorize` |

---

## 10. Fortalezas, debilidades y supuestos de diseño

### Fortalezas técnicas
1. **Salto demostrado mediante *transfer learning* específico de dominio:** pasar de `UNet` desde cero (`37M` params, `480 GFLOPs`) a `InformativeDrawings` (`4.29M` params, `161 GFLOPs`, preentrenado en *line-art*) mejora radicalmente la fidelidad facial reduciendo peso en **8.6×** y nodos SVG en **~55%**.
2. **Ingeniería de inferencia viable en GPU de consumo (6 GB):** `fp16` + limpieza explícita de caché redujo el pico VRAM de OOM (`>5.64 GiB`) a `2.92 GiB` asignados (`1.17 s` extremo a extremo en RTX 4050), y `asyncio.Lock + run_in_threadpool` eliminó condiciones de carrera en la API.
3. **Vectorización sin doble pasada:** el grafo de esqueleto con poda de diagonales redundantes elimina burbujas cerradas y dobles trazos sobre líneas finas sin depender de `opencv-contrib` ni de subprocesos externos.
4. **Control interactivo completo en web:** clics aditivos/sustractivos de SAM con vista previa en vivo permiten vectorizar cualquier objeto/persona sin depender de la heurística de 3 puntos centrales.

### Debilidades remanentes
1. **Efecto de dilatación `3×3` en cabello denso durante el *fine-tuning*:** al dilatar los targets de `train_informative.py` a 3 px, los mechones muy juntos se fusionan en bloques sólidos blancos, causando pequeñas texturas celulares en pelo/barba tras `adaptiveThreshold` (mientras que *zero-shot* mantiene hebras fluidas pero con menos contraste).
2. **Dataset reducido y heterogéneo (`71` muestras únicas):** impide explotar plenamente el *fine-tuning* adversarial (PatchGAN comienza a sobreajustar tras la época 15).
3. **Campo receptivo acotado de `InformativeDrawingsGenerator` (`73×73` px):** suficiente para rasgos locales y contornos, pero carece de contexto global de pose completa.
4. **Trazados poligonales (`L`) en vez de curvas Bézier cúbicas (`C`):** aunque Chaikin + Douglas-Peucker suavizan bien, un ajuste de splines/Bézier cúbicas reduciría aún más los nodos.
5. **Re-ejecución del encoder SAM en cada clic de vista previa web:** caché del embedding `[1, 256, 64, 64]` (~2 MiB) bajaría el tiempo por clic de ~700 ms a <20 ms.

---

## 11. Preguntas abiertas / información faltante (`NO DISPONIBLE EN EL REPOSITORIO`)

1. **Origen exacto del *ground truth* (`output_train`):** método/artista/herramienta original que produjo los 72 objetivos y si es posible obtener targets limpios de 1–2 px sin dilatación ni marcos rectangulares.
2. **Conjunto de validación/test externo etiquetado (`data/output_val/` y test independiente):** indispensable para comparar objetivamente generalización sin usar una partición interna de los 72 pares.
3. **Control de no-fuga por identidad/sesión:** no consta si algunas de las 71 fotos únicas pertenecen a la misma persona o sesión fotográfica.
4. **Curvas históricas del baseline original (`UNet`):** `validation loss`, época exacta de `best_model.pth`, hardware y duración de aquella corrida.
5. **Benchmarks en CPU puro y evaluación física en corte láser:** latencia CPU de SAM ViT-H + `InformativeDrawings` y tolerancia geométrica real exigida por la máquina objetivo.
6. **Criterio estético final de producción:** elegir entre *Informative Drawings zero-shot* (cabello/barba más naturales) vs. *Informative Drawings + PatchGAN fine-tuned* (trazos más minimalistas y menor cantidad de nodos), o re-entrenar el *fine-tuning* sin dilatar los targets (`1–2 px`) junto con un dataset público de retratos como **APDrawing** o **FS2K**.
