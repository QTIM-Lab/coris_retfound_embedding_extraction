# CORIS RETFound Embedding Extraction

Extract image embeddings from OCT B-scan `.j2k` files using a **ViT-L/16 encoder** pretrained with a Masked Autoencoder (MAE) on CORIS OCT data, initialized from **RETFound** OCT weights.

Give it a CSV of `.j2k` paths and you get back one 1024-dimensional embedding per image, ready for downstream classifiers, clustering, or retrieval.

---

## Contents

- [Model](#model)
- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Input format](#input-format)
- [Outputs](#outputs)
- [Preprocessing](#preprocessing)
- [Loading embeddings](#loading-embeddings)
- [Notes](#notes)

---

## Model

| | |
|---|---|
| **Architecture** | ViT-L/16 (`timm` `vit_large_patch16_224`) |
| **Initialization** | RETFound (OCT) |
| **Pretraining** | MAE, 75% mask ratio, normalized-pixel loss |
| **Input size** | 224 × 512 (14 × 32 patch grid, 448 tokens + CLS) |
| **Embedding dim** | 1024 |
| **Default checkpoint** | `/scratch90/russ/72826_OCT_foundation_model/models/mae_retfound_out/best.pt` |

At inference, only the encoder is loaded from the checkpoint; the MAE decoder is discarded and no masking is applied. Model name, input size, and normalization are read from the checkpoint's saved training args.

---

## Repository layout

| File | Description |
|---|---|
| `extract_embeddings.py` | Inference script: reads `.j2k` paths, runs the encoder, writes embeddings |
| `extract_embeddings.sh` | Wrapper: set the input CSV and output folder, then run |

---

## Requirements

- CUDA GPU (inference uses bfloat16 autocast; A100 / H100 recommended)
- Python packages:

```bash
pip install torch timm numpy opencv-python
pip install glymur   # optional: fallback J2K decoder
```

---

## Quick start

**1. Edit `extract_embeddings.sh`:**

```bash
CSV="/path/to/j2k_list.csv"
OUTPUT_DIR="/path/to/embeddings_out"
CLAHE=""   # set to "--clahe" only if the training PNGs were converted with --clahe
```

**2. Run:**

```bash
bash extract_embeddings.sh
```

**Or call the Python script directly:**

```bash
python extract_embeddings.py \
    --csv list.csv \
    --output_dir embeddings_out/ \
    [--checkpoint best.pt] \
    [--clahe] \
    [--batch_size 64] \
    [--num_workers 8]
```

> The GPU defaults to `CUDA_VISIBLE_DEVICES=0` unless it is already set in your shell.

---

## Input format

A CSV with one `.j2k` path per row in the **first column**. A header row is optional and is skipped automatically if the first cell isn't an image path.

```csv
path
/path/to/images/scan_0001.j2k
/path/to/images/scan_0002.j2k
/path/to/images/scan_0003.j2k
```

---

## Outputs

Written to `OUTPUT_DIR`:

| File | Shape / Columns | Description |
|---|---|---|
| `embeddings_mean.npy` | `(N, 1024)` float32 | Mean of final-layer patch tokens. **Recommended default.** |
| `embeddings_cls.npy` | `(N, 1024)` float32 | CLS token |
| `index.csv` | `row, path, status` | Row *i* corresponds to row *i* of both `.npy` files |

- Rows are kept in **input CSV order**.
- Images that fail to load stay in place as rows of `NaN` and are marked `status=failed` in `index.csv`.
- Embeddings are written via memory-mapped arrays, so large inputs don't need to fit in RAM.

---

## Preprocessing

Inference reproduces the J2K → PNG conversion used to build the training set, followed by the training dataset transform, so the encoder sees the same pixels it was trained on.

```mermaid
flowchart LR
    A[".j2k"] --> B["Decode grayscale<br/>(OpenCV, glymur fallback)"]
    B --> C["Min-max to uint8<br/>(if not 8-bit)"]
    C --> D["CLAHE<br/>(optional)"]
    D --> E["Resize to 224×512"]
    E --> F["Scale to [0,1]<br/>3-channel"]
    F --> G["ImageNet<br/>normalize"]
    G --> H["ViT-L encoder"]
```

| Step | Detail |
|---|---|
| Decode | `cv2.IMREAD_GRAYSCALE`, `glymur` fallback |
| Bit depth | `cv2.NORM_MINMAX` to 0–255 if not `uint8` |
| CLAHE | `clipLimit=2.0`, `tileGridSize=(8, 8)` (only with `--clahe`) |
| Resize | `INTER_AREA` if taller than target, else `INTER_LINEAR` |
| Normalize | ImageNet mean/std, grayscale replicated to 3 channels |

No augmentation is applied at inference.

---

## Loading embeddings

```python
import numpy as np
import pandas as pd

emb = np.load("embeddings_out/embeddings_mean.npy", mmap_mode="r")
idx = pd.read_csv("embeddings_out/index.csv")

ok = (idx["status"] == "ok").values
X = emb[ok]                      # (n_ok, 1024)
paths = idx.loc[ok, "path"].tolist()
```

---

## Notes

> [!WARNING]
> Raw `.j2k` files and any CSVs listing their paths must stay on PHI machines. Do not commit input CSVs, embeddings, checkpoints, or images to this repository.

- **Mean-pooled vs. CLS:** in MAE, the CLS token receives no direct training signal from the reconstruction loss, so mean-pooled patch tokens are generally the stronger embedding for downstream tasks. Both are saved so you can compare.
- **CLAHE must match training.** Only pass `--clahe` if the PNGs the model was pretrained on were created with CLAHE.