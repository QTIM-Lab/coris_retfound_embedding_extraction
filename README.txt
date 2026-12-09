OCT MAE-RETFound Embedding Extraction
=====================================

Extracts image embeddings from OCT B-scan .j2k files using the ViT-L/16
encoder from our MAE pretraining run (initialized from RETFound OCT weights,
trained on 224x512 B-scans).


Files
-----
  extract_embeddings.py      Inference script: reads .j2k paths from a CSV,
                             runs the encoder, writes embeddings to disk.
  run_extract_embeddings.sh  Wrapper: set the input CSV, output folder, and
                             CLAHE option, then run it.


Requirements
------------
  - CUDA GPU (bfloat16 autocast; tested target A100 / H100)
  - Python packages: torch, timm, numpy, opencv-python
  - Optional: glymur (fallback J2K decoder if OpenCV can't read a file)

  Default checkpoint:
    /scratch90/russ/72826_OCT_foundation_model/models/mae_retfound_out/best.pt
  Override with --checkpoint if needed.


Input
-----
A CSV with one .j2k path per row in the FIRST column. A header row is
optional (it is skipped automatically if the first cell isn't an image path).

  path
  /path/to/images/scan_0001.j2k
  /path/to/images/scan_0002.j2k
  /path/to/images/scan_0003.j2k


Usage
-----
1. Edit run_extract_embeddings.sh:
     CSV="/path/to/j2k_list.csv"
     OUTPUT_DIR="/path/to/embeddings_out"
     CLAHE=""            # set to "--clahe" only if training PNGs used --clahe

2. Run:
     bash run_extract_embeddings.sh

Or call the Python script directly:
     python extract_embeddings.py --csv list.csv --output_dir out/ \
         [--checkpoint best.pt] [--clahe] [--batch_size 64] [--num_workers 8]

The GPU defaults to CUDA_VISIBLE_DEVICES=0 unless already set in the shell.


Output (in OUTPUT_DIR)
----------------------
  embeddings_mean.npy   (N, 1024) float32  Mean of final-layer patch tokens.
                                           Recommended default embedding.
  embeddings_cls.npy    (N, 1024) float32  CLS token.
  index.csv             row, path, status  Row i matches row i of both .npy
                                           files, in input CSV order.

Images that fail to load are kept in place as rows of NaN and marked
status=failed in index.csv.

Loading example:
    import numpy as np, pandas as pd
    emb = np.load("embeddings_out/embeddings_mean.npy", mmap_mode="r")
    idx = pd.read_csv("embeddings_out/index.csv")
    ok  = idx["status"] == "ok"
    X   = emb[ok.values]


Preprocessing
-------------
Matches the J2K->PNG conversion script followed by the training dataset, so
the encoder sees the same pixels it was trained on:

  1. Decode with cv2.IMREAD_GRAYSCALE (glymur fallback)
  2. If not uint8, min-max normalize to 0-255
  3. Optional CLAHE (clipLimit=2.0, tileGridSize=8x8)
  4. Resize to 224x512 (INTER_AREA if taller than target, else INTER_LINEAR)
  5. Scale to [0,1], replicate to 3 channels, ImageNet mean/std normalize

No augmentation and no masking at inference. Model name, input size, and
normalization are read from the checkpoint's saved training args.


Notes
-----
  - Raw .j2k files and CSVs of their paths must stay on PHI machines. The
    .gitignore excludes *.csv, *.npy, *.pt, *.j2k, and *.png so data and
    outputs are never committed.
  - The CLS token in MAE is not directly trained by the reconstruction loss;
    mean-pooled patch tokens are generally the stronger embedding for
    downstream tasks.