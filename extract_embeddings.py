#!/usr/bin/env python
"""
Extract image embeddings from .j2k OCT B-scans with the MAE (RETFound-init)
encoder trained by the MAE pretraining script.

Input : CSV with one image path per row in the first column (header optional).
Output (in --output_dir):
  embeddings_mean.npy  (N, D) float32  mean of final-layer patch tokens
  embeddings_cls.npy   (N, D) float32  CLS token
  index.csv            row, path, status  (row i <-> row i of the .npy files)

Rows keep the input CSV order. Images that fail to load are NaN in the .npy
files and have status=failed in index.csv.

Preprocessing reproduces the J2K->PNG conversion script followed by the
training dataset:
  conversion: IMREAD_GRAYSCALE (glymur fallback) -> min-max to uint8 if not
              uint8 -> optional CLAHE -> resize to 224x512
              (INTER_AREA if taller than target, else INTER_LINEAR)
  training  : /255 -> 3ch -> ImageNet normalization
No augmentation, no masking.
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # must precede torch import
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")   # must precede cv2 import

import csv
import time
import argparse

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

import timm

cv2.setNumThreads(0)

DEFAULT_CKPT = "/scratch90/russ/72826_OCT_foundation_model/models/mae_retfound_out/best.pt"

NORM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
NORM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

IMG_EXTS = (".j2k", ".jp2", ".j2c", ".jpf", ".jpx", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="CSV with .j2k paths in the first column")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--clahe", action="store_true",
                   help="set only if the training PNGs were converted with --clahe")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Data
# ══════════════════════════════════════════════════════════════════════════════
def read_paths(csv_path):
    with open(csv_path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and r[0].strip()]
    # Skip a header row if the first cell doesn't look like an image path.
    if rows and not rows[0][0].strip().lower().endswith(IMG_EXTS):
        print(f"Skipping header row: {rows[0]}")
        rows = rows[1:]
    return [r[0].strip() for r in rows]


def load_gray_uint8(path):
    """Identical to decode() in the J2K->PNG conversion script."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        try:
            import glymur
            img = glymur.Jp2k(path)[:]
            if img is not None and img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        except Exception:
            return None
    if img is None or img.size == 0:
        return None
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


class J2KDataset(Dataset):
    def __init__(self, paths, img_h, img_w, imagenet_norm, use_clahe):
        self.paths = paths
        self.img_h, self.img_w = img_h, img_w
        self.imagenet_norm = imagenet_norm
        self.use_clahe = use_clahe
        self.mean = torch.from_numpy(NORM_MEAN).view(3, 1, 1)
        self.std = torch.from_numpy(NORM_STD).view(3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = load_gray_uint8(self.paths[idx])
        except Exception:
            img = None
        ok = img is not None

        if ok:
            # Same order and settings as convert_one() in the conversion script.
            if self.use_clahe:
                img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
            interp = cv2.INTER_AREA if img.shape[0] > self.img_h else cv2.INTER_LINEAR
            img = cv2.resize(img, (self.img_w, self.img_h), interpolation=interp)
        else:
            img = np.zeros((self.img_h, self.img_w), dtype=np.uint8)

        x = torch.from_numpy(img).float().div_(255.0)
        x = x.unsqueeze(0).repeat(3, 1, 1)
        if self.imagenet_norm:
            x = (x - self.mean) / self.std
        else:
            x = (x - 0.5) / 0.5
        return x, idx, ok


# ══════════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════════
def build_encoder(ckpt_path):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    targs = ckpt.get("args", {})

    model_name = targs.get("model", "vit_large_patch16_224")
    img_h = int(targs.get("img_h", 224))
    img_w = int(targs.get("img_w", 512))
    imagenet_norm = bool(targs.get("imagenet_norm", True))

    encoder = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=0,
        global_pool="",
        img_size=(img_h, img_w),
    )

    # MAE state dict stores the encoder under "encoder.*"; drop decoder/mask_token.
    sd = {k[len("encoder."):]: v for k, v in ckpt["model"].items() if k.startswith("encoder.")}
    encoder.load_state_dict(sd, strict=True)

    gh, gw = encoder.patch_embed.grid_size
    print(f"  model {model_name}  input {img_h}x{img_w}  grid {gh}x{gw}  "
          f"dim {encoder.embed_dim}  | epoch {ckpt.get('epoch', '?')}  "
          f"loss {ckpt.get('loss', float('nan')):.4f}  init {ckpt.get('init', '?')}")
    return encoder, img_h, img_w, imagenet_norm


@torch.no_grad()
def encode(e, imgs):
    """Same token path as MAE.forward_encoder in training, without masking."""
    x = e.patch_embed(imgs)
    x = x + e.pos_embed[:, e.num_prefix_tokens:, :]
    cls = e.cls_token + e.pos_embed[:, :1, :]
    x = torch.cat([cls.expand(x.shape[0], -1, -1), x], dim=1)
    x = e.norm_pre(x)
    for blk in e.blocks:
        x = blk(x)
    x = e.norm(x)
    return x[:, 0], x[:, 1:].mean(dim=1)   # cls, mean-pooled patches


# ══════════════════════════════════════════════════════════════════════════════
def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device visible.")
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

    paths = read_paths(args.csv)
    if not paths:
        raise RuntimeError(f"No paths found in {args.csv}")
    n = len(paths)
    print(f"Input: {n:,} images  (CLAHE {'on' if args.clahe else 'off'})")

    encoder, img_h, img_w, imagenet_norm = build_encoder(args.checkpoint)
    encoder = encoder.to(device).eval()
    dim = encoder.embed_dim

    ds = J2KDataset(paths, img_h, img_w, imagenet_norm, args.clahe)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    mean_path = os.path.join(args.output_dir, "embeddings_mean.npy")
    cls_path = os.path.join(args.output_dir, "embeddings_cls.npy")
    emb_mean = np.lib.format.open_memmap(mean_path, mode="w+", dtype=np.float32, shape=(n, dim))
    emb_cls = np.lib.format.open_memmap(cls_path, mode="w+", dtype=np.float32, shape=(n, dim))
    emb_mean[:] = np.nan
    emb_cls[:] = np.nan

    status = ["failed"] * n
    n_done, t0 = 0, time.time()

    for it, (imgs, idx, ok) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cls, mean = encode(encoder, imgs)

        cls = cls.float().cpu().numpy()
        mean = mean.float().cpu().numpy()
        idx = idx.numpy()
        ok = ok.numpy().astype(bool)

        emb_cls[idx[ok]] = cls[ok]
        emb_mean[idx[ok]] = mean[ok]
        for i in idx[ok]:
            status[i] = "ok"

        n_done += len(idx)
        if it % 20 == 0 or n_done == n:
            ips = n_done / max(time.time() - t0, 1e-6)
            print(f"[{n_done:,}/{n:,}] {ips:.1f} img/s", flush=True)

    emb_mean.flush()
    emb_cls.flush()
    del emb_mean, emb_cls

    index_path = os.path.join(args.output_dir, "index.csv")
    with open(index_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "path", "status"])
        for i, (pth, st) in enumerate(zip(paths, status)):
            w.writerow([i, pth, st])

    n_fail = status.count("failed")
    print(f"Done in {(time.time() - t0) / 60:.1f} min — {n - n_fail:,} ok, {n_fail:,} failed")
    print(f"  {mean_path}\n  {cls_path}\n  {index_path}")


if __name__ == "__main__":
    main()