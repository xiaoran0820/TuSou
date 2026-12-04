#!/usr/bin/env python3
"""size round 3: does a converted MobileCLIP2 image encoder still match PyTorch at another input size, and on which
Core ML compute unit does it stop matching? For each model (.mlpackage, with its input size), N COCO images are
center-cropped and resized to that size (as in Tools/convert_mobileclip2.py); the cosine between PyTorch (float32) and
Core ML is reported for compute units CPU only, CPU + GPU, and all (Neural Engine).

Usage (in ImageSearch/, with the size virtual environment):
  <venv>/bin/python -I Evaluation/models/r3_check_units.py <checkpoint.pt> <arch> <images dir> <N> <out.json> <model.mlpackage@size>…
"""
import glob
import json
import os
import sys
from datetime import datetime, timezone

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # never let open_clip / timm reach the network

import numpy as np
import torch
from PIL import Image

import coremltools as ct
import open_clip
from timm.utils import reparameterize_model


def project_relative(p):
    full = os.path.abspath(p)
    d = os.path.dirname(full)
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, ".git")):
            return os.path.relpath(full, d)
        d = os.path.dirname(d)
    return full


def center_crop_resize(path, size):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.BILINEAR)


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    if len(sys.argv) < 7:
        sys.exit(__doc__)
    ckpt, arch, images, n, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    specs = [(a.rsplit("@", 1)[0], int(a.rsplit("@", 1)[1])) for a in sys.argv[6:]]
    torch.manual_seed(0)
    model = open_clip.create_model(arch, pretrained=None)
    open_clip.load_checkpoint(model, ckpt, strict=True, weights_only=True)
    model.eval()
    model = reparameterize_model(model)
    model.eval()
    files = sorted(glob.glob(os.path.join(images, "*.jpg")))[:n]
    units = {"cpu": ct.ComputeUnit.CPU_ONLY, "gpu": ct.ComputeUnit.CPU_AND_GPU, "all": ct.ComputeUnit.ALL}
    result = {"date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "arch": arch, "images": len(files),
              "coremltools": ct.__version__, "models": []}
    for path, size in specs:
        imgs = [center_crop_resize(f, size) for f in files]
        with torch.no_grad():
            refs = [model.visual(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]).numpy()
                    for im in imgs]
        row = {"model": project_relative(path), "size": size}
        for name, cu in units.items():
            ml = ct.models.MLModel(path, compute_units=cu)
            sims = [cosine(r, ml.predict({"image": im})["final_emb_1"]) for r, im in zip(refs, imgs)]
            row[name] = {"min": min(sims), "mean": float(np.mean(sims)), "median": float(np.median(sims))}
            print(f"{size}  {name}: 和 PyTorch 的余弦 最差 {min(sims):.4f}  平均 {np.mean(sims):.4f}", flush=True)
        result["models"].append(row)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
