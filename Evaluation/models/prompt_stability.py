#!/usr/bin/env python3
"""How much does a compressed text encoder change the results of short App-style queries?

The COCO captions are long sentences; the App's queries are short ("a photo of <label>"). For each short prompt
(App's 1,303 Vision labels as "a photo of <label>", plus the prompts the development-set queries use) this compares
the half-precision text encoder (A) with a compressed one (B) against the same COCO image vectors (5,000 images,
from the half-precision image encoder): cosine of the two prompt vectors, whether the first-ranked image is the same,
and how many of the top 10 images are shared. No ground truth is needed: a lossless compression gives the same
images.

Usage:
  python -I Evaluation/models/prompt_stability.py <image vectors dir> <A prompt vectors dir> <B prompt vectors dir> <out.json> [--label NAME]
The prompt vectors come from `evaluate-models embed ... <short_prompts.json> ... --only texts`. Needs NumPy only.
"""
import json
import os
import sys

import numpy as np

D = 512


def texts(d):
    rows = [l.split("\t") for l in open(os.path.join(d, "text_ids.txt")).read().splitlines() if l]
    return [int(r[0]) for r in rows], np.fromfile(os.path.join(d, "text.f32"), dtype="<f4").reshape(len(rows), D)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else None
    if label:
        args.remove(label)
    if len(args) != 4:
        sys.exit(__doc__)
    img_dir, a_dir, b_dir, out = args
    n_img = len(open(os.path.join(img_dir, "image_ids.txt")).read().split())
    images = np.fromfile(os.path.join(img_dir, "image.f32"), dtype="<f4").reshape(n_img, D)
    ida, A = texts(a_dir)
    idb, B = texts(b_dir)
    assert ida == idb, "the two prompt files differ"
    cos = np.sum(A * B, 1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    sa, sb = A @ images.T, B @ images.T
    ta, tb = np.argsort(-sa, 1)[:, :10], np.argsort(-sb, 1)[:, :10]
    top1 = ta[:, 0] == tb[:, 0]
    overlap = np.array([len(set(x) & set(y)) / 10 for x, y in zip(ta, tb)])
    worst = np.argsort(overlap)[:5]
    result = {"label": label, "prompts": len(ida), "cosine_mean": float(cos.mean()), "cosine_p01": float(np.quantile(cos, 0.01)),
              "cosine_min": float(cos.min()), "top1_same": float(top1.mean()), "top10_overlap_mean": float(overlap.mean()),
              "top10_overlap_below_half": float((overlap < 0.5).mean()), "worst_prompt_ids": [int(ida[i]) for i in worst]}
    print(f"{label or ''}: cos mean {result['cosine_mean']:.4f} p01 {result['cosine_p01']:.4f} min {result['cosine_min']:.4f} | "
          f"top-1 same {result['top1_same'] * 100:.1f}% | top-10 overlap {result['top10_overlap_mean'] * 100:.1f}% "
          f"(below half {result['top10_overlap_below_half'] * 100:.1f}%)")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
