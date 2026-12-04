#!/usr/bin/env python3
"""Paired comparison of two model variants on COCO val2017 (5,000 images, 25,014 captions): is the Recall@K difference
larger than chance? Uses the vector folders written by `evaluate-models embed` (image.f32 / image_ids.txt,
text.f32 / text_ids.txt) and the same ranking rule as `evaluate-models recall` (rank = 1 + number of candidates with a
strictly higher score), on the full set and on the validation half (odd image ids).

For every query it records whether A and B find the target within K. Only the queries where they disagree matter:
  b = A finds it, B does not;  c = B finds it, A does not;  difference B - A = (c - b) / n.
95% interval of the difference: normal approximation for paired proportions. p: McNemar's test with continuity
correction (two-sided). Text-to-image has one query per caption; image-to-text one query per image (hit if any of the
image's captions is within K).

Usage:
  python -I Evaluation/models/paired.py <A images dir> <A texts dir> <B images dir> <B texts dir> <out.json> [--label NAME]
Needs NumPy only.
"""
import json
import math
import os
import sys

import numpy as np

D = 512


def load(dir_images, dir_texts):
    image_ids = [int(x) for x in open(os.path.join(dir_images, "image_ids.txt")).read().split()]
    images = np.fromfile(os.path.join(dir_images, "image.f32"), dtype="<f4").reshape(len(image_ids), D)
    rows = [l.split("\t") for l in open(os.path.join(dir_texts, "text_ids.txt")).read().splitlines() if l]
    text_image = [int(r[1]) for r in rows]
    texts = np.fromfile(os.path.join(dir_texts, "text.f32"), dtype="<f4").reshape(len(rows), D)
    return image_ids, images, text_image, texts


def ranks(images, texts, text_pos):
    """t2i: rank of the caption's own image; i2t: best rank among the image's own captions."""
    n_img, n_txt = len(images), len(texts)
    t2i = np.empty(n_txt, dtype=np.int64)
    for s in range(0, n_txt, 2000):
        sims = texts[s:s + 2000] @ images.T
        target = sims[np.arange(len(sims)), text_pos[s:s + 2000]]
        t2i[s:s + 2000] = (sims > target[:, None]).sum(1) + 1
    own = [[] for _ in range(n_img)]
    for i, j in enumerate(text_pos):
        own[j].append(i)
    i2t = np.empty(n_img, dtype=np.int64)
    for s in range(0, n_img, 500):
        sims = images[s:s + 500] @ texts.T
        best = np.array([sims[r, own[s + r]].max() for r in range(len(sims))])
        i2t[s:s + 500] = (sims > best[:, None]).sum(1) + 1
    return t2i, i2t


def project_relative(p):
    """Path as written into result files: relative to the project root (the first folder upwards that has .git,
    e.g. models/size/eval/m2s0_fp16), so the files carry no user name; paths outside any project are kept as given."""
    full = os.path.abspath(p)
    d = os.path.dirname(full)
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, ".git")):
            return os.path.relpath(full, d)
        d = os.path.dirname(d)
    return full


def paired(ra, rb, k):
    ha, hb = ra <= k, rb <= k
    n = len(ra)
    b = int(np.sum(ha & ~hb))
    c = int(np.sum(~ha & hb))
    diff = (c - b) / n
    var = (b + c) / n ** 2 - (c - b) ** 2 / n ** 3
    se = math.sqrt(max(var, 0.0))
    z = (abs(c - b) - 1) / math.sqrt(b + c) if b + c > 0 else 0.0
    p = math.erfc(max(z, 0.0) / math.sqrt(2))
    return {"A": float(ha.mean()), "B": float(hb.mean()), "B_minus_A": diff,
            "ci95": [diff - 1.96 * se, diff + 1.96 * se], "A_only": b, "B_only": c, "n": n, "p_mcnemar": p}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else None
    if label:
        args.remove(label)
    if len(args) != 5:
        sys.exit(__doc__)
    a_img, a_txt, b_img, b_txt, out = args
    A, B = load(a_img, a_txt), load(b_img, b_txt)
    assert A[0] == B[0] and A[2] == B[2], "the two variants must cover the same images and captions in the same order"
    image_ids, text_image = A[0], A[2]
    result = {"label": label, "A": [project_relative(a_img), project_relative(a_txt)],
              "B": [project_relative(b_img), project_relative(b_txt)]}
    for name, keep in (("all", lambda i: True), ("val", lambda i: i % 2 == 1)):
        rows = [j for j, i in enumerate(image_ids) if keep(i)]
        pos = {image_ids[j]: p for p, j in enumerate(rows)}
        trows = [t for t, i in enumerate(text_image) if i in pos]
        tpos = np.array([pos[text_image[t]] for t in trows])
        sub = {}
        for tag, (ids, imgs, _, txts) in (("A", A), ("B", B)):
            sub[tag] = ranks(np.ascontiguousarray(imgs[rows]), np.ascontiguousarray(txts[trows]), tpos)
        result[name] = {"images": len(rows), "captions": len(trows)}
        for d, idx in (("text_to_image", 0), ("image_to_text", 1)):
            result[name][d] = {f"R@{k}": paired(sub["A"][idx], sub["B"][idx], k) for k in (1, 5, 10)}
        r = result[name]["text_to_image"]["R@1"]
        print(f"{label or ''} {name}: text-to-image R@1 A {r['A']*100:.2f}  B {r['B']*100:.2f}  "
              f"B-A {r['B_minus_A']*100:+.2f} [{r['ci95'][0]*100:+.2f}, {r['ci95'][1]*100:+.2f}]  "
              f"A only {r['A_only']}  B only {r['B_only']}  p {r['p_mcnemar']:.3g}")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
