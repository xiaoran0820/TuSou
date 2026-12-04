#!/usr/bin/env python3
"""size round 3: coarse (small-input) and fine (256) image vectors of the same images side by side, for the accuracy
session to judge how far thresholds calibrated on 256 vectors are off for small-input vectors, and what a library
that is half coarse, half fine (in the middle of indexing) does to Recall.

Inputs are vector folders (image.f32 + image_ids.txt, text.f32 + text_ids.txt) as written by `evaluate-models embed`
or export_index_vectors.py: coarse and fine image vectors of the same 5,000 COCO images (pass-1 way, `bench reembed
--path quick`), the 25,014 COCO captions and the App's 1,314 short prompts, both encoded by the same text model.

For each text set (captions, prompts) it reports, with sim = text · image (all vectors normalized):
  - the paired difference sim(coarse) - sim(fine) for the same text and image: on each caption's own image,
    on each text's 10 best images (by the fine vectors), and on all pairs (every text x 500 fixed random images);
  - the shift of each text's best similarity, and of the mean / standard deviation of its similarities over the library
    (what absolute and z-score thresholds see);
  - how often the best image is the same with coarse and with fine vectors;
and for a library where a fixed random half of the images (seed 0) has coarse vectors and the other half fine ones
(and the swapped halves): COCO Recall@1/5/10 both ways, split by whether the target image is coarse or fine, and the
share of coarse images among each prompt's 10 best (0.5 if neither kind is favoured).

Usage (in ImageSearch/): python -I Evaluation/models/r3_mixed.py <coarse dir> <fine dir> <captions dir> <prompts dir> <out.json> [--label NAME]
Needs NumPy.
"""
import json
import os
import sys

import numpy as np

D = 512


def project_relative(p):
    full = os.path.abspath(p)
    d = os.path.dirname(full)
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, ".git")):
            return os.path.relpath(full, d)
        d = os.path.dirname(d)
    return full


def load_images(d):
    ids = [int(x) for x in open(os.path.join(d, "image_ids.txt")).read().split()]
    return ids, np.fromfile(os.path.join(d, "image.f32"), dtype="<f4").reshape(len(ids), D)


def load_texts(d):
    rows = [l.split("\t") for l in open(os.path.join(d, "text_ids.txt")).read().splitlines() if l]
    return [int(r[1]) for r in rows], np.fromfile(os.path.join(d, "text.f32"), dtype="<f4").reshape(len(rows), D)


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    q = np.quantile(x, [0.01, 0.05, 0.5, 0.95, 0.99])
    return {"n": int(x.size), "mean": float(x.mean()), "std": float(x.std()), "p01": float(q[0]), "p05": float(q[1]),
            "p50": float(q[2]), "p95": float(q[3]), "p99": float(q[4])}


def ranks(images, texts, text_pos):
    """Same rule as evaluate-models recall / paired.py: rank = 1 + number of candidates with a strictly higher score."""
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


def recall(r, k):
    return float((r <= k).mean()) if len(r) else float("nan")


def text_side(X, C, F, sample_cols, own=None):
    """Similarity shifts for one text set, in chunks of 2,000 texts."""
    top10, allpairs, best_shift, mean_shift, std_ratio, own_diff = [], [], [], [], [], []
    same_top1 = 0
    for s in range(0, len(X), 2000):
        sf = X[s:s + 2000] @ F.T
        sc = X[s:s + 2000] @ C.T
        idx = np.argpartition(-sf, 10, axis=1)[:, :10]
        rows = np.arange(len(sf))[:, None]
        top10.append((sc[rows, idx] - sf[rows, idx]).ravel())
        allpairs.append((sc[:, sample_cols] - sf[:, sample_cols]).ravel())
        best_shift.append(sc.max(1) - sf.max(1))
        mean_shift.append(sc.mean(1) - sf.mean(1))
        std_ratio.append(sc.std(1) / sf.std(1))
        same_top1 += int((sc.argmax(1) == sf.argmax(1)).sum())
        if own is not None:
            o = own[s:s + 2000]
            own_diff.append(sc[np.arange(len(sc)), o] - sf[np.arange(len(sf)), o])
    out = {"texts": int(len(X)), "diff_own_image": stats(np.concatenate(own_diff)) if own is not None else None,
           "diff_top10_by_fine": stats(np.concatenate(top10)), "diff_all_pairs_sampled": stats(np.concatenate(allpairs)),
           "best_similarity_shift": stats(np.concatenate(best_shift)),
           "mean_similarity_shift": stats(np.concatenate(mean_shift)),
           "std_ratio_coarse_over_fine": stats(np.concatenate(std_ratio)),
           "top1_same": same_top1 / len(X)}
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else None
    if label:
        args.remove(label)
    if len(args) != 5:
        sys.exit(__doc__)
    coarse_dir, fine_dir, cap_dir, prompt_dir, out = args
    ids_c, C = load_images(coarse_dir)
    ids_f, F = load_images(fine_dir)
    assert ids_c == ids_f, "coarse and fine must cover the same images in the same order"
    text_image, T = load_texts(cap_dir)
    _, P = load_texts(prompt_dir)
    pos = {i: j for j, i in enumerate(ids_f)}
    text_pos = np.array([pos[i] for i in text_image])
    rng = np.random.default_rng(0)
    sample_cols = np.sort(rng.choice(len(F), 500, replace=False))
    half = np.zeros(len(F), dtype=bool)
    half[rng.permutation(len(F))[: len(F) // 2]] = True

    res = {"label": label, "coarse": project_relative(coarse_dir), "fine": project_relative(fine_dir),
           "captions": project_relative(cap_dir), "prompts": project_relative(prompt_dir), "images": len(F),
           "image_cosine_coarse_vs_fine": stats((C * F).sum(1)),
           "captions_side": text_side(T, C, F, sample_cols, own=text_pos),
           "prompts_side": text_side(P, C, F, sample_cols)}
    lib = {}
    for name, M in (("all_fine", F), ("all_coarse", C)):
        t2i, i2t = ranks(M, T, text_pos)
        lib[name] = {"t2i": {f"R@{k}": recall(t2i, k) for k in (1, 5, 10)}, "i2t": {f"R@{k}": recall(i2t, k) for k in (1, 5, 10)}}
    for name, mask in (("half_coarse_a", half), ("half_coarse_b", ~half)):
        M = np.where(mask[:, None], C, F)
        t2i, i2t = ranks(M, T, text_pos)
        target_coarse = mask[text_pos]
        entry = {"t2i": {f"R@{k}": recall(t2i, k) for k in (1, 5, 10)}, "i2t": {f"R@{k}": recall(i2t, k) for k in (1, 5, 10)},
                 "t2i_target_coarse": {f"R@{k}": recall(t2i[target_coarse], k) for k in (1, 5, 10)},
                 "t2i_target_fine": {f"R@{k}": recall(t2i[~target_coarse], k) for k in (1, 5, 10)},
                 "i2t_query_coarse": {f"R@{k}": recall(i2t[mask], k) for k in (1, 5, 10)},
                 "i2t_query_fine": {f"R@{k}": recall(i2t[~mask], k) for k in (1, 5, 10)}}
        shares = []
        for s in range(0, len(P), 2000):
            sims = P[s:s + 2000] @ M.T
            idx = np.argpartition(-sims, 10, axis=1)[:, :10]
            shares.append(mask[idx].mean(1))
        entry["prompt_top10_coarse_share"] = stats(np.concatenate(shares))
        # the same texts against the all-fine library: what the coarse half would have scored
        t2i_f, i2t_f = ranks(F, T, text_pos)
        entry["t2i_target_coarse_if_all_fine"] = {f"R@{k}": recall(t2i_f[target_coarse], k) for k in (1, 5, 10)}
        lib[name] = entry
    res["library"] = lib
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    cs = res["captions_side"]
    print(f"{label or ''}: 同一张图的余弦中位数 {res['image_cosine_coarse_vs_fine']['p50']:.3f}；描述和自己的图的相似度差 "
          f"平均 {cs['diff_own_image']['mean']:+.4f}；排第一的图相同 描述 {cs['top1_same']:.1%} 短提示词 {res['prompts_side']['top1_same']:.1%}；"
          f"一半粗一半精 文找图 R@1 {lib['half_coarse_a']['t2i']['R@1']:.4f}（全精 {lib['all_fine']['t2i']['R@1']:.4f}，全粗 {lib['all_coarse']['t2i']['R@1']:.4f}）")


if __name__ == "__main__":
    main()
