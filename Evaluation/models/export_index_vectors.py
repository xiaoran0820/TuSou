#!/usr/bin/env python3
"""Export the image vectors of an App-format index (IndexStore: table images, column clip = 512 little-endian Float16,
the id is the COCO image id) into a vector folder for `evaluate-models recall` and paired.py (image.f32 + image_ids.txt),
in the order of a reference image_ids.txt, so that paired.py can compare it with the other folders.

Used after `bench reembed … --path quick` (the App's pass-1 way of preparing the input) on a copy of the COCO index.
The vectors stay exactly as the App stores them (Float16, normalized by the App).

Usage (in ImageSearch/): python -I Evaluation/models/export_index_vectors.py <index.sqlite> <reference image_ids.txt> <out dir>
Needs NumPy. Opens the database read-only (immutable), never writes it.
"""
import os
import sqlite3
import sys

import numpy as np


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    db, ref, out = sys.argv[1:]
    con = sqlite3.connect(f"file:{os.path.abspath(db)}?immutable=1", uri=True)
    rows = {int(i): blob for i, blob in con.execute("SELECT id, clip FROM images WHERE clip IS NOT NULL")}
    con.close()
    ids = [int(x) for x in open(ref).read().split()]
    missing = [i for i in ids if i not in rows]
    if missing:
        sys.exit(f"{len(missing)} images have no vector, e.g. {missing[:3]}")
    v = np.stack([np.frombuffer(rows[i], dtype="<f2").astype(np.float32) for i in ids])
    if v.shape != (len(ids), 512):
        sys.exit(f"unexpected shape {v.shape}")
    os.makedirs(out, exist_ok=True)
    v.astype("<f4").tofile(os.path.join(out, "image.f32"))
    with open(os.path.join(out, "image_ids.txt"), "w") as f:
        f.write("\n".join(map(str, ids)))
    n = np.linalg.norm(v, axis=1)
    print(f"{len(ids)} vectors exported to {out} (norm {n.min():.4f} to {n.max():.4f})")


if __name__ == "__main__":
    main()
