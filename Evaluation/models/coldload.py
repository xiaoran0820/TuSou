#!/usr/bin/env python3
"""First and second load time of compiled Core ML models (compute units "all").

Core ML keeps what it compiled for the Neural Engine per model location, so a model copied to a new folder is
compiled again on its first load: this approximates the first launch after installing the app (on a Mac, not on
an iPhone). Each round copies every model to a fresh folder, times the first load, then loads the same copy again
(second load), and deletes the copy; the models take turns within each round. Medians of the rounds are reported.
A model written as <model.mlmodelc>#<function> loads that function of a multifunction package (macOS 15 and later).
A model written as <model.mlmodelc>@<size>[,<size>…] (an image encoder whose input is called "image") also gets one
prediction of a blank square image at each of these sizes right after each load, timed separately: with several
enumerated input sizes, Core ML may prepare a size only when it is first used.

Usage (in ImageSearch/, with the size virtual environment, which has coremltools):
  <venv>/bin/python -I Evaluation/models/coldload.py <scratch dir> <out.json> <model.mlmodelc[#function][@size,…]>... [--rounds N]
"""
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone

import coremltools as ct


def project_relative(p):
    """Path as written into result files: relative to the project root (the first folder upwards that has .git,
    e.g. models/size/m2s0/fp16/…), so the files carry no user name; paths outside any project are kept as given."""
    full = os.path.abspath(p)
    d = os.path.dirname(full)
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, ".git")):
            return os.path.relpath(full, d)
        d = os.path.dirname(d)
    return full


def main():
    args = sys.argv[1:]
    rounds = 3
    if "--rounds" in args:
        i = args.index("--rounds")
        rounds = int(args[i + 1])
        del args[i:i + 2]
    if len(args) < 3:
        sys.exit(__doc__)
    work, out = args[0], args[1]
    specs = []   # (argument as given, model folder, sizes to predict at)
    for a in args[2:]:
        path, _, sizes = a.rpartition("@") if "@" in a else (a, "", "")
        path, _, function = path.rpartition("#") if "#" in path else (path, "", "")
        specs.append((a, path, [int(x) for x in sizes.split(",")] if sizes else [], function or None))
    times = {a: ([], []) for a, _, _, _ in specs}
    predict = {a: ({s: [] for s in sizes}, {s: [] for s in sizes}) for a, _, sizes, _ in specs}
    blank = {}
    for _ in range(rounds):
        for a, src, sizes, function in specs:
            d = tempfile.mkdtemp(prefix="coldload-", dir=work)
            try:
                dst = os.path.join(d, os.path.basename(src.rstrip("/")))
                shutil.copytree(src, dst)
                for k in (0, 1):
                    t = time.perf_counter()
                    if function:
                        m = ct.models.CompiledMLModel(dst, compute_units=ct.ComputeUnit.ALL, function_name=function)
                    else:
                        m = ct.models.CompiledMLModel(dst, compute_units=ct.ComputeUnit.ALL)
                    times[a][k].append((time.perf_counter() - t) * 1000)
                    for s in sizes:
                        if s not in blank:
                            from PIL import Image
                            blank[s] = Image.new("RGB", (s, s), (128, 128, 128))
                        t = time.perf_counter()
                        m.predict({"image": blank[s]})
                        predict[a][k][s].append((time.perf_counter() - t) * 1000)
                    del m
            finally:
                shutil.rmtree(d, ignore_errors=True)
    result = {"date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "rounds": rounds, "compute_units": "all",
              "coremltools": ct.__version__, "models": []}
    for a, src, sizes, function in specs:
        first, second = times[a]
        row = {"model": project_relative(src) + (f"#{function}" if function else ""), "first_ms": first, "second_ms": second,
               "first_median_ms": statistics.median(first), "second_median_ms": statistics.median(second)}
        extra = ""
        if sizes:
            p1, p2 = predict[a]
            row["predict_sizes"] = sizes
            row["first_load_predict_ms"] = {str(s): p1[s] for s in sizes}
            row["second_load_predict_ms"] = {str(s): p2[s] for s in sizes}
            row["first_load_predict_median_ms"] = {str(s): statistics.median(p1[s]) for s in sizes}
            row["second_load_predict_median_ms"] = {str(s): statistics.median(p2[s]) for s in sizes}
            extra = "  加载后第一次预测 " + "，".join(
                f"{s}：{statistics.median(p1[s]):.0f} / {statistics.median(p2[s]):.0f} ms" for s in sizes) + "（第一次 / 第二次加载后）"
        result["models"].append(row)
        print(f"{a}  第一次 {statistics.median(first):.0f} ms（{' / '.join(f'{x:.0f}' for x in first)}）  "
              f"第二次 {statistics.median(second):.0f} ms{extra}", flush=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
