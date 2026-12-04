#!/usr/bin/env python3
"""size round 3: one package that holds the image encoder at two input sizes as a multifunction model
(coremltools 8+, Core ML on iOS 18 / macOS 15 and later, specification version 9). Each function is a whole
single-size image encoder (fixed input size, so it can run on the Neural Engine like the single-size packages);
coremltools stores a weight blob once when the functions' weights are byte-identical. The app would pick the
function with MLModelConfiguration.functionName. For 8 bits, palettize the result with Tools/compress_mobileclip.py
(pal8), so that both functions are palettized from the same weights.

Usage (in ImageSearch/, with the size virtual environment):
  <venv>/bin/python -I Evaluation/models/r3_multifunction.py <out.mlpackage> <default function> <name>=<model.mlpackage>…
"""
import json
import os
import sys

import coremltools as ct


def project_relative(p):
    full = os.path.abspath(p)
    d = os.path.dirname(full)
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, ".git")):
            return os.path.relpath(full, d)
        d = os.path.dirname(d)
    return full


def weight_bytes(pkg):
    d = os.path.join(pkg, "Data", "com.apple.CoreML", "weights")
    return {f: os.path.getsize(os.path.join(d, f)) for f in sorted(os.listdir(d))}


def main():
    args = sys.argv[1:]
    if len(args) < 3:
        sys.exit(__doc__)
    out, default, specs = args[0], args[1], [a.split("=", 1) for a in args[2:]]
    desc = ct.utils.MultiFunctionDescriptor()
    for name, path in specs:
        desc.add_function(path, src_function_name="main", target_function_name=name)
    desc.default_function_name = default
    ct.utils.save_multifunction(desc, out)
    report = {"functions": {name: project_relative(path) for name, path in specs}, "default": default,
              "weights": weight_bytes(out), "inputs": {name: weight_bytes(path) for name, path in specs}}
    print(f"{out}: 权重文件 {report['weights']}（各函数原来的 {report['inputs']}）", flush=True)
    with open(os.path.splitext(out)[0] + "_multifunction.json", "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
