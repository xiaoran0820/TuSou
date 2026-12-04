#!/usr/bin/env python3
"""Compress one Core ML MobileCLIP encoder (.mlpackage) with data-free weight compression that iOS 16 and later
can read (TuSou's minimum is iOS 17), and write a provenance JSON next to it.

Schemes (weights with fewer than 2,048 elements, coremltools' default weight_threshold, stay float16):
  lin8      8-bit linear quantization, symmetric, one float16 scale per output channel (constexpr_affine_dequantize)
  pal8 / pal6 / pal4
            n-bit palettization, one k-means lookup table per weight tensor (constexpr_lut_to_dense)
  fp16      no compression (only useful as a value of --gather)
Mixed schemes:
  --gather SCHEME   scheme for weights read by gather ops (the 49,408 x 512 token embedding table of the text encoder)
  --keep REGEX      keep float16 for weights whose const name matches REGEX (repeatable; see --list for names)
The main scheme and --gather must be the same family (both lin8, or both palN), or --gather fp16.

k-means palettization uses scikit-learn (coremltools falls back to it when kmeans1d is not installed) with
random_state 0, so running this again on the same input gives the same weights.

Usage:
  python -I Tools/compress_mobileclip.py <in.mlpackage> <out.mlpackage> <scheme> [--gather SCHEME] [--keep REGEX ...]
                                         [--workers 8]
  python -I Tools/compress_mobileclip.py <in.mlpackage> --list      # weight names, shapes and consumer ops

Versions used on 2026-12-04: Python 3.13.5, coremltools 9.0, numpy 2.5.5, scikit-learn 1.9.1.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import coremltools as ct
import coremltools.optimize.coreml as cto


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weight_bin(pkg):
    return os.path.join(pkg, "Data", "com.apple.CoreML", "weights", "weight.bin")


def config_for(scheme, workers):
    if scheme == "fp16":
        return None
    if scheme == "lin8":
        return cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel",
                                           weight_threshold=2048)
    m = re.fullmatch(r"pal([1-8])", scheme)
    if m:
        return cto.OpPalettizerConfig(mode="kmeans", nbits=int(m.group(1)), granularity="per_tensor",
                                      weight_threshold=2048, num_kmeans_workers=workers)
    raise SystemExit(f"unknown scheme {scheme}")


def family(scheme):
    return "lin" if scheme == "lin8" else "pal" if scheme.startswith("pal") else "fp16"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output", nargs="?")
    ap.add_argument("scheme", nargs="?")
    ap.add_argument("--gather")
    ap.add_argument("--keep", action="append", default=[])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    model = ct.models.MLModel(args.input, skip_model_load=True)
    meta = cto.get_weights_metadata(model, weight_threshold=2048)
    if args.list:
        for name, w in sorted(meta.items(), key=lambda kv: -kv[1].val.size):
            consumers = sorted({c.op_type for c in w.child_ops})
            print(f"{w.val.size:>12,}  {str(w.val.shape):22s} {name}  <- {','.join(consumers)}")
        return
    if not (args.output and args.scheme):
        ap.error("output and scheme are required")
    if args.gather and family(args.gather) not in (family(args.scheme), "fp16"):
        ap.error("--gather must be the same family as the main scheme, or fp16")

    keep = {name for name in meta for rx in args.keep if re.search(rx, name)}
    op_type_configs = {}
    if args.gather:
        op_type_configs["gather"] = config_for(args.gather, args.workers)
    config = cto.OptimizationConfig(global_config=config_for(args.scheme, args.workers),
                                    op_type_configs=op_type_configs,
                                    op_name_configs={name: None for name in keep})
    start = time.time()
    if family(args.scheme) == "lin":
        out = cto.linear_quantize_weights(model, config)
    else:
        out = cto.palettize_weights(model, config)
    seconds = time.time() - start
    out.save(args.output)

    spec = out.get_spec()
    info = {
        "input": os.path.abspath(args.input),
        "input_weight_sha256": sha256(weight_bin(args.input)),
        "input_weight_bytes": os.path.getsize(weight_bin(args.input)),
        "scheme": args.scheme, "gather": args.gather, "kept_float16": sorted(keep),
        "weights_considered": len(meta),
        "output_weight_bytes": os.path.getsize(weight_bin(args.output)),
        "output_weight_sha256": sha256(weight_bin(args.output)),
        "specification_version": spec.specificationVersion,
        "seconds": round(seconds, 1),
        "versions": {"python": sys.version.split()[0], "coremltools": ct.__version__, "numpy": np.__version__},
        "command": " ".join(["Tools/compress_mobileclip.py"] + sys.argv[1:]),
    }
    try:
        import sklearn
        info["versions"]["scikit-learn"] = sklearn.__version__
    except ImportError:
        pass
    with open(args.output.rstrip("/") + ".json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
