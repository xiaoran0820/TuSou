#!/usr/bin/env python3
"""Count the weights of a compiled Core ML model (.mlmodelc/model.mil) and estimate compressed sizes.

Only the Python standard library is used, so it runs without coremltools.

Usage:
  python3 Tools/mil_weight_stats.py <model.mlmodelc or model.mil> [--threshold 2048] [--top 10]

What it prints:
  - every weight constant stored in weights/weight.bin (name, dtype, shape, element count), grouped by kind
    (token embedding table / linear / conv / other);
  - the bytes those weights take now;
  - estimated weight bytes after data-free compression with coremltools, assuming that every
    constant with at least --threshold elements is compressed (coremltools' default weight_threshold
    is 2048) and the rest stays float16:
      * 8-bit linear quantization, per output channel (iOS 16+): 1 byte per element + one float16
        scale per output channel;
      * n-bit palettization, one lookup table per tensor (iOS 16+): n/8 bytes per element + 2^n
        float16 table entries per tensor, for n = 8, 6, 4.
These are estimates of weight.bin only: the real file adds 64-byte alignment per blob and a
header, and the model.mil text grows a little because each compressed constant becomes a
constexpr op.
"""
import argparse
import math
import os
import re
import sys

CONST = re.compile(
    r"tensor<(?P<dtype>\w+), \[(?P<shape>[\d, ]*)\]> (?P<var>\S+) = const\(\)\[name = tensor<string, \[\]>\(\"(?P<name>[^\"]+)\"\), "
    r"val = tensor<\w+, \[[\d, ]*\]>\(BLOBFILE\(path = tensor<string, \[\]>\(\"[^\"]+\"\), offset = tensor<uint64, \[\]>\((?P<offset>\d+)\)\)\)\]"
)
BYTES = {"fp16": 2, "fp32": 4, "int8": 1, "uint8": 1, "int32": 4}


def kind_of(name, shape, uses):
    """Classify a weight by the op that consumes it (gather / linear / conv / other)."""
    ops = {u for u in uses}
    if "gather" in ops:
        return "embedding table (gather)"
    if "linear" in ops or "matmul" in ops:
        return "linear / matmul"
    if "conv" in ops:
        return "conv"
    return "other (" + ",".join(sorted(ops)) + ")" if ops else "other"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="path to a .mlmodelc directory or its model.mil")
    ap.add_argument("--threshold", type=int, default=2048, help="smallest tensor that gets compressed (coremltools default 2048)")
    ap.add_argument("--top", type=int, default=8, help="how many of the largest constants to list")
    args = ap.parse_args()

    path = args.model
    if os.path.isdir(path):
        path = os.path.join(path, "model.mil")
    text = open(path, encoding="utf-8").read()
    weight_bin = os.path.join(os.path.dirname(path), "weights", "weight.bin")

    consts = {}
    for m in CONST.finditer(text):
        shape = [int(s) for s in m.group("shape").split(",") if s.strip()]
        consts[m.group("var")] = {
            "name": m.group("name"),
            "dtype": m.group("dtype"),
            "shape": shape,
            "elements": math.prod(shape) if shape else 1,
            "uses": [],
        }
    # find the op type that consumes each constant: "... = <op>(... = <var>, ...)"
    for line in text.splitlines():
        m = re.search(r"= (\w+)\((.*)\)\[name", line)
        if not m:
            continue
        op = m.group(1)
        if op == "const":
            continue
        for var in re.findall(r"= ([A-Za-z_][\w]*)", m.group(2)):
            if var in consts:
                consts[var]["uses"].append(op)

    total_bytes = sum(c["elements"] * BYTES.get(c["dtype"], 2) for c in consts.values())
    big = [c for c in consts.values() if c["elements"] >= args.threshold]
    small = [c for c in consts.values() if c["elements"] < args.threshold]
    big_elems = sum(c["elements"] for c in big)
    small_bytes = sum(c["elements"] * BYTES.get(c["dtype"], 2) for c in small)

    print(f"model: {path}")
    if os.path.exists(weight_bin):
        print(f"weight.bin on disk: {os.path.getsize(weight_bin):,} bytes")
    print(f"weight constants: {len(consts)}, elements {sum(c['elements'] for c in consts.values()):,}, "
          f"bytes {total_bytes:,} (sum of tensors, no alignment)")
    print(f"constants with >= {args.threshold} elements: {len(big)}, elements {big_elems:,} "
          f"({100 * big_elems / max(1, sum(c['elements'] for c in consts.values())):.2f}% of all)")
    print(f"constants below the threshold stay float16: {len(small)}, {small_bytes:,} bytes")

    groups = {}
    for c in consts.values():
        k = kind_of(c["name"], c["shape"], c["uses"])
        g = groups.setdefault(k, [0, 0])
        g[0] += 1
        g[1] += c["elements"]
    print("\nby consumer:")
    for k, (n, e) in sorted(groups.items(), key=lambda kv: -kv[1][1]):
        print(f"  {k:32s} {n:4d} tensors  {e:>12,} elements  {2 * e / 1e6:8.2f} MB as float16")

    print(f"\nlargest {args.top} constants:")
    for c in sorted(consts.values(), key=lambda c: -c["elements"])[: args.top]:
        print(f"  {c['elements']:>12,}  {c['dtype']} {c['shape']}  {c['name']}  <- {','.join(sorted(set(c['uses'])))}")

    # estimates
    out_channels = sum(c["shape"][0] if c["shape"] else 1 for c in big)
    est = {"float16 (now)": total_bytes}
    est["8-bit linear, per channel"] = big_elems * 1 + out_channels * 2 + small_bytes
    for n in (8, 6, 4):
        est[f"{n}-bit palettization, per tensor"] = math.ceil(big_elems * n / 8) + len(big) * (2 ** n) * 2 + small_bytes
    print("\nestimated weight bytes:")
    for k, v in est.items():
        print(f"  {k:34s} {v:>13,}  ({v / 1e6:7.2f} MB, {100 * v / total_bytes:5.1f}%)")


if __name__ == "__main__":
    sys.exit(main())
