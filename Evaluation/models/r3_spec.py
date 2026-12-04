#!/usr/bin/env python3
"""size round 3: what a converted image encoder package is, and where Core ML runs its operations.

For each model folder's .mlpackage (and the compiled .mlmodelc next to it) it reports the specification version
(7 = iOS 16, 8 = iOS 17, 9 = iOS 18), the image input's size constraint (one size, or enumerated sizes and the
default; for a multifunction package, per function), the bytes of the weight file and of the whole compiled folder, and Core ML's compute plan with compute
units "all" (MLComputePlan, macOS 14.4 / iOS 17.4 and later): how many operations, and what share of the
estimated cost, Core ML prefers to run on the Neural Engine, the GPU and the CPU. The plan describes the model as
loaded, that is for its default input size; the speed at the other enumerated sizes is measured separately
(evaluate-models modelonly <model>@<size>).

Usage (in ImageSearch/, with the size virtual environment):
  <venv>/bin/python -I Evaluation/models/r3_spec.py <out.json> <model folder or .mlpackage>…
"""
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan

DEVICES = {"MLNeuralEngineComputeDevice": "ane", "MLGPUComputeDevice": "gpu", "MLCPUComputeDevice": "cpu"}


def project_relative(p):
    full = os.path.abspath(p)
    d = os.path.dirname(full)
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, ".git")):
            return os.path.relpath(full, d)
        d = os.path.dirname(d)
    return full


def folder_bytes(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)


def image_constraint(spec):
    desc = spec.description
    if len(desc.functions) > 0:   # multifunction package (specification 9): one input description per function
        out = {"default_function": desc.defaultFunctionName}
        for f in desc.functions:
            out[f.name] = _constraint(f.input[0])
        return out
    return _constraint(desc.input[0])


def _constraint(inp):
    t = inp.type.imageType
    out = {"name": inp.name, "default": [t.width, t.height]}
    which = t.WhichOneof("SizeFlexibility")
    if which == "enumeratedSizes":
        out["enumerated"] = [[s.width, s.height] for s in t.enumeratedSizes.sizes]
    elif which == "imageSizeRange":
        r = t.imageSizeRange
        out["range"] = {"width": [r.widthRange.lowerBound, r.widthRange.upperBound],
                        "height": [r.heightRange.lowerBound, r.heightRange.upperBound]}
    return out


def plan_summary(compiled):
    plan = MLComputePlan.load_from_path(compiled, compute_units=ct.ComputeUnit.ALL)
    functions = plan.model_structure.program.functions
    if list(functions) == ["main"]:
        return _plan_function(plan, functions["main"])
    return {name: _plan_function(plan, f) for name, f in functions.items()}   # multifunction: each function on its own


def _plan_function(plan, function):
    ops = function.block.operations
    count, cost = Counter(), Counter()
    supported_elsewhere = Counter()
    for op in ops:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:   # constants and the like are not dispatched to a device
            continue
        dev = DEVICES.get(type(usage.preferred_compute_device).__name__, type(usage.preferred_compute_device).__name__)
        count[dev] += 1
        c = plan.get_estimated_cost_for_mlprogram_operation(op)
        cost[dev] += c.weight if c is not None else 0.0
        if dev != "ane":
            supported_elsewhere[op.operator_name] += 1
    total = sum(cost.values()) or 1.0
    return {"operations": dict(count), "cost_share": {k: v / total for k, v in cost.items()},
            "not_on_ane_by_operator": dict(supported_elsewhere)}


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out, targets = sys.argv[1], sys.argv[2:]
    result = {"date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "coremltools": ct.__version__, "models": []}
    for t in targets:
        if t.endswith(".mlpackage"):
            pkg = t
        else:
            pkgs = [os.path.join(t, f) for f in sorted(os.listdir(t)) if f.endswith("_image.mlpackage")]
            if len(pkgs) != 1:
                sys.exit(f"{t}: expected one *_image.mlpackage, found {len(pkgs)}")
            pkg = pkgs[0]
        compiled = pkg[: -len(".mlpackage")] + ".mlmodelc"
        spec = ct.models.MLModel(pkg, skip_model_load=True).get_spec()
        row = {"package": project_relative(pkg), "specification_version": spec.specificationVersion,
               "input": image_constraint(spec),
               "package_weight_bytes": os.path.getsize(os.path.join(pkg, "Data", "com.apple.CoreML", "weights", "weight.bin")),
               "package_bytes": folder_bytes(pkg)}
        if os.path.isdir(compiled):
            row["compiled"] = project_relative(compiled)
            row["compiled_bytes"] = folder_bytes(compiled)
            row["compute_plan_all"] = plan_summary(compiled)
        result["models"].append(row)
        p = row.get("compute_plan_all", {})
        plans = p if "operations" not in p else {"": p}
        where = "；".join(f"{name + ' ' if name else ''}算子落点 {q.get('operations')}，估计开销占比 "
                         f"{ {k: round(v, 4) for k, v in q.get('cost_share', {}).items()} }" for name, q in plans.items())
        print(f"{row['package']}: 规格 {row['specification_version']}，输入 {row['input']}，权重 {row['package_weight_bytes']:,} 字节，"
              f"编译后 {row.get('compiled_bytes', 0):,} 字节；{where}", flush=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
