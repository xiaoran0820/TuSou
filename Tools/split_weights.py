#!/usr/bin/env python3
# size 会话：把一个 Core ML 模型里要压缩的权重按在网络里出现的先后分成 N 段（参数量大致相等），
# 每段给一个 compress_mobileclip.py 的 --keep 正则：「不在这一段的权重」保持半精度，也就是只压缩这一段。
# 用来找哪一段对压缩最敏感（team/reports/size.md 的分段试验；Tools/keep/m2s0_front.txt 就是 MobileCLIP2-S0
# 图像编码器 6 段里的第 1 段）。
# 用法：<虚拟环境>/bin/python -I Tools/split_weights.py <模型.mlpackage> <段数>
# 输出每段一行：段号 \t 参数量 \t 首个权重名..最后一个权重名 \t 正则
# 只考虑 2,048 个参数以上的权重（和 compress_mobileclip.py 的 weight_threshold 一样）。
import sys, re
import coremltools as ct
import coremltools.optimize.coreml as cto
m = ct.models.MLModel(sys.argv[1], skip_model_load=True)
n = int(sys.argv[2])
meta = cto.get_weights_metadata(m, weight_threshold=2048)
# 按 MIL 程序里的出现顺序
prog = m._mil_program if hasattr(m, "_mil_program") and m._mil_program is not None else None
order = list(meta.keys())
if prog is None:
    from coremltools.converters.mil.frontend.milproto.load import load as milload
    spec = m.get_spec()
    prog = milload(spec, specification_version=spec.specificationVersion, file_weights_dir=m.weights_dir)
pos = {}
for i, op in enumerate(prog.functions["main"].operations):
    if op.op_type == "const" and op.name in meta:
        pos[op.name] = i
order = sorted(meta.keys(), key=lambda k: pos.get(k, 1 << 30))
total = sum(meta[k].val.size for k in order)
chunks, cur, acc = [], [], 0
for k in order:
    cur.append(k); acc += meta[k].val.size
    if acc >= total * (len(chunks) + 1) / n and len(chunks) < n - 1:
        chunks.append(cur); cur = []
chunks.append(cur)
for i, c in enumerate(chunks):
    rx = "^(?!(?:" + "|".join(re.escape(x) for x in c) + ")$)"
    print(f"{i}\t{sum(meta[k].val.size for k in c)}\t{c[0]}..{c[-1]}\t{rx}")
