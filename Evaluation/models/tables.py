#!/usr/bin/env python3
"""Print the Markdown tables of team/reports/size.md from the result files in Evaluation/models/results/
(recall_*.json, paired_*.json, compare_*.json, dev_*.json, prompts_*.json, modelonly_*.json, textonly_*.json,
package_sizes.tsv) and the weight files of the compressed models ($SIZE/<family>/<variant>/), so the numbers
in the report are copied by a program, not by hand. `paths` lists the compiled models of each route (absolute
paths, checked to exist) for the speed and accuracy sessions.

Round 3 (r3_*.json, modelonly_r3_*.json, coldload_r3_*.json): `small` (speed and accuracy of MobileCLIP2-S2 at smaller
image inputs), `thumbs` (bench's pass-1 step times), `multi` (one package with two input sizes), `units` (match with
PyTorch per compute unit), `mixed` (coarse and fine vectors side by side).

Usage: python3 Evaluation/models/tables.py [routes|variants|combos|dev|prompts|sens|speed|packages|paths|small|thumbs|multi|units|mixed] ...
(no argument: all)
Standard library only.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
while not os.path.isdir(os.path.join(ROOT, "models")) and ROOT != "/":
    ROOT = os.path.dirname(ROOT)
SIZE = os.environ.get("SIZE", os.path.join(ROOT, "models", "size"))
FAMILIES = {"s2": ("现在的 MobileCLIP-S2（Apple 的 Core ML）", "mobileclip_s2", "s2_fp16_all"),
            "m2s0": ("MobileCLIP2-S0（我转的）", "mobileclip2_s0", "m2s0_fp16"),
            "m2s2": ("MobileCLIP2-S2（我转的）", "mobileclip2_s2", "m2s2_fp16")}
NAMES = {"lin8": "8 位线性", "pal8": "8 位调色板", "pal6": "6 位调色板", "pal4": "4 位调色板"}


FAM_ORDER = ["s2", "s0v1", "m2s0", "m2s2"]


def name_key(n):   # 组合名排序：家族（现在的 S2、第一代 S0、MobileCLIP2-S0、MobileCLIP2-S2），再按压得多少（名字里的「-」个数）
    fam = n.split("_", 1)[0]
    return (FAM_ORDER.index(fam) if fam in FAM_ORDER else 99, n.count("-"), n)


def short(path):   # 结果文件里的模型路径（相对项目根，如 models/size/m2s0/fp16/…；早先的文件是绝对路径）去掉 models/size/
    for prefix in (SIZE + "/", "models/size/"):
        if path.startswith(prefix):
            return path[len(prefix):]
    return path


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


KEEPS = {"front": "最前面一段（约 18% 的参数）保持半精度"}


def describe(v):
    if v == "fp16":
        return "半精度"
    part, spec = v.split("-", 1)
    spec, _, keep = spec.partition("-k")
    main, _, gather = spec.partition("+g")
    who = "图像" if part == "img" else "文本"
    if gather:
        text = f"{who}：词向量表 {NAMES[gather]}，其余 {NAMES[main]}"
    else:
        text = f"{who} {NAMES[main]}"
    return text + (f"，{KEEPS.get(keep, keep)}" if keep else "")


def weight_bytes(fam, v, kind):
    prefix = FAMILIES[fam][1]
    d = os.path.join(SIZE, fam, v if v != "fp16" else "fp16")
    if fam == "s2" and v == "fp16":
        d = os.path.join(SIZE, "s2", "fp16")
    for pat in (f"{prefix}_{kind}.mlmodelc/weights/weight.bin", f"{prefix}_{kind}.mlpackage/Data/com.apple.CoreML/weights/weight.bin"):
        p = os.path.join(d, pat)
        if os.path.exists(p):
            return os.path.getsize(p)
    return None


def r3(d):
    return " / ".join(f"{d[f'R@{k}'] * 100:.2f}" for k in (1, 5, 10))


def pct(x):
    return f"{x * 100:+.2f}"


def both(pr):   # 配对比较的 R@1 差别，两个方向：「文找图 −0.22 [−0.51, +0.07]；图找文 …」
    if not pr:
        return "—"
    out = []
    for k in ("text_to_image", "image_to_text"):
        r = pr["all"][k]["R@1"]
        out.append(f"{pct(r['B_minus_A'])} [{pct(r['ci95'][0])}, {pct(r['ci95'][1])}]")
    return "；".join(out)


def variants():
    for fam, (title, prefix, base) in FAMILIES.items():
        rows = []
        def order(v):   # 图像在前；位数从多到少；同位数线性在前；混合的放在同主方案之后
            part, spec = v.split("-", 1)
            spec, _, keep = spec.partition("-k")
            main, _, gather = spec.partition("+g")
            return (part != "img", -int(main[-1]), not main.startswith("lin"), -(int(gather[-1]) if gather else 99), keep)
        dirs = ["fp16"] + sorted((os.path.basename(p) for p in glob.glob(os.path.join(SIZE, fam, "img-*")) + glob.glob(os.path.join(SIZE, fam, "txt-*"))), key=order)
        for v in dirs:
            rec = load(f"recall_{base if v == 'fp16' else fam + '_' + v}.json")
            if rec is None:
                continue
            kind = "image" if v.startswith("img") else "text"
            if v == "fp16":
                wb = f"图像 {weight_bytes(fam, v, 'image') / 1e6:.1f} + 文本 {weight_bytes(fam, v, 'text') / 1e6:.1f}"
            else:
                wb = f"{weight_bytes(fam, v, kind) / 1e6:.1f}"
            diff = both(load(f"paired_{fam}_{v}.json"))
            cmp_ = load(f"compare_{fam}_{v}.json")
            cos = "—"
            if cmp_:
                c = cmp_.get("image") or cmp_.get("text")
                cos = f"{c['mean']:.4f} / {c['p01']:.4f} / {c['min']:.4f}"
            a, val = rec["all"], rec["val"]
            rows.append(f"| {describe(v)} | {wb} | {r3(a['text_to_image'])} | {r3(a['image_to_text'])} | "
                        f"{val['text_to_image']['R@1'] * 100:.2f} | {diff} | {cos} |")
        if rows:
            print(f"\n**{title}**（权重 MB = 10⁶ 字节；COCO 5,000 张，计算单元 all）\n")
            print("| 变体（另一个编码器保持半精度） | 权重 MB | 文找图 R@1 / 5 / 10 | 图找文 R@1 / 5 / 10 | 验证半 文找图 R@1 | R@1 和半精度比（95% 区间）：文找图；图找文 | 向量余弦 平均 / 最差 1% / 最差 |")
            print("| --- | ---: | --- | --- | ---: | --- | --- |")
            print("\n".join(rows))


def combos():
    print("\n| 组合 | 文找图 R@1 / 5 / 10 | 图找文 R@1 / 5 / 10 | 验证半 文找图 R@1 | R@1 和同一模型半精度比（95% 区间）：文找图；图找文 |")
    print("| --- | --- | --- | ---: | --- |")
    for p in sorted(glob.glob(os.path.join(RES, "recall_*+*.json")), key=lambda p: name_key(os.path.basename(p)[len("recall_"):-5])):
        name = os.path.basename(p)[len("recall_"):-5]
        if "+txt-" not in name:   # 只压一个编码器的（如 m2s0_txt-pal6+gpal4）在上面的变体表里
            continue
        rec = json.load(open(p))
        diff = both(load(f"paired_{name}.json"))
        a, val = rec["all"], rec["val"]
        print(f"| {name} | {r3(a['text_to_image'])} | {r3(a['image_to_text'])} | {val['text_to_image']['R@1'] * 100:.2f} | {diff} |")


def dev():
    print("\n| 模型 | D：App 的搜索 P@5 / R@5 / MRR | D 默认展示（其中无关） | E：只用 MobileCLIP P@5 / R@5 / MRR |")
    print("| --- | --- | --- | --- |")
    for p in sorted(glob.glob(os.path.join(RES, "dev_*.json")), key=lambda p: name_key(os.path.basename(p)[4:-5])):
        d = json.load(open(p))
        s = {x["config"][0]: x for x in d["summary"]}
        D, E = s["D"], s["E"]
        print(f"| {os.path.basename(p)[4:-5]} | {D['precision@5']:.3f} / {D['recall@5']:.3f} / {D['mrr']:.3f} | "
              f"{D['shown']}（{D['shown_irrelevant']}） | {E['precision@5']:.3f} / {E['recall@5']:.3f} / {E['mrr']:.3f} |")


def local(iso):   # 结果文件里是 UTC，报告里写本机时间
    from datetime import datetime
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone().strftime("%m-%d %H:%M")


def speed():
    for name in sorted(glob.glob(os.path.join(RES, "modelonly_*.json"))):
        d = json.load(open(name))
        print(f"\n{os.path.basename(name)}（本机时间 {local(d['date'])}，{d['images']} 张，{d['rounds']} 轮）\n")
        print("| 图像模型 | 4 路 ms/张（中位数） | 1 路 ms/张 | 一万张光模型（4 路） | 加载 ms（中位数） |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for m in d["models"]:
            load_ms = f"{m['load_median_ms']:.0f}" if "load_median_ms" in m else "—"
            print(f"| {short(m['model'])} | {m['lanes4_median_ms']:.3f} | {m['lanes1_median_ms']:.3f} | {m['lanes4_median_ms'] * 10:.1f} 秒 | {load_ms} |")
    for name in sorted(glob.glob(os.path.join(RES, "textonly_*.json"))):
        d = json.load(open(name))
        print(f"\n{os.path.basename(name)}（本机时间 {local(d['date'])}，{d['captions']} 条，{d['rounds']} 轮）\n")
        print("| 文本模型 | 每条 ms（中位数） | 加载 ms（中位数） |")
        print("| --- | ---: | ---: |")
        for m in d["models"]:
            print(f"| {short(m['model'])} | {m['caption_ms_median']:.2f} | {m['load_median_ms']:.0f} |")
    for name in sorted(glob.glob(os.path.join(RES, "coldload_*.json"))):
        d = json.load(open(name))
        print(f"\n{os.path.basename(name)}（本机时间 {local(d['date'])}，{d['rounds']} 轮，模型交替）\n")
        print("| 模型 | 第一次加载 ms（复制到新文件夹后，要为神经网络引擎重新编译；中位数） | 第二次加载 ms（中位数） |")
        print("| --- | ---: | ---: |")
        for m in d["models"]:
            print(f"| {short(m['model'])} | {m['first_median_ms']:.0f} | {m['second_median_ms']:.0f} |")


def prompts():
    print("\n| 文本编码器 | 提示词向量余弦 平均 / 最差 1% / 最差 | 排第一的图相同 | 前 10 张平均重合 | 前 10 张重合不到一半的提示词 |")
    print("| --- | --- | ---: | ---: | ---: |")
    names = [os.path.basename(p)[len("prompts_"):-5] for p in glob.glob(os.path.join(RES, "prompts_*.json"))]
    def key(n):
        fam, v = n.split("_", 1)
        return (list(FAMILIES).index(fam), v)
    for n in sorted(names, key=key):
        d = load(f"prompts_{n}.json")
        fam, v = n.split("_", 1)
        print(f"| {FAMILIES[fam][0].split('（')[0]} {describe(v)} | {d['cosine_mean']:.4f} / {d['cosine_p01']:.4f} / {d['cosine_min']:.4f} | "
              f"{d['top1_same'] * 100:.1f}% | {d['top10_overlap_mean'] * 100:.1f}% | {d['top10_overlap_below_half'] * 100:.1f}% |")


def sens():
    import re
    print("\n| 只压缩的那一段（MobileCLIP2-S0 图像编码器，8 位调色板，其余半精度） | 参数量 | 文找图 R@1 和半精度比（95% 区间） | 图像向量余弦 平均 / 最差 1% |")
    print("| --- | ---: | --- | --- |")
    for p in sorted(glob.glob(os.path.join(RES, "paired_m2s0_sens-pal8-c*.json"))):
        name = os.path.basename(p)[len("paired_"):-5]
        d = json.load(open(p))
        m = re.search(r"\((\d+) params: ([^)]*)\)", d.get("label") or "")
        p1 = d["all"]["text_to_image"]["R@1"]
        c = load(f"compare_{name}.json")
        c = c.get("image") or c.get("text")
        seg = int(name[-1]) + 1
        print(f"| 第 {seg} 段（{m.group(2) if m else '?'}） | {int(m.group(1)):,} | {pct(p1['B_minus_A'])} [{pct(p1['ci95'][0])}, {pct(p1['ci95'][1])}] | "
              f"{c['mean']:.4f} / {c['p01']:.4f} |")


def packages():
    p = os.path.join(RES, "package_sizes.tsv")
    rows = sorted([l.rstrip("\n").split("\t") for l in open(p)][1:], key=lambda r: name_key(r[0]))
    print("\n| 组合 | 整包字节 | MB | MiB | 图像模型 MB | 文本模型 MB | ipa MB |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, total, du, ib, tb, ipa in rows:
        t = int(total)
        print(f"| {name} | {t:,} | {t / 1e6:.1f} | {t / 1048576:.1f} | {int(ib) / 1e6:.1f} | {int(tb) / 1e6:.1f} | {int(ipa) / 1e6:.1f} |")


# 给用户选的总表：每条路线的组合名（整包、开发集、COCO 组合结果）、短提示词核对用的文本变体、测速用的图像 / 文本模型目录
ROUTES = [
    ("现在", "MobileCLIP-S2，不压缩（半精度）", "s2_fp16", None, "s2/fp16", "s2/fp16", "s2"),
    ("1", "S2：图像 8 位线性 + 文本 6 位调色板", "s2_img-lin8+txt-pal6", "s2_txt-pal6", "s2/img-lin8", "s2/txt-pal6", "s2"),
    ("1′", "S2：只压文本（6 位调色板）", "s2_fp16+txt-pal6", "s2_txt-pal6", "s2/fp16", "s2/txt-pal6", "s2"),
    ("2a", "MobileCLIP2-S0：图像 8 位调色板（最前面约 18% 的参数保持半精度）+ 文本 6 位调色板", "m2s0_img-pal8-kfront+txt-pal6", "m2s0_txt-pal6",
     "m2s0/img-pal8-kfront", "m2s0/txt-pal6", "m2s0"),
    ("2a 稳妥", "MobileCLIP2-S0：只压文本（6 位调色板）", "m2s0_fp16+txt-pal6", "m2s0_txt-pal6", "m2s0/fp16", "m2s0/txt-pal6", "m2s0"),
    ("2a 更小", "2a，再把词向量表压到 4 位", "m2s0_img-pal8-kfront+txt-pal6+gpal4", "m2s0_txt-pal6+gpal4", "m2s0/img-pal8-kfront",
     "m2s0/txt-pal6+gpal4", "m2s0"),
    ("2b", "MobileCLIP2-S2：图像 8 位调色板 + 文本 6 位调色板", "m2s2_img-pal8+txt-pal6", "m2s2_txt-pal6", "m2s2/img-pal8", "m2s2/txt-pal6", "m2s2"),
    ("2b′", "MobileCLIP2-S2：只压文本（6 位调色板）", "m2s2_fp16+txt-pal6", "m2s2_txt-pal6", "m2s2/fp16", "m2s2/txt-pal6", "m2s2"),
]
# 一万张到「能按画面搜」：leader 复核的端到端（team/BASELINE.md 第五节，半精度的模型；压缩版没有量端到端）
END_TO_END = {"s2": "17.6 秒（4 路、8 路一样）", "m2s0": "4 路 10.5 秒，6 路 7.9 秒，8 路 7.7 秒", "m2s2": "没量；图像模型和 S2 一样快，应同 S2"}


def routes():
    sizes = {r[0]: int(r[1]) for r in (l.rstrip("\n").split("\t") for l in list(open(os.path.join(RES, "package_sizes.tsv")))[1:])}
    img = {short(m["model"]).rsplit("/", 1)[0]: m for m in load("modelonly_round2_final_images.json")["models"]}
    txt = {short(m["model"]).rsplit("/", 1)[0]: m for m in load("textonly_round2_final_texts.json")["models"]}
    cold = {short(m["model"]): m["first_median_ms"] for m in load("coldload_round2_final.json")["models"]}
    base = load("recall_s2_fp16_all.json")["all"]["text_to_image"]["R@1"]
    print("\n| 路线 | 模型和压缩 | 整包 MB（MiB） | COCO 文找图 R@1 / 5 / 10 | R@1 和现在比（95% 区间）：文找图；图找文 | 开发集 D：P@5（默认展示里无关的张数） | 短查询排第一的图和不压缩时相同 | 图像模型 ms/张（4 路） | 文本模型 ms/条 | 第一次加载 ms：图像 / 文本 | 一万张能按画面搜（半精度版，leader 复核） |")
    print("| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |")
    for route, what, combo, pv, iv, tv, fam in ROUTES:
        rec = load(f"recall_{'s2_fp16_all' if combo == 's2_fp16' else combo}.json")
        r1 = rec["all"]["text_to_image"]["R@1"]
        dv = {x["config"][0]: x for x in load(f"dev_{combo}.json")["summary"]}["D"]
        pr = f"{load(f'prompts_{pv}.json')['top1_same'] * 100:.1f}%" if pv else "—"
        t = sizes[combo]
        print(f"| {route} | {what} | {t / 1e6:.1f}（{t / 1048576:.1f}） | {r3(rec['all']['text_to_image'])} | {both(load(f"paired_vs_s2_{combo}.json")) if combo != 's2_fp16' else '—（图找文 R@1 ' + format(rec['all']['image_to_text']['R@1'] * 100, '.2f') + '）'} | "
              f"{dv['precision@5']:.3f}（{dv['shown_irrelevant']}） | {pr} | {img[iv]['lanes4_median_ms']:.3f} | {txt[tv]['caption_ms_median']:.2f} | "
              f"{cold[short(img[iv]['model'])]:.0f} / {cold[short(txt[tv]['model'])]:.0f} | {END_TO_END[fam]} |")


def paths():   # 给 speed、accuracy：每条路线的模型文件（编译好的 .mlmodelc，绝对路径）；核对文件都在、链接目录指向的就是这两个模型
    print("\n| 路线 | 图像模型 | 文本模型 | 两个模型按 App 文件名链接在一起的目录 |")
    print("| --- | --- | --- | --- |")
    for route, what, combo, pv, iv, tv, fam in ROUTES:
        prefix = FAMILIES[fam][1]
        im = os.path.join(SIZE, iv, f"{prefix}_image.mlmodelc")
        tx = os.path.join(SIZE, tv, f"{prefix}_text.mlmodelc")
        for p in (im, tx):
            if not os.path.isfile(os.path.join(p, "coremldata.bin")):
                sys.exit(f"没有编译好的模型：{p}")
        link = os.path.join(SIZE, "as-app-names", combo)
        if os.path.isdir(link):
            for kind, p in (("image", im), ("text", tx)):
                if os.path.realpath(os.path.join(link, f"mobileclip_s2_{kind}.mlmodelc")) != os.path.realpath(p):
                    sys.exit(f"{link} 里的 {kind} 模型不是 {p}")
            shown = f"`{link}`"
        else:
            shown = "—（就是 App 里现在的模型）" if combo == "s2_fp16" else "—"
        print(f"| {route} | `{im}` | `{tx}` | {shown} |")


# ---- 第三轮（2026-12-04）：MobileCLIP2-S2 的小输入、一个包两种尺寸、粗精向量并存 ----
# 模型的写法同 run_round3.sh：m2s2_192/fp16、m2s2_192/img-pal8（第三轮，在 $SIZE/r3/ 下）；m2s2/fp16、m2s2/img-pal8（256，第二轮的）

R3_ROWS = [   # (模型, 输入边长, 说明)
    ("m2s2_128/fp16", 128, "半精度，任务书范围外"), ("m2s2_160/fp16", 160, "半精度"), ("m2s2_176/fp16", 176, "半精度"), ("m2s2_192/fp16", 192, "半精度"),
    ("m2s2_208/fp16", 208, "半精度"), ("m2s2_224/fp16", 224, "半精度"), ("m2s2/fp16", 256, "半精度，对照"),
    ("m2s2_192/img-pal8", 192, "图像 8 位调色板"), ("m2s2_224/img-pal8", 224, "图像 8 位调色板"),
    ("m2s2/img-pal8", 256, "图像 8 位调色板，就是 2b 的图像模型"),
]
R3_REFS = [("m2s0/img-pal8-kfront", "2a，MobileCLIP2-S0"), ("s2/fp16", "现在的 S2")]


def r3_key(path):   # 结果文件里的模型路径 → run_round3.sh 的写法（m2s2_192/fp16、m2s2_multi192-256/fp16@192、…#size192）
    p = short(path)
    size = fn = ""
    if "@" in p:
        p, size = p.rsplit("@", 1)
        size = "@" + size
    if "#" in p:
        p, fn = p.rsplit("#", 1)
        fn = "#" + fn
    if p.startswith("r3/"):
        p = p[3:]
    return p.rsplit("/", 1)[0] + fn + size


def r3_paired():   # (B, A) → 配对比较结果，按结果里的说明「B vs A（第 1 步的做法）」
    out = {}
    for p in glob.glob(os.path.join(RES, "r3_paired_*.json")):
        d = json.load(open(p))
        b, a = d["label"].split("（")[0].split(" vs ")
        out[(b.strip(), a.strip())] = d
    return out


def r3_e2e():   # 模型 → 路数 → 汇总（3 次中位数等）
    out = {}
    for p in sorted(glob.glob(os.path.join(RES, "r3_e2e_*.json"))):
        for row in json.load(open(p)).get("summary", []):
            out.setdefault(r3_key(row["image_model"]), {})[row["lanes"]] = row
    return out


def r3_modelonly():
    out = {}
    # 同一个模型在几批里都量过时，以先列的那批为准：尺寸一批、8 位调色板一批（和同尺寸的半精度一起量）、128 一批，
    # 都是 500 张 6 轮；enumerated shapes 那批只有 100 张 3 轮，多函数包那批是为了和多函数包比，都排在后面
    names = ["modelonly_r3_images.json", "modelonly_r3_pal8.json", "modelonly_r3_s128.json", "modelonly_r3_multi.json"]
    names += sorted(os.path.basename(p) for p in glob.glob(os.path.join(RES, "modelonly_r3_*.json")) if os.path.basename(p) not in names)
    for name in names:
        d = load(name)
        for m in (d or {}).get("models", []):
            out.setdefault(r3_key(m["model"]), m)
    return out


def r3_recall(key):
    return load(f"r3_recall_quick_{key.replace('/', '_')}.json")


def small():   # 第 1、2 条：每个尺寸多快、多准
    e2e, mo, pr = r3_e2e(), r3_modelonly(), r3_paired()
    print("\n| 图像模型 | 输入边长 | 只算图像模型 ms/张（4 路） | 一万张光图像模型 | 一万张到能按画面搜：4 / 6 / 8 路（各 3 次中位数） | "
          "文找图 R@1 / 5 / 10 | 图找文 R@1 / 5 / 10 |")
    print("| --- | ---: | ---: | ---: | --- | --- | --- |")
    for key, size, what in R3_ROWS + [(k, 256, w) for k, w in R3_REFS]:
        rec = r3_recall(key)
        if rec is None:
            continue
        m = mo.get(key)
        ms = f"{m['lanes4_median_ms']:.3f}" if m else "—"
        tenk = f"{m['lanes4_median_ms'] * 10:.1f} 秒" if m else "—"
        runs = e2e.get(key, {})
        e = " / ".join(f"{runs[l]['searchable_median_s']:.2f}" + ("" if runs[l]["runs"] >= 3 else f"（{runs[l]['runs']} 次）")
                       if l in runs else "—" for l in (4, 6, 8)) + " 秒" if runs else "—"
        a = rec["all"]
        print(f"| {key}（{what}） | {size} | {ms} | {tenk} | {e} | {r3(a['text_to_image'])} | {r3(a['image_to_text'])} |")
    print("\n| 图像模型 | R@1 和 256 半精度比：文找图；图找文（95% 区间） | 和 2a 比 | 和现在的 S2 比 | 和 2b 比 | 8 位调色板和同尺寸半精度比 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for key, size, what in R3_ROWS:
        if r3_recall(key) is None:
            continue
        cells = [both(pr.get((key, ref))) for ref in ("m2s2/fp16", "m2s0/img-pal8-kfront", "s2/fp16", "m2s2/img-pal8")]
        cells.append(both(pr.get((key, key.replace("img-pal8", "fp16")))) if "pal8" in key else "—")
        print(f"| {key} | " + " | ".join("—（就是它）" if key == ref else c for c, ref in
                                         zip(cells, ("m2s2/fp16", "m2s0/img-pal8-kfront", "s2/fp16", "m2s2/img-pal8", ""))) + " |")


def thumbs():   # 第 5 条：bench 第 1 步的分段时间（每张图在一路里的平均，3 次中位数）
    e2e = r3_e2e()
    print("\n| 图像模型 | 输入边长 | 读小图 ms/张：4 / 6 / 8 路 | 预处理 ms/张（4 路） | MobileCLIP ms/张：4 / 6 / 8 路 |")
    print("| --- | ---: | --- | ---: | --- |")
    for key, size, what in R3_ROWS:
        runs = e2e.get(key)
        if not runs:
            continue
        st = {l: runs[l]["pass1_steps_ms_median"] for l in runs}
        f = lambda step: " / ".join(f"{st[l][step]:.2f}" if l in st else "—" for l in (4, 6, 8))
        pre = f"{st[4]['预处理']:.2f}" if 4 in st else "—"
        print(f"| {key} | {size} | {f('读小图')} | {pre} | {f('MobileCLIP')} |")
    d = load("r3_thumbs.json")
    if d:
        base = {r["short_side"]: r["median_ms"] for r in d["sides"]}.get(256)
        print(f"\n单线程只读小图（App 的 QuickEmbedding.fileThumbnail，COCO 前 {d['images']} 张，文件已在缓存里，{d['rounds']} 轮中位数，本机时间 {local(d['date'])}）\n")
        groups = [(g["original"], g["images"]) for g in d["sides"][0].get("by_original_size", [])]   # 按原图尺寸分组（横竖都算）
        gbase = {g["original"]: g["median_ms"] for r in d["sides"] if r["short_side"] == 256 for g in r.get("by_original_size", [])}
        head = "".join(f" 原图 {g}（{n} 张）：每张 ms（和 256 比），长边不超过一半的张数 |" for g, n in groups)
        print(f"| 目标短边 | 每张 ms | 和短边 256 比 | 第一张读成 | 读出来的长边不超过原图一半的张数 |{head}")
        print("| ---: | ---: | ---: | --- | ---: |" + " --- |" * len(groups))
        for r in d["sides"]:
            diff = f"{r['median_ms'] - base:+.3f}" if base is not None else "—"
            cells = ""
            for g in r.get("by_original_size", []):
                gd = f"（{g['median_ms'] - gbase[g['original']]:+.3f}）" if g["original"] in gbase else ""
                cells += f" {g['median_ms']:.3f}{gd}，{g['long_side_at_most_half']} |"
            print(f"| {r['short_side']} | {r['median_ms']:.3f} | {diff} | {'×'.join(map(str, r['example_size']))} | {r['long_side_at_most_half']} / {d['images']} |{cells}")


def multi():   # 第 3 条：一个包两种尺寸（enumerated shapes、多函数）
    rows, seen = [], set()
    for name in ("r3_spec_packages.json", "r3_spec_multi.json", "r3_spec_multifunction.json"):
        for m in (load(name) or {}).get("models", []):
            k = r3_key(m["package"])
            if k not in seen:
                seen.add(k)
                rows.append(m)
    if rows:
        print("\n| 模型包 | 规格版本 | 输入尺寸 | 权重字节 | 编译后整个文件夹字节 | 计算计划（.all）：算子数 神经网络引擎 / 显卡 / CPU | 估计开销在神经网络引擎上的占比 |")
        print("| --- | ---: | --- | ---: | ---: | --- | ---: |")
        for m in rows:
            inp = m["input"]
            if "default_function" in inp:   # 多函数：每个函数一个固定尺寸
                sizes = "、".join(f"{f}：{c['default'][0]}" for f, c in inp.items() if f != "default_function") + f"（默认 {inp['default_function']}）"
            elif "enumerated" in inp:
                sizes = "、".join(str(w) for w, h in inp["enumerated"]) + f"（默认 {inp['default'][0]}）"
            else:
                sizes = str(inp["default"][0])
            plan = m.get("compute_plan_all", {})
            plans = {"": plan} if "operations" in plan else plan
            # 多函数包：coremltools 的 MLComputePlan 只给默认函数的计划，别的函数是空的
            ops = "；".join(f"{(f + ' ') if f else ''}{q['operations'].get('ane', 0)} / {q['operations'].get('gpu', 0)} / {q['operations'].get('cpu', 0)}"
                           if q.get("operations") else f"{f} —（只有默认函数的计划）" for f, q in plans.items())
            share = "；".join(f"{q.get('cost_share', {}).get('ane', 0) * 100:.1f}%" if q.get("operations") else "—" for q in plans.values())
            print(f"| {r3_key(m['package'])} | {m['specification_version']} | {sizes} | {m['package_weight_bytes']:,} | {m.get('compiled_bytes', 0):,} | {ops} | {share} |")
    for name in ("modelonly_r3_multi.json", "modelonly_r3_multifunction.json"):
        d = load(name)
        if not d:
            continue
        print(f"\n{name}（本机时间 {local(d['date'])}，{d['images']} 张，{d['rounds']} 轮，同一进程里交替；@ 是给两尺寸包指定的尺寸，# 是多函数包里的函数）\n")
        print("| 图像模型 | 只算模型 ms/张：4 路 | 1 路 | 加载 ms（同一进程里再次加载，中位数） |")
        print("| --- | ---: | ---: | ---: |")
        for m in d["models"]:
            print(f"| {r3_key(m['model'])} | {m['lanes4_median_ms']:.3f} | {m['lanes1_median_ms']:.3f} | {m['load_median_ms']:.0f} |")
    for name in ("coldload_r3_multi.json", "coldload_r3_multifunction.json"):
        cold = load(name)
        if not cold:
            continue
        print(f"\n{name}（本机时间 {local(cold['date'])}，{cold['rounds']} 轮；每轮复制到新文件夹，第一次加载要为神经网络引擎重新编译）\n")
        print("| 图像模型 | 第一次加载 ms（中位数） | 第二次加载 ms | 第一次加载后各尺寸第一次预测 ms | 第二次加载后 |")
        print("| --- | ---: | ---: | --- | --- |")
        for m in cold["models"]:
            p1 = m.get("first_load_predict_median_ms", {})
            p2 = m.get("second_load_predict_median_ms", {})
            print(f"| {r3_key(m['model'])} | {m['first_median_ms']:.0f} | {m['second_median_ms']:.0f} | "
                  f"{'，'.join(f'{s}：{v:.0f}' for s, v in p1.items()) or '—'} | {'，'.join(f'{s}：{v:.0f}' for s, v in p2.items()) or '—'} |")


def units():   # 不是 32 的倍数的尺寸为什么差：和 PyTorch 比，三种计算单元
    d = load("r3_units_sizes.json")
    if not d:
        return
    print(f"\n| 模型包 @ 尺寸 | CPU：平均 / 最差 | 显卡：平均 / 最差 | 全部（神经网络引擎）：平均 / 最差 |（和 PyTorch 同尺寸的图像向量余弦，COCO 前 {d['images']} 张）")
    print("| --- | --- | --- | --- |")
    for m in d["models"]:
        cell = lambda u: f"{m[u]['mean']:.4f} / {m[u]['min']:.4f}"
        print(f"| {r3_key(m['model'])}@{m['size']} | {cell('cpu')} | {cell('gpu')} | {cell('all')} |")


def mixed():   # 第 4 条：粗的、精的向量并存
    files = sorted(glob.glob(os.path.join(RES, "r3_mixed_*.json")))
    if not files:
        return
    q = lambda st: f"{st['mean']:+.4f}（{st['p05']:+.4f} ～ {st['p95']:+.4f}）"
    print("\n| 粗的 → 精的 | 同一张图两种向量的余弦（中位数 / 最差 1%） | 描述和自己那张图：相似度差 平均（5% ～ 95%） | 描述的前 10 张（按精的） | "
          "描述 × 随机 500 张 | 短提示词的前 10 张 | 短提示词 × 随机 500 张 | 排第一的图相同：描述 / 短提示词 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for p in files:
        d = json.load(open(p))
        c, pp = d["captions_side"], d["prompts_side"]
        name = d["label"] or os.path.basename(p)
        print(f"| {name} | {d['image_cosine_coarse_vs_fine']['p50']:.4f} / {d['image_cosine_coarse_vs_fine']['p01']:.4f} | {q(c['diff_own_image'])} | "
              f"{q(c['diff_top10_by_fine'])} | {q(c['diff_all_pairs_sampled'])} | {q(pp['diff_top10_by_fine'])} | {q(pp['diff_all_pairs_sampled'])} | "
              f"{c['top1_same'] * 100:.1f}% / {pp['top1_same'] * 100:.1f}% |")
    print("\n| 粗的 → 精的 | 全精 文找图 / 图找文 R@1 | 全粗 | 一半粗一半精（两种分法） | 其中目标图是粗的 文找图 R@1（同一批若全精） | 目标图是精的 | 短提示词前 10 张里粗图的比例（平均） |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for p in files:
        d = json.load(open(p))
        lib = d["library"]
        rr = lambda e: f"{e['t2i']['R@1'] * 100:.2f} / {e['i2t']['R@1'] * 100:.2f}"
        a, b = lib["half_coarse_a"], lib["half_coarse_b"]
        print(f"| {d['label'] or os.path.basename(p)} | {rr(lib['all_fine'])} | {rr(lib['all_coarse'])} | {rr(a)}；{rr(b)} | "
              f"{a['t2i_target_coarse']['R@1'] * 100:.2f}（{a['t2i_target_coarse_if_all_fine']['R@1'] * 100:.2f}）；"
              f"{b['t2i_target_coarse']['R@1'] * 100:.2f}（{b['t2i_target_coarse_if_all_fine']['R@1'] * 100:.2f}） | "
              f"{a['t2i_target_fine']['R@1'] * 100:.2f}；{b['t2i_target_fine']['R@1'] * 100:.2f} | "
              f"{a['prompt_top10_coarse_share']['mean'] * 100:.1f}%；{b['prompt_top10_coarse_share']['mean'] * 100:.1f}% |")


if __name__ == "__main__":
    want = sys.argv[1:] or ["routes", "variants", "combos", "dev", "prompts", "sens", "speed", "packages", "paths",
                            "small", "thumbs", "multi", "units", "mixed"]
    for w in want:
        globals()[w]()
