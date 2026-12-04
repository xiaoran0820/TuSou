#!/usr/bin/env python3
"""size round 3: 10,000 images (COCO val2017 read twice) until "searchable by visual content", with the App's own
indexing code (`bench engine … 10000 --until searchable`, built by run_round3.sh build-bench), for several image
encoders and lane counts. Within each round every lane count and every model takes its turn; each run is queued on
team/bin/heavy by itself, and inside the lock the load average, the 5 busiest processes and any process of another
project's large language model are recorded before and after the run (also appended to $SIZE/eval/load.log).

Usage (in ImageSearch/):
  python3 -I Evaluation/models/r3_e2e.py <out.json> <rounds> <lanes,lanes…> <text model.mlmodelc> <image model.mlmodelc>…
The result file is rewritten after every run (paths relative to the project root); bench's own output goes to
$SIZE/eval/r3/e2e.log. Standard library only.
"""
import json
import os
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))


def git(*a):
    return subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()


ROOT = os.path.dirname(git("rev-parse", "--path-format=absolute", "--git-common-dir"))   # apple_project
WT = git("rev-parse", "--show-toplevel")                                                  # this worktree
SIZE = os.environ.get("SIZE", os.path.join(ROOT, "models", "size"))
BENCH = os.path.join(SIZE, "bin", "bench")
HEAVY = os.path.join(WT, "team", "bin", "heavy")
IMAGES = os.path.join(ROOT, "datasets", "coco2017", "val2017")
RESOURCES = os.path.join(WT, "ImageSearch", "ImageSearch", "Resources")
EV = os.path.join(SIZE, "eval", "r3")
WORK = os.path.join(EV, "bench-work")
LLM_NAMES = ("llama", "ollama", "llm-cli", "lmstudio", "mlx_lm", "vllm")


def project_relative(p):
    full = os.path.abspath(p)
    d = os.path.dirname(full)
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, ".git")):
            return os.path.relpath(full, d)
        d = os.path.dirname(d)
    return full


def snapshot():
    up = subprocess.run(["uptime"], capture_output=True, text=True).stdout
    load = [float(x.replace(",", ".")) for x in up.split("load averages:")[-1].split()[:3]]
    procs = []
    for line in subprocess.run(["ps", "-Ao", "pcpu=,comm="], capture_output=True, text=True).stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            procs.append((float(parts[0].replace(",", ".")), os.path.basename(parts[1])))
    procs.sort(reverse=True)
    llm = sorted({n for _, n in procs if any(k in n.lower() for k in LLM_NAMES)})
    return {"time": datetime.now().strftime("%H:%M:%S"), "load": load, "top": [f"{c:.0f}% {n}" for c, n in procs[:5]],
            "other_llm": llm}


def log(tag, snap):
    with open(os.path.join(SIZE, "eval", "load.log"), "a") as f:
        f.write(f"== {datetime.now():%Y-%m-%d %H:%M:%S} {tag}\n  负载 {snap['load']}；{'，'.join(snap['top'])}；"
                f"别的项目的大模型进程：{'、'.join(snap['other_llm']) or '无'}\n")


def locked_run(tmp, lanes, image_model, text_model, tag):
    """Runs inside team/bin/heavy: one bench run with the load recorded right before and after it."""
    os.makedirs(WORK, exist_ok=True)
    jsonl = tmp + ".bench.jsonl"
    before = snapshot()
    log(tag + " 开始", before)
    p = subprocess.run([BENCH, "engine", IMAGES, "10000", WORK, os.path.dirname(image_model), "--resources", RESOURCES,
                        "--until", "searchable", "--lanes", str(lanes), "--image-model", image_model,
                        "--text-model", text_model, "--json", jsonl], capture_output=True, text=True)
    after = snapshot()
    log(tag + " 结束", after)
    with open(os.path.join(EV, "e2e.log"), "a") as f:
        f.write(f"== {tag}\n{p.stdout}{p.stderr}\n")
    row = json.loads(open(jsonl).read().strip().splitlines()[-1]) if p.returncode == 0 and os.path.exists(jsonl) else None
    json.dump({"row": row, "returncode": p.returncode, "before": before, "after": after}, open(tmp, "w"))


def summarize(runs):
    out = []
    keys = []
    for r in runs:
        k = (r["image_model"], r["lanes_requested"])
        if k not in keys:
            keys.append(k)
    for img, lanes in keys:
        rs = [r for r in runs if r["image_model"] == img and r["lanes_requested"] == lanes and r.get("searchable_s", -1) > 0]
        if not rs:
            continue
        steps = {}
        for r in rs:
            for name, ms in (r.get("pass1_steps_ms") or {}).items():
                steps.setdefault(name, []).append(ms)
        out.append({"image_model": img, "lanes": lanes, "runs": len(rs),
                    "searchable_s": [r["searchable_s"] for r in rs],
                    "searchable_median_s": statistics.median(r["searchable_s"] for r in rs),
                    "pass1_steps_ms_median": {k: statistics.median(v) for k, v in steps.items()}})
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--locked-run":
        tmp, lanes, image_model, text_model, tag = sys.argv[2:7]
        return locked_run(tmp, int(lanes), image_model, text_model, tag)
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    out, rounds, lanes, text_model = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], sys.argv[4]
    images = sys.argv[5:]
    result = {"what": "10,000 images (COCO val2017 x 2) until searchable, bench engine --until searchable",
              "text_model": project_relative(text_model), "rounds": rounds, "lanes": lanes,
              "image_models": [project_relative(m) for m in images], "runs": []}
    os.makedirs(EV, exist_ok=True)
    for rnd in range(1, rounds + 1):
        for ln in lanes:
            for m in images:
                rel = project_relative(m)
                tag = f"r3 e2e {os.path.basename(out)} 第 {rnd} 轮 {ln} 路 {rel}"
                with tempfile.TemporaryDirectory(dir=EV) as td:
                    tmp = os.path.join(td, "run.json")
                    subprocess.run([HEAVY, sys.executable, "-I", os.path.abspath(__file__), "--locked-run", tmp, str(ln), m,
                                    text_model, tag], check=True)
                    res = json.load(open(tmp))
                row = res["row"] or {}
                passes = row.get("passes") or []
                run = {"round": rnd, "lanes_requested": ln, "image_model": rel, "returncode": res["returncode"],
                       "searchable_s": row.get("searchable_s", -1), "lanes": row.get("lanes"), "model_id": row.get("model"),
                       "own_input": row.get("own_input"), "with_vector": row.get("with_vector"), "stalls": row.get("stalls"),
                       "date": row.get("date"), "pass1": passes[0]["pass"] if passes else None,
                       "pass1_seconds": passes[0]["seconds"] if passes else None,
                       "pass1_steps_ms": passes[0]["steps_ms"] if passes else None,
                       "before": res["before"], "after": res["after"]}
                result["runs"].append(run)
                result["summary"] = summarize(result["runs"])
                with open(out, "w") as f:
                    json.dump(result, f, ensure_ascii=False, indent=1)
                print(f"{tag}：{run['searchable_s']:.2f} 秒（负载 {res['before']['load'][0]} → {res['after']['load'][0]}；"
                      f"别的大模型进程 {res['before']['other_llm'] or '无'}）", flush=True)


if __name__ == "__main__":
    main()
