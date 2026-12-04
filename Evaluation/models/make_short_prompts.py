#!/usr/bin/env python3
"""Write the short App-style prompts used to check compressed text encoders (prompt_stability.py), in the format
of a COCO caption file so that `evaluate-models embed` can encode them.

The prompts are "a photo of <label>" for every Vision label in ImageSearch/Resources/LabelDictionary.txt (1,303),
followed by the prompts that the 22 development-set queries actually send to MobileCLIP (columns D and E of
Evaluation/main.swift), taken from a development-set result file. All are in the same image (id 1), which is
never used: only the text vectors matter.

Usage (in ImageSearch/): python3 Evaluation/models/make_short_prompts.py <out.json> [dev result JSON]
The dev result JSON defaults to Evaluation/models/results/dev_s2_fp16.json. Standard library only.
"""
import json
import sys


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out_path = sys.argv[1]
    dev_path = sys.argv[2] if len(sys.argv) > 2 else "Evaluation/models/results/dev_s2_fp16.json"
    labels = []
    for line in open("ImageSearch/Resources/LabelDictionary.txt", encoding="utf-8"):
        if line.startswith("#") or ":" not in line:
            continue
        labels.append(line.split(":", 1)[0].strip())
    prompts = ["a photo of " + label.replace("_", " ") for label in labels]
    for q in json.load(open(dev_path))["per_query"]:
        for k in ("prompt", "prompt_e"):
            if q.get(k) and q[k] not in prompts:
                prompts.append(q[k])
    out = {"images": [{"id": 1}], "annotations": [{"id": i + 1, "image_id": 1, "caption": p} for i, p in enumerate(prompts)]}
    with open(out_path, "w") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"{len(labels)} labels, {len(prompts)} prompts")


if __name__ == "__main__":
    main()
