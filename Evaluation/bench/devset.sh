#!/bin/sh
# 效果核对（开发集）：用 accuracy 的检索效果评测程序（Evaluation/main.swift，不改它），
# 编译两份：原样一份（图片向量按原来的做法：读最长边 1280 的图交给 MobileCLIP），
# 另一份在编译前把算向量的那一行换成快速通道的做法（读小图 → 自己转正裁剪缩放 → MobileCLIP）。
# 两份都对 Evaluation/images 的 118 张图、Evaluation/queries.json 跑一遍，逐词翻译和整句翻译（译文表）各一次。
# 结果 JSON 写到 <输出目录>，不碰 Evaluation/results*.json。
# 用法：sh Evaluation/bench/devset.sh <编译好的模型目录> <输出目录>
set -e
cd "$(dirname "$0")/../.."
MODELS="$1"
OUT="$2"
mkdir -p "$OUT/src"
cp Evaluation/main.swift "$OUT/src/main.swift"
mkdir -p "$OUT/src-quick"
python3 - "$OUT/src/main.swift" "$OUT/src-quick/main.swift" <<'PY'
import sys
s = open(sys.argv[1], encoding='utf-8').read()
old_embed = "    let embedding = clip.embed(image: image)\n"
new_embed = ("    let embedding = QuickEmbedding.fileThumbnail(at: url, minShortSide: quick.inputShortSide)\n"
             "        .flatMap { quick.embed($0, orientation: .up, timer: nil) }\n")
old_generic = "let generic = SearchEngine.genericDirection(embedder: clip, dictionary: dictionary)\n"
assert s.count(old_embed) == 1 and s.count(old_generic) == 1, "评测程序改过了，替换不上"
s = s.replace(old_embed, new_embed).replace(old_generic, old_generic + "let quick = QuickEncoder(clip)\n")
open(sys.argv[2], 'w', encoding='utf-8').write(s)
PY
COMMON="ImageSearch/Models/ImageRecord.swift ImageSearch/Search/*.swift ImageSearch/Indexing/ImageAnalyzer.swift ImageSearch/Indexing/MobileCLIP.swift"
swiftc -O -o "$OUT/evaluate-old" $COMMON "$OUT/src/main.swift"
swiftc -O -o "$OUT/evaluate-quick" $COMMON ImageSearch/Indexing/IndexTiming.swift ImageSearch/Indexing/QuickEmbedding.swift "$OUT/src-quick/main.swift"
for v in old quick; do
  echo "== $v：逐词翻译"
  "$OUT/evaluate-$v" Evaluation/images Evaluation/queries.json "$MODELS" ImageSearch/Resources "$OUT/devset-$v.json"
  echo "== $v：整句翻译"
  "$OUT/evaluate-$v" Evaluation/images Evaluation/queries.json "$MODELS" ImageSearch/Resources "$OUT/devset-$v-translated.json" Evaluation/translations.tsv
done
