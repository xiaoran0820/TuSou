#!/bin/sh
# 编译并运行建索引的计时基准（Mac）。用 App 自己的建索引源码（见 main.swift 开头的说明）。
#   sh Evaluation/bench/run.sh engine <图片目录> <张数> <工作目录> [选项]
# 例：COCO 5,000 张读两遍当成一万张，到能按画面搜为止：
#   sh Evaluation/bench/run.sh engine "$COCO/val2017" 10000 "$TMPDIR/tusou-bench/work" --until searchable
# 计时请用 team/bin/heavy 包起来（排他锁），跑 3 次取中位数。
# 默认量 App 用的模型（从 ImageSearch/MLModels 编译）；量别的模型：BENCH_MODELS=<模型目录>，
# 再按 main.swift 开头「量哪个模型」的规则加 --model / --image-model / --text-model。
set -e
cd "$(dirname "$0")/../.."
OUT="${BENCH_OUT:-${TMPDIR:-/tmp}/tusou-bench}"
mkdir -p "$OUT"
for p in ImageSearch/MLModels/*.mlpackage; do
  m=$(basename "$p" .mlpackage)
  [ -d "$OUT/$m.mlmodelc" ] || xcrun coremlcompiler compile "$p" "$OUT" >/dev/null
done
swiftc -O -lsqlite3 -o "$OUT/bench" \
  ImageSearch/Models/ImageRecord.swift ImageSearch/Search/*.swift \
  ImageSearch/Indexing/ImageAnalyzer.swift ImageSearch/Indexing/MobileCLIP.swift ImageSearch/Indexing/IndexStore.swift \
  ImageSearch/Indexing/IndexTiming.swift ImageSearch/Indexing/IndexingEngine.swift ImageSearch/Indexing/ImportedImageStore.swift \
  ImageSearch/Indexing/QuickEmbedding.swift ImageSearch/Indexing/StartupTiming.swift Evaluation/bench/MacStubs.swift Evaluation/bench/main.swift
CMD="$1"
shift
case "$CMD" in
  engine)
    DIR="$1"; COUNT="$2"; WORK="$3"
    shift 3
    "$OUT/bench" engine "$DIR" "$COUNT" "$WORK" "${BENCH_MODELS:-$OUT}" --resources ImageSearch/Resources "$@" ;;
  *) "$OUT/bench" "$CMD" "$@" ;;
esac
