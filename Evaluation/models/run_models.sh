#!/bin/sh
# size 会话的模型变体评测（Mac）。重活都经 team/bin/heavy 排队，每次前后把负载（uptime）和最占 CPU 的进程记进 load.log。
#
#   sh Evaluation/models/run_models.sh build
#       编译评测程序（App 自己的 MobileCLIP、缩图、分词代码 + Evaluation/models/main.swift）
#   sh Evaluation/models/run_models.sh embed <向量目录名> <图像.mlmodelc> <文本.mlmodelc> [all|cpu|ane|gpu] [images|texts]
#       COCO 5,000 张图 / 25,014 条描述的向量，写到 $SIZE/eval/<向量目录名>/
#   sh Evaluation/models/run_models.sh recall <图片向量目录名> <描述向量目录名> <结果名>
#   sh Evaluation/models/run_models.sh compare <向量目录名 A> <向量目录名 B> <结果名>
#   sh Evaluation/models/run_models.sh dev <结果名> <图像.mlmodelc> <文本.mlmodelc>
#       开发集 118 张、22 个查询，方案 A–E（就是 Evaluation/main.swift，不改它：把模型用 App 的文件名链接进一个临时目录）
#   sh Evaluation/models/run_models.sh bench <结果名> <图像.mlmodelc> <文本.mlmodelc> [all|cpu|ane|gpu] [张数]
#   sh Evaluation/models/run_models.sh modelonly <结果名> <计算单元> <图像.mlmodelc>…
#       几个图像模型在同一进程里交替量「只算模型」的速度（500 张、6 轮）和加载时间
#   sh Evaluation/models/run_models.sh textonly <结果名> <计算单元> <文本.mlmodelc>…
#       几个文本模型在同一进程里交替量加载时间和每条描述的编码时间（500 条、6 轮，一次一条）
#
# 结果 JSON 写到 Evaluation/models/results/；向量和编译好的程序在仓库外的 $SIZE（默认 apple_project/models/size）。
set -e
cd "$(dirname "$0")/../.."
# apple_project 这一层（仓库的 .git 所在处；在 .worktrees/<名字> 里运行也一样）
ROOT="$(cd "$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")" && pwd)"
SIZE="${SIZE:-$ROOT/models/size}"
COCO="${COCO:-$ROOT/datasets/coco2017}"
HEAVY="$(cd .. && pwd)/team/bin/heavy"
BIN="$SIZE/bin/evaluate-models"
RES="Evaluation/models/results"
mkdir -p "$RES" "$SIZE/eval"

loadlog() {
  {
    echo "== $(date '+%F %T') $1"
    uptime
    ps -Ao pcpu=,comm= -r | head -5 | awk '{ n = split($2, p, "/"); printf "  %5s%%  %s\n", $1, p[n] }'
  } >> "$SIZE/eval/load.log"
}

case "$1" in
build)
  mkdir -p "$SIZE/bin"
  # 先编到临时文件再换上，正在跑的评测不受影响
  swiftc -O -o "$BIN.new" ImageSearch/Models/ImageRecord.swift ImageSearch/Search/*.swift \
    ImageSearch/Indexing/ImageAnalyzer.swift ImageSearch/Indexing/MobileCLIP.swift Evaluation/models/main.swift
  mv -f "$BIN.new" "$BIN"
  swiftc -O -o "$SIZE/bin/evaluate-dev.new" ImageSearch/Models/ImageRecord.swift ImageSearch/Search/*.swift \
    ImageSearch/Indexing/ImageAnalyzer.swift ImageSearch/Indexing/MobileCLIP.swift Evaluation/main.swift
  mv -f "$SIZE/bin/evaluate-dev.new" "$SIZE/bin/evaluate-dev"
  ;;
embed)
  loadlog "embed $2 start"
  "$HEAVY" "$BIN" embed "$COCO/val2017" "$COCO/annotations/captions_val2017.json" "$3" "$4" ImageSearch/Resources \
    "$SIZE/eval/$2" --units "${5:-all}" --text-lanes "${TEXT_LANES:-4}" ${6:+--only "$6"}
  loadlog "embed $2 end"
  ;;
recall)
  "$HEAVY" "$BIN" recall "$SIZE/eval/$2" "$SIZE/eval/$3" "$RES/recall_$4.json"
  ;;
compare)
  "$HEAVY" "$BIN" compare "$SIZE/eval/$2" "$SIZE/eval/$3" "$RES/compare_$4.json"
  ;;
dev)
  tmp="$SIZE/eval/dev-models-$2"
  rm -rf "$tmp"; mkdir -p "$tmp"
  ln -s "$3" "$tmp/mobileclip_s2_image.mlmodelc"
  ln -s "$4" "$tmp/mobileclip_s2_text.mlmodelc"
  loadlog "dev $2 start"
  "$HEAVY" "$SIZE/bin/evaluate-dev" Evaluation/images Evaluation/queries.json "$tmp" ImageSearch/Resources "$RES/dev_$2.json"
  loadlog "dev $2 end"
  ;;
bench)
  loadlog "bench $2 start"
  "$HEAVY" "$BIN" bench "$COCO/val2017" "${6:-1000}" "$3" "$4" ImageSearch/Resources "$RES/bench_$2.json" --units "${5:-all}"
  loadlog "bench $2 end"
  ;;
modelonly)
  name="$2"; units="$3"; shift 3
  loadlog "modelonly $name start"
  "$HEAVY" "$BIN" modelonly "$COCO/val2017" 500 6 "$@" --units "$units" --out "$RES/modelonly_$name.json"
  loadlog "modelonly $name end"
  ;;
textonly)
  name="$2"; units="$3"; shift 3
  loadlog "textonly $name start"
  "$HEAVY" "$BIN" textonly "$COCO/annotations/captions_val2017.json" 500 6 ImageSearch/Resources "$@" \
    --units "$units" --out "$RES/textonly_$name.json"
  loadlog "textonly $name end"
  ;;
*)
  sed -n '2,18p' "$0"
  exit 2
  ;;
esac
