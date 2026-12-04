#!/bin/sh
# 对一个模型家族的全部变体（Tools/make_size_variants.sh 生成的文件夹）跑 COCO 评测：
#   fp16（两个编码器都算）、img-*（只算图片向量）、txt-*（只算描述向量），
#   然后算 Recall@K（变体 + 另一半用 fp16）和向量差别（变体 vs fp16），结果写进 Evaluation/models/results/。
# 已经算过的向量目录（有 image.f32 / text.f32）跳过，所以中断后可以接着跑。
#
# 用法：sh Evaluation/models/run_all.sh <s2|m2s0|m2s2|s0v1> [计算单元 all|cpu|ane|gpu]
set -e
cd "$(dirname "$0")/../.."
ROOT="$(cd "$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")" && pwd)"
SIZE="${SIZE:-$ROOT/models/size}"
UNITS="${2:-all}"
R="sh Evaluation/models/run_models.sh"
fam="$1"
case "$fam" in
s2)   prefix=mobileclip_s2 ;;
m2s0) prefix=mobileclip2_s0 ;;
m2s2) prefix=mobileclip2_s2 ;;
s0v1) prefix=mobileclip_s0 ;;   # Apple 现成的 MobileCLIP-S0 Core ML（A2 组），只有 fp16
*) sed -n '2,8p' "$0"; exit 2 ;;
esac
if [ "$fam" = s0v1 ]; then dir="$SIZE/mobileclip_s0"; else dir="$SIZE/$fam/fp16"; fi
img0="$dir/${prefix}_image.mlmodelc"; txt0="$dir/${prefix}_text.mlmodelc"
sfx=""; [ "$UNITS" = all ] || sfx="_$UNITS"
base="${fam}_fp16$sfx"
[ "$fam" = s2 ] && [ "$UNITS" = all ] && base=s2_fp16_all   # 基线复现时用的目录名

[ -f "$SIZE/eval/$base/text.f32" ] || $R embed "$base" "$img0" "$txt0" "$UNITS"
$R recall "$base" "$base" "$base"

[ "$fam" = s0v1 ] && exit 0
for v in "$SIZE/$fam"/img-* "$SIZE/$fam"/txt-*; do
  [ -d "$v" ] || continue
  name="${fam}_$(basename "$v")$sfx"
  case "$(basename "$v")" in
  img-*)
    [ -f "$SIZE/eval/$name/image.f32" ] || $R embed "$name" "$v/${prefix}_image.mlmodelc" "$txt0" "$UNITS" images
    $R recall "$name" "$base" "$name"
    ;;
  txt-*)
    [ -f "$SIZE/eval/$name/text.f32" ] || $R embed "$name" "$img0" "$v/${prefix}_text.mlmodelc" "$UNITS" texts
    $R recall "$base" "$name" "$name"
    ;;
  esac
  $R compare "$base" "$name" "$name"
done
