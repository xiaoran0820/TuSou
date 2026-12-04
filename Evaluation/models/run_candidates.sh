#!/bin/sh
# size 会话：候选模型在 run_all.sh 之后的其余评测——配对比较、短提示词核对、组合（COCO + 开发集）、交替测速、整包大小。
# 向量已经算过的跳过；结果 JSON 写进 Evaluation/models/results/；重活经 team/bin/heavy 排队（run_models.sh 里，或这里直接用）。
# 变体名和 Tools/make_size_variants.sh 的一样（img-lin8、img-pal8-kfront、txt-pal6+gpal4 等），fp16 是不压缩。
#
#   sh Evaluation/models/run_candidates.sh paired <s2|m2s0|m2s2> <变体>…
#       单个编码器的变体和同一模型半精度比（paired.py：95% 区间、McNemar）
#   sh Evaluation/models/run_candidates.sh prompts <s2|m2s0|m2s2> <txt-变体>…
#       短提示词（make_short_prompts.py：App 的 1,303 个 Vision 标签拼成的「a photo of 标签」+ 开发集的提示词）
#       用半精度和压缩的文本编码器各算一遍，比在 5,000 张 COCO 图里找到的结果（prompt_stability.py）
#   sh Evaluation/models/run_candidates.sh combo <s2|m2s0|m2s2> <img-变体|fp16> <txt-变体|fp16>
#       组合：COCO Recall、和同一模型半精度的配对比较、开发集（fp16 fp16 就是只跑开发集）
#   sh Evaluation/models/run_candidates.sh vs-s2 <s2|m2s0|m2s2> <img-变体|fp16> <txt-变体|fp16>
#       组合和 App 现在的 S2 半精度比（两个方向的配对比较，跨模型也成立：同样的图、同样的描述）
#   sh Evaluation/models/run_candidates.sh speed
#       最终候选的图像模型、文本模型各在同一进程里交替量一次（modelonly / textonly），加上 Apple 的 MobileCLIP-S0 作对照；
#       再量冷加载（coldload.py：复制到新文件夹后第一次加载，和第二次加载）
#   sh Evaluation/models/run_candidates.sh packages <归档的 ImageSearch.app> [输出 TSV]
#       最终候选换进 App 包后的整包大小（Tools/package_size.sh），默认写到 results/package_sizes_rerun.tsv
#   sh Evaluation/models/run_candidates.sh final
#       team/reports/size.md 里的全部最终候选：生成变体、run_all.sh、paired、prompts、combo、speed（不含 packages）
set -e
cd "$(dirname "$0")/../.."
ROOT="$(cd "$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")" && pwd)"
SIZE="${SIZE:-$ROOT/models/size}"
COCO="${COCO:-$ROOT/datasets/coco2017}"
VENV="${VENV:-$HOME/.venvs/tusou-size}"
HEAVY="$(cd .. && pwd)/team/bin/heavy"
BIN="$SIZE/bin/evaluate-models"
RES="Evaluation/models/results"
R="sh Evaluation/models/run_models.sh"
PY="$VENV/bin/python"
[ -x "$PY" ] || PY=python3          # paired.py、prompt_stability.py 只要 NumPy
SELF="$(pwd)/Evaluation/models/run_candidates.sh"

prefix() { case "$1" in s2) echo mobileclip_s2 ;; m2s0) echo mobileclip2_s0 ;; m2s2) echo mobileclip2_s2 ;; *) echo "家族写错了：$1" >&2; exit 2 ;; esac; }
base() { if [ "$1" = s2 ]; then echo s2_fp16_all; else echo "${1}_fp16"; fi; }   # 半精度的向量目录名（s2 沿用基线复现时的名字）
vecdir() { if [ "$2" = fp16 ]; then base "$1"; else echo "${1}_$2"; fi; }
model() { echo "$SIZE/$1/$2/$(prefix "$1")_$3.mlmodelc"; }                        # <家族> <变体> <image|text>

cmd="$1"; [ $# -gt 0 ] && shift
case "$cmd" in
paired)
  fam="$1"; shift; b="$(base "$fam")"
  for v in "$@"; do
    case "$v" in
    img-*) "$PY" -I Evaluation/models/paired.py "$SIZE/eval/$b" "$SIZE/eval/$b" "$SIZE/eval/${fam}_$v" "$SIZE/eval/$b" "$RES/paired_${fam}_$v.json" --label "${fam}_$v" | grep " all:" ;;
    txt-*) "$PY" -I Evaluation/models/paired.py "$SIZE/eval/$b" "$SIZE/eval/$b" "$SIZE/eval/$b" "$SIZE/eval/${fam}_$v" "$RES/paired_${fam}_$v.json" --label "${fam}_$v" | grep " all:" ;;
    *) echo "变体写错了：$v"; exit 2 ;;
    esac
  done
  ;;
prompts)
  fam="$1"; shift
  [ -f "$SIZE/eval/short_prompts.json" ] || python3 -I Evaluation/models/make_short_prompts.py "$SIZE/eval/short_prompts.json"
  for v in fp16 "$@"; do
    out="$SIZE/eval/prompts_${fam}_$v"
    [ -f "$out/text.f32" ] || "$HEAVY" "$BIN" embed "$COCO/val2017" "$SIZE/eval/short_prompts.json" "$(model "$fam" fp16 image)" \
      "$(model "$fam" "$v" text)" ImageSearch/Resources "$out" --units all --text-lanes 4 --only texts | tail -1
    [ "$v" = fp16 ] || "$PY" -I Evaluation/models/prompt_stability.py "$SIZE/eval/$(base "$fam")" "$SIZE/eval/prompts_${fam}_fp16" "$out" \
      "$RES/prompts_${fam}_$v.json" --label "${fam}_$v"
  done
  ;;
combo)
  fam="$1"; iv="$2"; tv="$3"; b="$(base "$fam")"
  idir="$(vecdir "$fam" "$iv")"; tdir="$(vecdir "$fam" "$tv")"
  if [ "$iv" = fp16 ] && [ "$tv" = fp16 ]; then name="${fam}_fp16"; else
    name="${fam}_${iv}+${tv}"
    $R recall "$idir" "$tdir" "$name" | grep "^all"
    "$PY" -I Evaluation/models/paired.py "$SIZE/eval/$b" "$SIZE/eval/$b" "$SIZE/eval/$idir" "$SIZE/eval/$tdir" "$RES/paired_$name.json" --label "$name" | grep " all:"
  fi
  $R dev "$name" "$(model "$fam" "$iv" image)" "$(model "$fam" "$tv" text)" > /dev/null
  echo "$name: 开发集 → $RES/dev_$name.json"
  ;;
vs-s2)
  fam="$1"; iv="$2"; tv="$3"
  if [ "$iv" = fp16 ] && [ "$tv" = fp16 ]; then name="${fam}_fp16"; else name="${fam}_${iv}+${tv}"; fi
  "$PY" -I Evaluation/models/paired.py "$SIZE/eval/s2_fp16_all" "$SIZE/eval/s2_fp16_all" "$SIZE/eval/$(vecdir "$fam" "$iv")" "$SIZE/eval/$(vecdir "$fam" "$tv")" \
    "$RES/paired_vs_s2_$name.json" --label "$name vs s2_fp16" | grep " all:"
  ;;
speed)
  $R modelonly round2_final_images all \
    "$(model s2 fp16 image)" "$(model s2 img-lin8 image)" "$(model m2s0 fp16 image)" "$(model m2s0 img-pal8-kfront image)" \
    "$(model m2s2 fp16 image)" "$(model m2s2 img-pal8 image)" "$SIZE/mobileclip_s0/mobileclip_s0_image.mlmodelc"
  $R textonly round2_final_texts all \
    "$(model s2 fp16 text)" "$(model s2 txt-pal6 text)" "$(model m2s0 fp16 text)" "$(model m2s0 txt-pal6 text)" "$(model m2s0 txt-pal6+gpal4 text)" \
    "$(model m2s2 fp16 text)" "$(model m2s2 txt-pal6 text)" "$SIZE/mobileclip_s0/mobileclip_s0_text.mlmodelc"
  # 冷加载：复制到新文件夹后第一次加载（要为神经网络引擎重新编译）和第二次加载
  mkdir -p "$SIZE/eval/coldload"
  echo "== $(date '+%F %T') coldload start"; uptime
  "$HEAVY" "$PY" -I Evaluation/models/coldload.py "$SIZE/eval/coldload" "$RES/coldload_round2_final.json" \
    "$(model s2 fp16 image)" "$(model s2 img-lin8 image)" "$(model m2s0 fp16 image)" "$(model m2s0 img-pal8-kfront image)" \
    "$(model m2s2 fp16 image)" "$(model m2s2 img-pal8 image)" "$SIZE/mobileclip_s0/mobileclip_s0_image.mlmodelc" \
    "$(model s2 fp16 text)" "$(model s2 txt-pal6 text)" "$(model m2s0 fp16 text)" "$(model m2s0 txt-pal6 text)" "$(model m2s0 txt-pal6+gpal4 text)" \
    "$(model m2s2 fp16 text)" "$(model m2s2 txt-pal6 text)" "$SIZE/mobileclip_s0/mobileclip_s0_text.mlmodelc" 2>&1 | grep -v "version\|Warning"
  echo "== $(date '+%F %T') coldload end"; uptime
  ;;
packages)
  app="$1"; out="${2:-$RES/package_sizes_rerun.tsv}"
  [ -d "$app" ] || { echo "没有 $app"; exit 2; }
  printf 'name\tapp_bytes\tdu_KiB\timage_model_bytes\ttext_model_bytes\tipa_bytes\n' > "$out"
  for c in s2:fp16:fp16 s2:img-lin8:txt-pal6 s2:fp16:txt-pal6 m2s0:img-pal8-kfront:txt-pal6 m2s0:fp16:txt-pal6 \
           m2s0:img-pal8-kfront:txt-pal6+gpal4 m2s2:img-pal8:txt-pal6 m2s2:fp16:txt-pal6; do
    fam="${c%%:*}"; rest="${c#*:}"; iv="${rest%%:*}"; tv="${rest#*:}"
    if [ "$iv" = fp16 ] && [ "$tv" = fp16 ]; then name="${fam}_fp16"; else name="${fam}_${iv}+${tv}"; fi
    sh Tools/package_size.sh "$app" "$(model "$fam" "$iv" image)" "$(model "$fam" "$tv" text)" "$name" >> "$out"
    tail -1 "$out"
  done
  ;;
final)
  sh Tools/make_size_variants.sh s2 img-lin8 txt-pal6
  sh Tools/make_size_variants.sh m2s0 img-pal8-kfront txt-pal6 txt-pal6+gpal4
  sh Tools/make_size_variants.sh m2s2 img-pal8 txt-pal6
  for fam in s2 m2s0 m2s2; do sh Evaluation/models/run_all.sh "$fam" > /dev/null; done
  sh "$SELF" paired s2 img-lin8 txt-pal6
  sh "$SELF" paired m2s0 img-pal8-kfront txt-pal6 txt-pal6+gpal4
  sh "$SELF" paired m2s2 img-pal8 txt-pal6
  sh "$SELF" prompts s2 txt-pal6
  sh "$SELF" prompts m2s0 txt-pal6 txt-pal6+gpal4
  sh "$SELF" prompts m2s2 txt-pal6
  for c in "s2 fp16 fp16" "s2 img-lin8 txt-pal6" "s2 fp16 txt-pal6" \
           "m2s0 fp16 fp16" "m2s0 img-pal8-kfront txt-pal6" "m2s0 fp16 txt-pal6" "m2s0 img-pal8-kfront txt-pal6+gpal4" \
           "m2s2 fp16 fp16" "m2s2 img-pal8 txt-pal6" "m2s2 fp16 txt-pal6"; do
    # shellcheck disable=SC2086
    sh "$SELF" combo $c
    [ "$c" = "s2 fp16 fp16" ] || sh "$SELF" vs-s2 $c
  done
  sh "$SELF" speed
  python3 Evaluation/models/tables.py routes
  ;;
*) sed -n '2,24p' "$SELF"; exit 2 ;;
esac
