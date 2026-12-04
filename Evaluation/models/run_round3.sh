#!/bin/sh
# size 第三轮（2026-12-04，任务书 team/tasks/size-round3.md）：MobileCLIP2-S2 的图像模型换成小输入（160～224）以后
# 多快、多准；一个模型包能不能带两种输入尺寸；粗的（小输入）和精的（256）向量并存时的数。
#
# 新模型都在 $SIZE/r3/<模型>/<变体>/ 下（第二轮的候选目录不动）；复制出来的索引库和导出的向量在 $SIZE/eval/r3/；
# 结果 JSON 写进 Evaluation/models/results/（r3_ 开头，路径相对项目根）。转换、压缩、计时、重算向量经 team/bin/heavy
# 排队，计时前后把负载、最占 CPU 的进程和别的项目的大模型进程记进 $SIZE/eval/load.log。这个脚本不删任何文件。
#
# 模型的写法 <模型>/<变体>：m2s2_192/fp16、m2s2_192/img-pal8（第三轮的，在 $SIZE/r3/ 下）；
#                          m2s2/fp16、m2s2/img-pal8、m2s0/img-pal8-kfront（第二轮的，在 $SIZE/ 下）
#
#   sh Evaluation/models/run_round3.sh convert <尺寸>…
#       MobileCLIP2-S2 的图像模型按这些输入尺寸各转一个（半精度，并和 PyTorch 比 32 张 COCO 图）→ $SIZE/r3/m2s2_<尺寸>/fp16/
#   sh Evaluation/models/run_round3.sh multi <尺寸,尺寸…> [iOS17|iOS18]
#       一个包带几种输入尺寸（enumerated shapes，最后一个是默认）→ $SIZE/r3/m2s2_multi<尺寸-尺寸>/fp16/；
#       给了部署目标时（默认 iOS 16，规格版本 7）→ $SIZE/r3/m2s2_multi<尺寸-尺寸>-ios17/fp16/
#   sh Evaluation/models/run_round3.sh convert18 <尺寸>…
#       同 convert，但部署目标 iOS 18（规格版本 9）→ $SIZE/r3/m2s2_<尺寸>-ios18/fp16/。8 位调色板的多函数包要从这种模型做：
#       coremltools 9.0 的 palettize_weights 不收多函数包，save_multifunction 又读不了 iOS 16 格式的调色板权重
#   sh Evaluation/models/run_round3.sh pal8 <模型>
#       图像模型 8 位调色板（和 2b 同一种压法）→ $SIZE/r3/<模型>/img-pal8/。前面加 OMP_NUM_THREADS=1 时 k-means 单线程，
#       同样的权重两次压出来逐字节相同（多线程时会差十几个字节），合成多函数包时才能只存一份
#   sh Evaluation/models/run_round3.sh multifunction <输出模型> <默认函数> <函数名>=<图像模型>…
#       几个单尺寸的图像模型各当一个函数，合成一个多函数包（r3_multifunction.py，iOS 18 / macOS 15 起；逐字节相同的权重
#       只存一份）→ $SIZE/r3/<输出模型>/。第三轮用的：
#         multifunction m2s2_mf192-256/fp16 size256 size192=m2s2_192/fp16 size256=m2s2/fp16
#         multifunction m2s2_mf192-256/img-pal8 size256 size192=m2s2_192-ios18/img-pal8 size256=m2s2_256-ios18/img-pal8
#   sh Evaluation/models/run_round3.sh build-bench
#       用 main 上 App 的建索引代码编译 bench（和 Evaluation/bench/run.sh 同样的源文件）→ $SIZE/bin/bench
#   sh Evaluation/models/run_round3.sh e2e <结果名> <轮数> <路数,路数…> <图像模型>…
#       一万张（COCO 5,000 张读两遍）到能按画面搜（r3_e2e.py），文本模型都用 2b 的（m2s2/txt-pal6）
#   sh Evaluation/models/run_round3.sh quick <图像模型>…
#       COCO 5,000 张按第 1 步的做法重算图片向量（复制一份索引库，bench reembed --path quick），导出成向量目录
#       $SIZE/eval/r3/quick_<模型_变体>/，再算 Recall：文字向量用同一家族的 6 位文本模型在第二轮算好的
#       （m2s2 → m2s2_txt-pal6，m2s0 → m2s0_txt-pal6；现在的 S2 → s2_fp16_all，不压缩）→ results/r3_recall_quick_<模型_变体>.json
#   sh Evaluation/models/run_round3.sh paired <名字> <图像模型 A> <图像模型 B>
#       两个图像模型按第 1 步的做法的配对比较（各配自己家族的文本向量）→ results/r3_paired_<名字>.json
#   sh Evaluation/models/run_round3.sh speed <名字> <图像模型[@尺寸]>…
#       几个图像模型在同一进程里交替量「只算模型」（500 张、6 轮、.all，同时 1 路和 4 路；环境变量 SPEED_IMAGES、
#       SPEED_ROUNDS 可改）；@尺寸 给几种尺寸的包指定用哪一种，#函数名 给多函数包指定函数（evaluate-models modelonly）
#       → results/modelonly_r3_<名字>.json
#   sh Evaluation/models/run_round3.sh spec <名字> <图像模型>…
#       规格版本、输入尺寸、权重和编译后的字节数、Core ML 的计算计划（算子在神经网络引擎 / 显卡 / CPU 上各多少，
#       r3_spec.py）→ results/r3_spec_<名字>.json
#   sh Evaluation/models/run_round3.sh coldload <名字> <图像模型[#函数名][@尺寸,尺寸…]>…
#       第一次 / 第二次加载要多久（复制到新文件夹，要为神经网络引擎重新编译；3 轮），@尺寸 是加载后各预测一次
#       （coldload.py）→ results/coldload_r3_<名字>.json
#   sh Evaluation/models/run_round3.sh units <名字> <图像模型@尺寸>…
#       和 PyTorch 在同一尺寸下比，CPU / 显卡 / 全部（神经网络引擎）三种计算单元各差多少（32 张，r3_check_units.py）
#       → results/r3_units_<名字>.json
#   sh Evaluation/models/run_round3.sh mixed <粗的图像模型> <精的图像模型>
#       同一批图粗、精两种向量的相似度差和一半粗一半精时的 Recall（r3_mixed.py；描述和 1,314 条短提示词都用 2b 的
#       文本模型）→ results/r3_mixed_<粗的模型_变体>.json
#   sh Evaluation/models/run_round3.sh thumbs <短边>…
#       快速通道读小图（App 的 QuickEmbedding.fileThumbnail）单线程每张多久（COCO 前 500 张、5 轮，也按原图尺寸 640×480、
#       640×427、其他分组），看短边 240 以内是不是按 1/2 解码（thumbs.swift，和 bench 同一批 App 源文件编译）
#       → results/r3_thumbs.json；第三轮用的短边：128 160 192 213 214 224 240 241 256
set -e
cd "$(dirname "$0")/../.."
ROOT="$(cd "$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")" && pwd)"
SIZE="${SIZE:-$ROOT/models/size}"
COCO="${COCO:-$ROOT/datasets/coco2017}"
VENV="${VENV:-$HOME/.venvs/tusou-size}"
HEAVY="$(cd .. && pwd)/team/bin/heavy"
PY="$VENV/bin/python"
BIN="$SIZE/bin/evaluate-models"
BENCH="$SIZE/bin/bench"
RES="Evaluation/models/results"
R3="$SIZE/r3"
EV="$SIZE/eval/r3"
RESOURCES="$(pwd)/ImageSearch/Resources"
TXT_S2="m2s2/txt-pal6"   # 2b 的文本模型
mkdir -p "$R3" "$EV/db"

dir_of() { case "$1" in m2s2_*) echo "$R3/$1" ;; *) echo "$SIZE/$1" ;; esac; }
prefix_of() { case "$1" in m2s0*) echo mobileclip2_s0 ;; m2s2*) echo mobileclip2_s2 ;; s2/*) echo mobileclip_s2 ;; *) echo "模型写错了：$1" >&2; exit 2 ;; esac; }
img() { echo "$(dir_of "$1")/$(prefix_of "$1")_image.mlmodelc"; }
txt() { echo "$(dir_of "$1")/$(prefix_of "$1")_text.mlmodelc"; }
safe() { echo "$1" | tr '/' '_'; }
with_size() {   # m2s2_192/fp16@192 → …mlmodelc@192；m2s2_mf192-256/fp16#size192@192 → …mlmodelc#size192@192
  m="$1"; tail=""
  case "$m" in *@*) tail="@${m##*@}"; m="${m%@*}" ;; esac
  case "$m" in *#*) tail="#${m##*#}$tail"; m="${m%#*}" ;; esac
  echo "$(img "$m")$tail"
}
textvec() { case "$1" in m2s0*) echo "$SIZE/eval/m2s0_txt-pal6" ;; m2s2*) echo "$SIZE/eval/m2s2_txt-pal6" ;; s2/*) echo "$SIZE/eval/s2_fp16_all" ;; esac; }
compile() { xcrun coremlcompiler compile "$1" "$(dirname "$1")" >/dev/null; }   # 只编译新文件夹里的，不覆盖

convert_one() {   # <输出文件夹> <转换选项…>
  out="$1"; shift
  if [ -d "$out/mobileclip2_s2_image.mlmodelc" ]; then echo "$out: 已有，跳过"; return; fi
  mkdir -p "$out"
  "$HEAVY" "$PY" -I Tools/convert_mobileclip2.py --checkpoint "$SIZE/downloads/mobileclip2/mobileclip2_s2.pt" \
    --arch MobileCLIP2-S2 --prefix mobileclip2_s2 --out "$out" --image-only \
    --check-images "$COCO/val2017" --check-count 32 "$@" > "$out/convert.log" 2>&1 || { tail -20 "$out/convert.log"; exit 1; }
  compile "$out/mobileclip2_s2_image.mlpackage"
  echo "$out: 和 PyTorch 的余弦 $(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['check_image_cosine'])" "$out/mobileclip2_s2_conversion.json")"
}

cmd="$1"; [ $# -gt 0 ] && shift
case "$cmd" in
convert)
  for s in "$@"; do convert_one "$R3/m2s2_$s/fp16" --image-size "$s"; done ;;
convert18)
  for s in "$@"; do convert_one "$R3/m2s2_$s-ios18/fp16" --image-size "$s" --target iOS18; done ;;
multifunction)
  out="$R3/$1"; def="$2"; shift 2
  if [ -d "$out/mobileclip2_s2_image.mlmodelc" ]; then echo "$out: 已有，跳过"; exit 0; fi
  mkdir -p "$out"
  fns=""
  for a in "$@"; do fns="$fns ${a%%=*}=$(dir_of "${a#*=}")/mobileclip2_s2_image.mlpackage"; done
  # shellcheck disable=SC2086
  "$HEAVY" "$PY" -I Evaluation/models/r3_multifunction.py "$out/mobileclip2_s2_image.mlpackage" "$def" $fns 2>&1 \
    | grep -v "^scikit-learn\|^Torch version\|Running MIL"
  compile "$out/mobileclip2_s2_image.mlpackage" ;;
multi)
  if [ -n "$2" ]; then
    convert_one "$R3/m2s2_multi$(echo "$1" | tr ',' '-')-$(echo "$2" | tr 'A-Z' 'a-z')/fp16" --image-sizes "$1" --target "$2"
  else
    convert_one "$R3/m2s2_multi$(echo "$1" | tr ',' '-')/fp16" --image-sizes "$1"
  fi ;;
pal8)
  m="$1"; out="$R3/$m/img-pal8"
  if [ -d "$out/mobileclip2_s2_image.mlmodelc" ]; then echo "$out: 已有，跳过"; exit 0; fi
  mkdir -p "$out"
  "$HEAVY" "$PY" -I Tools/compress_mobileclip.py "$R3/$m/fp16/mobileclip2_s2_image.mlpackage" "$out/mobileclip2_s2_image.mlpackage" \
    pal8 --workers 8 > "$out/compress.log" 2>&1 || { tail -20 "$out/compress.log"; exit 1; }
  compile "$out/mobileclip2_s2_image.mlpackage"
  echo "$out: $(stat -f %z "$out/mobileclip2_s2_image.mlpackage/Data/com.apple.CoreML/weights/weight.bin") 字节" ;;
build-bench)
  "$HEAVY" swiftc -O -lsqlite3 -o "$BENCH.new" \
    ImageSearch/Models/ImageRecord.swift ImageSearch/Search/*.swift \
    ImageSearch/Indexing/ImageAnalyzer.swift ImageSearch/Indexing/MobileCLIP.swift ImageSearch/Indexing/IndexStore.swift \
    ImageSearch/Indexing/IndexTiming.swift ImageSearch/Indexing/IndexingEngine.swift ImageSearch/Indexing/ImportedImageStore.swift \
    ImageSearch/Indexing/QuickEmbedding.swift ImageSearch/Indexing/StartupTiming.swift Evaluation/bench/MacStubs.swift Evaluation/bench/main.swift
  mv -f "$BENCH.new" "$BENCH"
  echo "编译好 $BENCH" ;;
e2e)
  name="$1"; rounds="$2"; lanes="$3"; shift 3
  models=""
  for m in "$@"; do models="$models $(img "$m")"; done
  # shellcheck disable=SC2086
  python3 -I Evaluation/models/r3_e2e.py "$RES/r3_e2e_$name.json" "$rounds" "$lanes" "$(txt "$TXT_S2")" $models ;;
quick)
  for m in "$@"; do
    s="$(safe "$m")"; db="$EV/db/quick_$s.sqlite"
    cp -c "$EV/db/template.sqlite" "$db"      # 每次从 COCO 索引库的一份副本开始（共用的那份不动）
    "$HEAVY" "$BENCH" reembed "$db" "$COCO/val2017" "$(dirname "$(img "$m")")" --resources "$RESOURCES" --path quick \
      --image-model "$(img "$m")" --text-model "$(txt "$TXT_S2")" > "$EV/quick_$s.log" 2>&1 || { tail -20 "$EV/quick_$s.log"; exit 1; }
    "$PY" -I Evaluation/models/export_index_vectors.py "$db" "$SIZE/eval/m2s2_fp16/image_ids.txt" "$EV/quick_$s"
    "$BIN" recall "$EV/quick_$s" "$(textvec "$m")" "$RES/r3_recall_quick_$s.json" | grep "^all"
  done ;;
paired)
  name="$1"; a="$2"; b="$3"
  "$PY" -I Evaluation/models/paired.py "$EV/quick_$(safe "$a")" "$(textvec "$a")" "$EV/quick_$(safe "$b")" "$(textvec "$b")" \
    "$RES/r3_paired_$name.json" --label "$b vs $a（第 1 步的做法）" | grep " all:" ;;
speed)
  name="$1"; shift
  models=""
  for m in "$@"; do models="$models $(with_size "$m")"; done
  { echo "== $(date '+%F %T') r3 modelonly $name start"; uptime; ps -Ao pcpu=,comm= -r | head -5; } >> "$SIZE/eval/load.log"
  # shellcheck disable=SC2086
  "$HEAVY" "$BIN" modelonly "$COCO/val2017" "${SPEED_IMAGES:-500}" "${SPEED_ROUNDS:-6}" $models --units all --out "$RES/modelonly_r3_$name.json"
  { echo "== $(date '+%F %T') r3 modelonly $name end"; uptime; ps -Ao pcpu=,comm= -r | head -5; } >> "$SIZE/eval/load.log" ;;
spec)
  name="$1"; shift
  dirs=""
  for m in "$@"; do dirs="$dirs $(dir_of "$m")"; done
  # shellcheck disable=SC2086
  "$HEAVY" "$PY" -I Evaluation/models/r3_spec.py "$RES/r3_spec_$name.json" $dirs 2>&1 | grep -v "^scikit-learn\|^Torch version" ;;
coldload)
  name="$1"; shift
  models=""
  for m in "$@"; do models="$models $(with_size "$m")"; done
  mkdir -p "$EV/coldload"
  # shellcheck disable=SC2086
  "$HEAVY" "$PY" -I Evaluation/models/coldload.py "$EV/coldload" "$RES/coldload_r3_$name.json" $models --rounds 3 2>&1 \
    | grep -v "^scikit-learn\|^Torch version" ;;
units)
  name="$1"; shift
  models=""
  for m in "$@"; do models="$models $(dir_of "${m%@*}")/mobileclip2_s2_image.mlpackage@${m##*@}"; done
  # shellcheck disable=SC2086
  "$HEAVY" "$PY" -I Evaluation/models/r3_check_units.py "$SIZE/downloads/mobileclip2/mobileclip2_s2.pt" MobileCLIP2-S2 \
    "$COCO/val2017" 32 "$RES/r3_units_$name.json" $models 2>&1 | grep -v "^scikit-learn\|^Torch version" ;;
mixed)
  c="$1"; f="$2"
  "$HEAVY" "$PY" -I Evaluation/models/r3_mixed.py "$EV/quick_$(safe "$c")" "$EV/quick_$(safe "$f")" "$SIZE/eval/m2s2_txt-pal6" \
    "$SIZE/eval/prompts_m2s2_txt-pal6" "$RES/r3_mixed_$(safe "$c").json" --label "$c（粗）和 $f（精）" ;;
thumbs)
  "$HEAVY" swiftc -O -lsqlite3 -o "$SIZE/bin/thumbs.new" \
    ImageSearch/Models/ImageRecord.swift ImageSearch/Search/*.swift \
    ImageSearch/Indexing/ImageAnalyzer.swift ImageSearch/Indexing/MobileCLIP.swift ImageSearch/Indexing/IndexStore.swift \
    ImageSearch/Indexing/IndexTiming.swift ImageSearch/Indexing/IndexingEngine.swift ImageSearch/Indexing/ImportedImageStore.swift \
    ImageSearch/Indexing/QuickEmbedding.swift ImageSearch/Indexing/StartupTiming.swift Evaluation/bench/MacStubs.swift Evaluation/models/thumbs.swift
  mv -f "$SIZE/bin/thumbs.new" "$SIZE/bin/thumbs"
  "$HEAVY" "$SIZE/bin/thumbs" "$COCO/val2017" 500 5 "$@" --out "$RES/r3_thumbs.json" ;;
*) sed -n '2,57p' "$0"; exit 2 ;;
esac
