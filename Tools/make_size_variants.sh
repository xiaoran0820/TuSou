#!/bin/sh
# size 会话：从原始模型重新生成候选变体，每个变体一个文件夹（.mlpackage + 来历 .json + 编译好的 .mlmodelc）。
#   s2      压缩 App 现在用的 MobileCLIP-S2（ImageSearch/MLModels/ 里 Apple 的 Core ML 版）
#   m2s0    把 Apple 的 MobileCLIP2-S0 PyTorch 权重转成 Core ML，再压缩
#   m2s2    同上，MobileCLIP2-S2
# 需要：虚拟环境 $VENV（默认 ~/.venvs/tusou-size；装了哪些包见 team/reports/size.md），
#       MobileCLIP2 权重在 $SIZE/downloads/mobileclip2/（下载地址、SHA-256 见报告）。
# 重活（压缩、转换）经 team/bin/heavy 排队。同样的输入、同样的包版本，重跑得到同样的权重文件。
#
# 用法：sh Tools/make_size_variants.sh <s2|m2s0|m2s2> [方案…]
#   方案写法：img-<scheme> 或 txt-<scheme>，scheme 是 Tools/compress_mobileclip.py 的方案（lin8 / pal8 / pal6 / pal4），
#   可以带「+g<scheme>」给词向量表单独指定（如 txt-pal4+gpal8），可以带「-k<名单>」让 Tools/keep/<家族>_<名单>.txt
#   里列的权重保持半精度（如 m2s0 的 img-pal8-kfront）。不写方案就是 img-lin8 img-pal8 img-pal6 img-pal4
#   txt-lin8 txt-pal8 txt-pal6 txt-pal4。m2s0 / m2s2 先转换出 fp16（已经有就跳过）；方案写 convert 就只转换。
#   已经有 .mlmodelc 的变体跳过（要重做就先删掉那个文件夹）。
set -e
cd "$(dirname "$0")/.."
ROOT="$(cd "$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")" && pwd)"
SIZE="${SIZE:-$ROOT/models/size}"
VENV="${VENV:-$HOME/.venvs/tusou-size}"
HEAVY="$(cd .. && pwd)/team/bin/heavy"
PY="$VENV/bin/python"

compile() {   # <x.mlpackage> → 同一文件夹里的 x.mlmodelc（和 Xcode 一样用 coremlc；大小与 --platform ios 编译的相同）
  out="$(dirname "$1")"
  rm -rf "${1%.mlpackage}.mlmodelc"
  xcrun coremlcompiler compile "$1" "$out" >/dev/null
}

family="$1"; shift
case "$family" in
s2)   prefix=mobileclip_s2;   src="$(pwd)/ImageSearch/MLModels" ;;
m2s0) prefix=mobileclip2_s0;  src="$SIZE/m2s0/fp16"; arch=MobileCLIP2-S0; ckpt="$SIZE/downloads/mobileclip2/mobileclip2_s0.pt" ;;
m2s2) prefix=mobileclip2_s2;  src="$SIZE/m2s2/fp16"; arch=MobileCLIP2-S2; ckpt="$SIZE/downloads/mobileclip2/mobileclip2_s2.pt" ;;
*) sed -n '2,15p' "$0"; exit 2 ;;
esac

if [ "$family" != s2 ] && [ ! -d "$src/${prefix}_image.mlpackage" ]; then
  mkdir -p "$src"
  "$HEAVY" "$PY" -I Tools/convert_mobileclip2.py --checkpoint "$ckpt" --arch "$arch" --prefix "$prefix" --out "$src" \
    --check-images "$ROOT/datasets/coco2017/val2017" --check-count 32
  compile "$src/${prefix}_image.mlpackage"
  compile "$src/${prefix}_text.mlpackage"
fi
if [ "$family" = s2 ] && [ ! -d "$SIZE/s2/fp16/${prefix}_image.mlmodelc" ]; then
  mkdir -p "$SIZE/s2/fp16"
  xcrun coremlcompiler compile "$src/${prefix}_image.mlpackage" "$SIZE/s2/fp16" >/dev/null
  xcrun coremlcompiler compile "$src/${prefix}_text.mlpackage" "$SIZE/s2/fp16" >/dev/null
fi

[ "$1" = convert ] && exit 0      # 只转换 / 编译 fp16，不压缩
[ $# -eq 0 ] && set -- img-lin8 img-pal8 img-pal6 img-pal4 txt-lin8 txt-pal8 txt-pal6 txt-pal4
for v in "$@"; do
  part="${v%%-*}"; spec="${v#*-}"
  keep=""
  case "$spec" in *-k*)
    list="Tools/keep/${family}_${spec##*-k}.txt"
    [ -f "$list" ] || { echo "没有名单 $list"; exit 2; }
    keep="^(?:$(grep -v '^#' "$list" | sed 's/[.^$*+?()[{\|]/\\&/g' | paste -sd'|' -))\$"
    spec="${spec%-k*}" ;;
  esac
  scheme="${spec%%+*}"; gather=""
  case "$spec" in *+g*) gather="--gather ${spec#*+g}" ;; esac
  case "$part" in img) kind=image ;; txt) kind=text ;; *) echo "方案写错了：$v"; exit 2 ;; esac
  out="$SIZE/$family/$v"
  if [ -d "$out/${prefix}_$kind.mlmodelc" ]; then echo "$v: 已有，跳过"; continue; fi
  mkdir -p "$out"
  "$HEAVY" "$PY" -I Tools/compress_mobileclip.py "$src/${prefix}_$kind.mlpackage" "$out/${prefix}_$kind.mlpackage" \
    "$scheme" $gather ${keep:+--keep "$keep"} --workers 8 > "$out/compress.log" 2>&1 || { tail -20 "$out/compress.log"; exit 1; }
  compile "$out/${prefix}_$kind.mlpackage"
  echo "$v: $(stat -f %z "$out/${prefix}_$kind.mlpackage/Data/com.apple.CoreML/weights/weight.bin") 字节"
done
