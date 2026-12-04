#!/bin/sh
# 量「换上某套模型以后整个 App 多大」：复制一个已经构建好的 ImageSearch.app，把里面的两个 MobileCLIP 模型
# 换成候选的 .mlmodelc（按 App 现在找的文件名 mobileclip_s2_image / _text 放进去），量目录的字节数、du 的大小，
# 以及打成 ipa（Payload/ImageSearch.app 的 zip，-9）以后的字节数。
# Xcode 打包时对 .mlpackage 做的就是 coremlc compile（参数见 team/reports/size.md），产物和单独编译的大小相同，
# 所以换进去的结果就是 Xcode 用这套模型构建出来的包，只差签名。
#
# 用法：sh Tools/package_size.sh <ImageSearch.app> <图像.mlmodelc> <文本.mlmodelc> [名字]
# 输出一行 TSV：名字  整包字节  du(KiB)  图像模型字节  文本模型字节  ipa字节
set -e
app="$1"; img="$2"; txt="$3"; name="${4:-candidate}"
work="$(mktemp -d "${TMPDIR:-/tmp}/tusou-size-pkg.XXXXXX")"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/Payload"
cp -R "$app" "$work/Payload/ImageSearch.app"
a="$work/Payload/ImageSearch.app"
rm -rf "$a/mobileclip_s2_image.mlmodelc" "$a/mobileclip_s2_text.mlmodelc"
cp -R "$img" "$a/mobileclip_s2_image.mlmodelc"
cp -R "$txt" "$a/mobileclip_s2_text.mlmodelc"
bytes() { find "$1" -type f -exec stat -f %z {} + | awk '{s += $1} END {print s}'; }
total=$(bytes "$a"); du=$(du -sk "$a" | cut -f1)
ib=$(bytes "$a/mobileclip_s2_image.mlmodelc"); tb=$(bytes "$a/mobileclip_s2_text.mlmodelc")
(cd "$work" && zip -qr -9 -X app.ipa Payload)
ipa=$(stat -f %z "$work/app.ipa")
printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "$total" "$du" "$ib" "$tb" "$ipa"
