// size 第三轮：快速通道读小图（App 自己的 QuickEmbedding.fileThumbnail）单线程每张多久，按目标短边分开量。
// ImageIO 读 JPEG 时，要的小图不超过原图的一半就能按 1/2（或更小）解码；COCO 的图大多是 640×480 / 640×427，
// 短边 240 以内时长边不超过 320，应该落在 1/2 解码那一档，241 起要整张解码再缩。
//
// 编译（和 bench 同一批 App 源文件，见 run_round3.sh thumbs）后：
//   thumbs <val2017 目录> <张数> <轮数> <短边>… [--out 结果 JSON]
// 先把这些图整个读一遍（进文件缓存），之后每轮里各个短边轮流读同一批图，报每张的中位数。只用一个线程。
// 另外按原图尺寸分组（640×480、640×427，横竖都算；其余归「其他」）各报一遍，看 1/2 解码的门槛落在哪。
import CoreGraphics
import Foundation
import ImageIO

@main
struct Thumbs {
    static func main() throws {
        var args = Array(CommandLine.arguments.dropFirst())
        var out: String?
        if let i = args.firstIndex(of: "--out") {
            out = args[i + 1]
            args.removeSubrange(i...(i + 1))
        }
        guard args.count >= 4, let count = Int(args[1]), let rounds = Int(args[2]) else {
            FileHandle.standardError.write("用法：thumbs <val2017 目录> <张数> <轮数> <短边>… [--out 结果 JSON]\n".data(using: .utf8)!)
            exit(2)
        }
        let dir = URL(fileURLWithPath: args[0])
        let sides = args[3...].compactMap { Int($0) }
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension.lowercased() == "jpg" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .prefix(count)
        for f in files { _ = try? Data(contentsOf: f) }   // 进文件缓存，量的只是解码和缩放

        // 原图尺寸（只读文件头，不计时）
        let original: [CGSize] = files.map { f in
            guard let src = CGImageSourceCreateWithURL(f as CFURL, nil),
                  let p = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
                  let w = p[kCGImagePropertyPixelWidth] as? Int, let h = p[kCGImagePropertyPixelHeight] as? Int else { return .zero }
            return CGSize(width: w, height: h)
        }
        // 按原图尺寸分组（不分横竖）
        let groupOf: [String] = original.map { o in
            let key = "\(Int(max(o.width, o.height)))×\(Int(min(o.width, o.height)))"
            return ["640×480", "640×427"].contains(key) ? key : "其他"
        }
        let groups = ["640×480", "640×427", "其他"].filter { g in groupOf.contains(g) }
        var times = [Int: [Double]]()
        var groupTimes = [Int: [String: [Double]]]()   // 短边 → 分组 → 每轮这一组每张的平均
        var outLong = [Int: [Int]]()    // 每张读出来的小图的长边（最后一轮的）
        for _ in 0..<rounds {
            for side in sides {
                var longs = [Int]()
                longs.reserveCapacity(files.count)
                var each = [Double]()
                each.reserveCapacity(files.count)
                let start = DispatchTime.now().uptimeNanoseconds
                for f in files {
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    autoreleasepool {
                        let image = QuickEmbedding.fileThumbnail(at: f, minShortSide: side)
                        longs.append(image.map { max($0.width, $0.height) } ?? 0)
                    }
                    each.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
                }
                let end = DispatchTime.now().uptimeNanoseconds
                times[side, default: []].append(Double(end - start) / 1e6 / Double(files.count))
                for g in groups {
                    let mine = zip(each, groupOf).filter { $0.1 == g }.map(\.0)
                    groupTimes[side, default: [:]][g, default: []].append(mine.reduce(0, +) / Double(mine.count))
                }
                outLong[side] = longs
            }
        }
        var example = [Int: [Int]]()
        var halfOrLess = [Int: Int]()   // 读出来的小图长边不超过原图长边一半（JPEG 能按 1/2 或更小解码）的张数
        for side in sides {
            if let f = files.first, let image = QuickEmbedding.fileThumbnail(at: f, minShortSide: side) {
                example[side] = [image.width, image.height]
            }
            halfOrLess[side] = zip(outLong[side] ?? [], original).filter { l, o in l > 0 && CGFloat(l * 2) <= max(o.width, o.height) }.count
        }
        var rows = [[String: Any]]()
        for side in sides {
            let t = times[side]!.sorted()
            let median = t[t.count / 2]
            var byGroup = [[String: Any]]()
            var parts = [String]()
            for g in groups {
                let gt = (groupTimes[side]?[g] ?? []).sorted()
                let members = groupOf.indices.filter { groupOf[$0] == g }
                let half = members.filter { k in
                    let l = (outLong[side] ?? [])[k], o = original[k]
                    return l > 0 && CGFloat(l * 2) <= max(o.width, o.height)
                }.count
                byGroup.append(["original": g, "images": members.count, "median_ms": gt[gt.count / 2],
                                "ms_per_image": groupTimes[side]?[g] ?? [], "long_side_at_most_half": half])
                parts.append(String(format: "%@ %ld 张 %.3f ms（一半以内 %ld）", g, members.count, gt[gt.count / 2], half))
            }
            rows.append(["short_side": side, "ms_per_image": times[side]!, "median_ms": median,
                         "example_size": example[side] ?? [], "long_side_at_most_half": halfOrLess[side] ?? 0,
                         "by_original_size": byGroup])
            print(String(format: "短边 %4ld：每张 %.3f ms（中位数）；第一张读成 %@；长边不超过原图一半的 %ld / %ld 张；按原图尺寸：%@",
                         side, median, (example[side] ?? []).map(String.init).joined(separator: "×"), halfOrLess[side] ?? 0, files.count,
                         parts.joined(separator: "；")))
        }
        if let out {
            let iso = ISO8601DateFormatter()
            let result: [String: Any] = ["date": iso.string(from: Date()), "images": files.count, "rounds": rounds, "threads": 1,
                                         "what": "QuickEmbedding.fileThumbnail(at:minShortSide:), files already in the file cache; by_original_size groups the images by their original size (either orientation)",
                                         "sides": rows]
            let data = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: URL(fileURLWithPath: out))
        }
    }
}
