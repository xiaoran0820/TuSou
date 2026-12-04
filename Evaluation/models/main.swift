// 模型变体评测（size 会话，2026-12-04）：在 Mac 上用 App 自己的 MobileCLIP 代码（同样的缩图、中心裁剪、分词、
// 归一化）评一个模型变体，给「体积 / 准确率 / 速度」的取舍提供数字。不读写共用的 datasets/coco2017/index.sqlite。
//
// 用法（编译和批量运行见同目录的 run_models.sh）：
//   evaluate-models embed <val2017 目录> <captions_val2017.json> <图像模型.mlmodelc> <文本模型.mlmodelc> <资源目录> <输出目录>
//                         [--units all|cpu|ane|gpu] [--only images|texts] [--text-lanes N]
//       给 5,000 张图（App 的做法：按 1,280 像素读进来，MLFeatureValue 中心裁剪缩放）和 25,014 条英文描述算向量，
//       写进输出目录：image.f32 + image_ids.txt，text.f32 + text_ids.txt（每行「描述编号<TAB>图片编号」），meta_*.json
//   evaluate-models recall <图片向量目录> <描述向量目录> <结果 JSON>
//       文找图、图找文的 Recall@1/5/10。all：5,000 张一个图库（和基线 `evaluate model` 同一口径）；
//       val：accuracy 定的验证那一半（编号是奇数的 2,463 张单独当一个图库，见 Evaluation/COCO/SPLIT.md）。
//       图片向量和描述向量可以来自不同变体（例如只压缩文本编码器时，图片向量沿用原模型的）
//   evaluate-models compare <向量目录 A> <向量目录 B> <结果 JSON>
//       同一批图 / 同一批描述在两个变体下的向量的余弦相似度（平均、最差 1% 的分界、最差），
//       以及文找图排第一的图不变的比例（两边各用自己的图片和描述向量）
//   evaluate-models bench <val2017 目录> <张数> <图像模型.mlmodelc> <文本模型.mlmodelc> <资源目录> <结果 JSON> [--units ...]
//       Mac 上的速度：两个模型各加载两次的时间；图像编码（App 的做法，含裁剪缩放）一次 1 张、4 张同时；
//       只算模型（输入事先准备好）4 张同时；文本编码每条几毫秒
//   evaluate-models modelonly <val2017 目录> <张数> <轮数> <图像模型.mlmodelc[#函数名][@边长]>… [--units ...] [--out 结果 JSON]
//       几个图像模型在同一进程里交替量「只算模型」（输入事先准备好）4 路、1 路每张几毫秒，每轮换一次顺序，取中位数；
//       最后再交替量各模型的加载时间
//   evaluate-models textonly <captions_val2017.json> <条数> <轮数> <资源目录> <文本模型.mlmodelc>… [--units ...] [--out 结果 JSON]
//       几个文本模型在同一进程里交替量：每轮各加载一次（计时），再一条一条编码不同的描述（分词事先做好），取中位数

import Accelerate
import CoreGraphics
import CoreML
import Foundation
import Vision

let args = CommandLine.arguments
guard args.count >= 2 else { print("用法见文件开头"); exit(2) }

func option(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}

let unitsName = option("--units") ?? "all"
let computeUnits: MLComputeUnits = {
    switch unitsName {
    case "all": return .all
    case "cpu": return .cpuOnly
    case "ane": return .cpuAndNeuralEngine
    case "gpu": return .cpuAndGPU
    default: print("--units 只能是 all / cpu / ane / gpu"); exit(2)
    }
}()

func loadCLIP(image: URL, text: URL, resources: URL, concurrency: Int = MobileCLIP.recommendedImageConcurrency) -> MobileCLIP {
    guard let tok = CLIPTokenizer(vocabURL: resources.appendingPathComponent("clip-vocab.json"),
                                  mergesURL: resources.appendingPathComponent("clip-merges.txt")),
          let clip = MobileCLIP(imageModelURL: image, textModelURL: text, tokenizer: tok,
                                computeUnits: computeUnits, imageConcurrency: concurrency) else {
        print("模型或词表加载失败：\(image.path) / \(text.path)"); exit(1)
    }
    return clip
}

func json(_ url: URL) throws -> [String: Any] {
    try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
}

func writeJSON(_ object: Any, _ path: String) throws {
    try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: path))
}

/// 写进结果文件的路径：相对项目根（从这个路径往上找到第一个有 .git 的文件夹，例如 models/size/m2s0/fp16/…），
/// 结果文件里就不会有这台电脑的用户名；不在任何项目里的路径原样写
func projectRelative(_ path: String) -> String {
    let full = URL(fileURLWithPath: path).standardizedFileURL.path
    var dir = (full as NSString).deletingLastPathComponent
    while dir != "/" && !dir.isEmpty {
        if FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent(".git")) {
            return String(full.dropFirst(dir.count + 1))
        }
        dir = (dir as NSString).deletingLastPathComponent
    }
    return full
}

func writeFloats(_ v: [Float], _ url: URL) throws {
    try v.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: url)
}

func readFloats(_ url: URL) throws -> [Float] {
    let data = try Data(contentsOf: url)
    return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

func lines(_ url: URL) throws -> [String] {
    try String(contentsOf: url, encoding: .utf8).split(separator: "\n").map(String.init)
}

/// 矩阵乘法 C(m×n) = A(m×k) · B(k×n)，行优先
func matmul(_ a: [Float], _ b: [Float], m: Int, n: Int, k: Int) -> [Float] {
    var c = [Float](repeating: 0, count: m * n)
    vDSP_mmul(a, 1, b, 1, &c, 1, vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
    return c
}

func fileBytes(_ url: URL) -> Int {
    guard let e = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey]) else { return 0 }
    var total = 0
    for case let f as URL in e { total += (try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0) ?? 0 }
    return total
}

let d = 512

/// 向量目录：image.f32 + image_ids.txt，text.f32 + text_ids.txt
struct Vectors {
    var imageIDs: [Int] = []
    var images: [Float] = []
    var textIDs: [Int] = []          // 描述编号（COCO annotation id）
    var textImageIDs: [Int] = []     // 每条描述属于哪张图
    var texts: [Float] = []

    static func load(_ dir: URL, images wantImages: Bool = true, texts wantTexts: Bool = true) throws -> Vectors {
        var v = Vectors()
        if wantImages {
            v.imageIDs = try lines(dir.appendingPathComponent("image_ids.txt")).map { Int($0)! }
            v.images = try readFloats(dir.appendingPathComponent("image.f32"))
            precondition(v.images.count == v.imageIDs.count * d, "image.f32 和 image_ids.txt 对不上")
        }
        if wantTexts {
            for l in try lines(dir.appendingPathComponent("text_ids.txt")) {
                let p = l.split(separator: "\t").map { Int($0)! }
                v.textIDs.append(p[0]); v.textImageIDs.append(p[1])
            }
            v.texts = try readFloats(dir.appendingPathComponent("text.f32"))
            precondition(v.texts.count == v.textIDs.count * d, "text.f32 和 text_ids.txt 对不上")
        }
        return v
    }
}

/// 文找图、图找文的排名（和 Evaluation/COCO/main.swift 的 `model` 子命令同一算法：比目标分数严格高的个数 + 1）
func ranks(images: [Float], nImg: Int, texts: [Float], textImage: [Int]) -> (t2i: [Int], i2t: [Int]) {
    let nTxt = textImage.count
    var imgT = [Float](repeating: 0, count: d * nImg)
    for j in 0..<nImg { for k in 0..<d { imgT[k * nImg + j] = images[j * d + k] } }
    var t2i = [Int](repeating: 0, count: nTxt)
    for s in stride(from: 0, to: nTxt, by: 1000) {
        let m = min(1000, nTxt - s)
        let sims = matmul(Array(texts[(s * d)..<((s + m) * d)]), imgT, m: m, n: nImg, k: d)
        for i in 0..<m {
            let row = sims[(i * nImg)..<((i + 1) * nImg)]
            let target = row[row.startIndex + textImage[s + i]]
            t2i[s + i] = row.filter { $0 > target }.count + 1
        }
    }
    var txtT = [Float](repeating: 0, count: d * nTxt)
    for i in 0..<nTxt { for k in 0..<d { txtT[k * nTxt + i] = texts[i * d + k] } }
    var own = [[Int]](repeating: [], count: nImg)
    for (i, j) in textImage.enumerated() { own[j].append(i) }
    var i2t = [Int](repeating: 0, count: nImg)
    for s in stride(from: 0, to: nImg, by: 250) {
        let m = min(250, nImg - s)
        let sims = matmul(Array(images[(s * d)..<((s + m) * d)]), txtT, m: m, n: nTxt, k: d)
        for i in 0..<m {
            let row = sims[(i * nTxt)..<((i + 1) * nTxt)]
            let best = own[s + i].map { row[row.startIndex + $0] }.max() ?? 1
            i2t[s + i] = row.filter { $0 > best }.count + 1
        }
    }
    return (t2i, i2t)
}

func recall(_ r: [Int], _ k: Int) -> Double { Double(r.filter { $0 <= k }.count) / Double(r.count) }

func percentile(_ sorted: [Float], _ p: Double) -> Float {
    sorted[min(sorted.count - 1, max(0, Int((Double(sorted.count) * p).rounded(.down))))]
}

switch args[1] {

// MARK: - 算向量
case "embed":
    guard args.count >= 8 else { print("用法见文件开头"); exit(2) }
    let imagesDir = URL(fileURLWithPath: args[2]), captionsURL = URL(fileURLWithPath: args[3])
    let imageModel = URL(fileURLWithPath: args[4]), textModel = URL(fileURLWithPath: args[5])
    let resources = URL(fileURLWithPath: args[6]), out = URL(fileURLWithPath: args[7])
    let only = option("--only")
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    var t = Date()
    let clip = loadCLIP(image: imageModel, text: textModel, resources: resources)
    let loadSeconds = Date().timeIntervalSince(t)

    if only != "texts" {
        let files = try FileManager.default.contentsOfDirectory(atPath: imagesDir.path).filter { $0.hasSuffix(".jpg") }
            .sorted { Int($0.dropLast(4))! < Int($1.dropLast(4))! }
        var vectors = [Float](repeating: 0, count: files.count * d)
        final class Box: @unchecked Sendable {
            var v: [[Float]?]; let lock = NSLock()
            init(_ n: Int) { v = Array(repeating: nil, count: n) }
            func set(_ i: Int, _ x: [Float]?) { lock.lock(); v[i] = x; lock.unlock() }
        }
        print("图片 \(files.count) 张，计算单元 \(unitsName)，开始算向量…")
        t = Date()
        var failed: [String] = []
        for chunkStart in stride(from: 0, to: files.count, by: 64) {
            let chunk = Array(files[chunkStart..<min(chunkStart + 64, files.count)])
            let box = Box(chunk.count)
            // 和 `evaluate index` 一样：一批 64 张并行读图，MobileCLIP 内部最多同时算 4 张
            DispatchQueue.concurrentPerform(iterations: chunk.count) { i in
                guard let img = ImageAnalyzer.downsampledImage(at: imagesDir.appendingPathComponent(chunk[i]),
                                                               maxPixel: ImageAnalyzer.analysisMaxPixel) else { return }
                box.set(i, clip.embed(image: img))
            }
            for (i, v) in box.v.enumerated() {
                guard let v, v.count == d else { failed.append(chunk[i]); continue }
                for k in 0..<d { vectors[(chunkStart + i) * d + k] = v[k] }
            }
            if (chunkStart / 64) % 20 == 19 { print("  \(chunkStart + chunk.count) 张（\(Int(Date().timeIntervalSince(t))) 秒）") }
        }
        let seconds = Date().timeIntervalSince(t)
        guard failed.isEmpty else { print("有 \(failed.count) 张算不出向量：\(failed.prefix(5))"); exit(1) }
        try writeFloats(vectors, out.appendingPathComponent("image.f32"))
        try files.map { String(Int($0.dropLast(4))!) }.joined(separator: "\n").write(to: out.appendingPathComponent("image_ids.txt"), atomically: true, encoding: .utf8)
        try writeJSON(["model": projectRelative(imageModel.path), "model_bytes": fileBytes(imageModel), "units": unitsName, "images": files.count,
                       "seconds_total": seconds, "ms_per_image_incl_decode": seconds / Double(files.count) * 1000,
                       "load_seconds_both_models": loadSeconds, "date": ISO8601DateFormatter().string(from: Date())],
                      out.appendingPathComponent("meta_images.json").path)
        print(String(format: "图片向量完成：%d 张，%.1f 秒（含读图，%.2f ms/张）", files.count, seconds, seconds / Double(files.count) * 1000))
    }

    if only != "images" {
        let caps = try json(captionsURL)
        let validImages = Set((caps["images"] as! [[String: Any]]).map { $0["id"] as! Int })
        let anns = (caps["annotations"] as! [[String: Any]]).compactMap { a -> (id: Int, img: Int, text: String)? in
            guard let id = a["id"] as? Int, let img = a["image_id"] as? Int, let t = a["caption"] as? String,
                  validImages.contains(img) else { return nil }
            return (id, img, t.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        // App 一次只编码一条（MobileCLIP 内部的 textGate）。评测时开 --text-lanes 个独立的 MobileCLIP 实例分头编码，
        // 每条描述仍由同一个模型单独算一次，向量和一条一条算的相同（run_models.sh 用原版 S2 核对过），只是更快
        let lanes = max(1, Int(option("--text-lanes") ?? "1") ?? 1)
        let clips = [clip] + (1..<lanes).map { _ in loadCLIP(image: imageModel, text: textModel, resources: resources) }
        print("描述 \(anns.count) 条，\(lanes) 个实例并行，开始算向量…")
        final class TextBox: @unchecked Sendable {
            var v: [Float]; var failed: [Int] = []; var done = 0; let lock = NSLock()
            init(_ n: Int) { v = [Float](repeating: 0, count: n) }
        }
        let tbox = TextBox(anns.count * d)
        t = Date()
        let start0 = t
        DispatchQueue.concurrentPerform(iterations: lanes) { lane in
            for i in stride(from: lane, to: anns.count, by: lanes) {
                let e = clips[lane].embed(text: anns[i].text)
                tbox.lock.lock()
                if let e, e.count == d { for k in 0..<d { tbox.v[i * d + k] = e[k] } } else { tbox.failed.append(anns[i].id) }
                tbox.done += 1
                if tbox.done % 5000 == 0 { print("  \(tbox.done) 条（\(Int(Date().timeIntervalSince(start0))) 秒）") }
                tbox.lock.unlock()
            }
        }
        guard tbox.failed.isEmpty else { print("描述算不出向量：\(tbox.failed.prefix(5))"); exit(1) }
        let texts = tbox.v
        let seconds = Date().timeIntervalSince(t)
        try writeFloats(texts, out.appendingPathComponent("text.f32"))
        try anns.map { "\($0.id)\t\($0.img)" }.joined(separator: "\n").write(to: out.appendingPathComponent("text_ids.txt"), atomically: true, encoding: .utf8)
        try writeJSON(["model": projectRelative(textModel.path), "model_bytes": fileBytes(textModel), "units": unitsName, "captions": anns.count,
                       "text_lanes": lanes, "seconds_total": seconds, "ms_per_caption_wall": seconds / Double(anns.count) * 1000,
                       "date": ISO8601DateFormatter().string(from: Date())],
                      out.appendingPathComponent("meta_texts.json").path)
        print(String(format: "描述向量完成：%d 条，%.1f 秒（%.2f ms/条）", anns.count, seconds, seconds / Double(anns.count) * 1000))
    }

// MARK: - Recall@K
case "recall":
    guard args.count >= 5 else { print("用法见文件开头"); exit(2) }
    let iv = try Vectors.load(URL(fileURLWithPath: args[2]), texts: false)
    let tv = try Vectors.load(URL(fileURLWithPath: args[3]), images: false)
    var result: [String: Any] = ["image_vectors": projectRelative(args[2]), "text_vectors": projectRelative(args[3])]
    for (name, keep) in [("all", { (_: Int) in true }), ("val", { (id: Int) in id % 2 == 1 })] {
        let imgRows = iv.imageIDs.enumerated().filter { keep($0.element) }
        let pos = Dictionary(uniqueKeysWithValues: imgRows.enumerated().map { ($1.element, $0) })
        var images = [Float](); images.reserveCapacity(imgRows.count * d)
        for (j, _) in imgRows { images.append(contentsOf: iv.images[(j * d)..<((j + 1) * d)]) }
        var texts = [Float](), textImage = [Int]()
        for (i, img) in tv.textImageIDs.enumerated() where pos[img] != nil {
            texts.append(contentsOf: tv.texts[(i * d)..<((i + 1) * d)]); textImage.append(pos[img]!)
        }
        let (t2i, i2t) = ranks(images: images, nImg: imgRows.count, texts: texts, textImage: textImage)
        result[name] = ["images": imgRows.count, "captions": textImage.count,
                        "text_to_image": ["R@1": recall(t2i, 1), "R@5": recall(t2i, 5), "R@10": recall(t2i, 10)],
                        "image_to_text": ["R@1": recall(i2t, 1), "R@5": recall(i2t, 5), "R@10": recall(i2t, 10)]]
        print(String(format: "%@（%d 张图，%d 条描述）文找图 R@1 %.2f%%  R@5 %.2f%%  R@10 %.2f%% ｜ 图找文 R@1 %.2f%%  R@5 %.2f%%  R@10 %.2f%%",
                     name, imgRows.count, textImage.count, recall(t2i, 1) * 100, recall(t2i, 5) * 100, recall(t2i, 10) * 100,
                     recall(i2t, 1) * 100, recall(i2t, 5) * 100, recall(i2t, 10) * 100))
    }
    try writeJSON(result, args[4])

// MARK: - 两个变体的向量差别
case "compare":
    guard args.count >= 5 else { print("用法见文件开头"); exit(2) }
    let dirA = URL(fileURLWithPath: args[2]), dirB = URL(fileURLWithPath: args[3])
    let fm = FileManager.default
    let hasImages = fm.fileExists(atPath: dirA.appendingPathComponent("image.f32").path) && fm.fileExists(atPath: dirB.appendingPathComponent("image.f32").path)
    let hasTexts = fm.fileExists(atPath: dirA.appendingPathComponent("text.f32").path) && fm.fileExists(atPath: dirB.appendingPathComponent("text.f32").path)
    let a = try Vectors.load(dirA, images: hasImages, texts: hasTexts), b = try Vectors.load(dirB, images: hasImages, texts: hasTexts)
    var result: [String: Any] = ["a": projectRelative(args[2]), "b": projectRelative(args[3])]
    func cosines(_ x: [Float], _ y: [Float], _ n: Int) -> [String: Any] {
        var c = [Float](repeating: 0, count: n)
        for i in 0..<n {
            var dot: Float = 0
            vDSP_dotpr(Array(x[(i * d)..<((i + 1) * d)]), 1, Array(y[(i * d)..<((i + 1) * d)]), 1, &dot, vDSP_Length(d))
            c[i] = dot
        }
        let s = c.sorted()
        let worst1 = s.prefix(max(1, n / 100))
        return ["count": n, "mean": Double(c.reduce(0, +)) / Double(n), "p01": Double(percentile(s, 0.01)),
                "mean_of_worst_1pct": Double(worst1.reduce(0, +)) / Double(worst1.count), "min": Double(s.first ?? 0)]
    }
    if hasImages {
        precondition(a.imageIDs == b.imageIDs, "两边图片顺序不同")
        result["image"] = cosines(a.images, b.images, a.imageIDs.count)
    }
    if hasTexts {
        precondition(a.textIDs == b.textIDs, "两边描述顺序不同")
        result["text"] = cosines(a.texts, b.texts, a.textIDs.count)
    }
    if hasImages && hasTexts {
        // 文找图排第一的图：两边各用自己的向量
        func top1(_ v: Vectors) -> [Int] {
            let n = v.imageIDs.count, m = v.textIDs.count
            var imgT = [Float](repeating: 0, count: d * n)
            for j in 0..<n { for k in 0..<d { imgT[k * n + j] = v.images[j * d + k] } }
            var best = [Int](repeating: 0, count: m)
            for s in stride(from: 0, to: m, by: 1000) {
                let mm = min(1000, m - s)
                let sims = matmul(Array(v.texts[(s * d)..<((s + mm) * d)]), imgT, m: mm, n: n, k: d)
                for i in 0..<mm {
                    var maxV: Float = 0; var idx: vDSP_Length = 0
                    sims.withUnsafeBufferPointer { p in vDSP_maxvi(p.baseAddress! + i * n, 1, &maxV, &idx, vDSP_Length(n)) }
                    best[s + i] = Int(idx)
                }
            }
            return best
        }
        let ta = top1(a), tb = top1(b)
        result["text_to_image_top1_unchanged"] = Double(zip(ta, tb).filter { $0 == $1 }.count) / Double(ta.count)
    }
    print(result)
    try writeJSON(result, args[4])

// MARK: - 速度
case "bench":
    guard args.count >= 8 else { print("用法见文件开头"); exit(2) }
    let imagesDir = URL(fileURLWithPath: args[2]), n = Int(args[3])!
    let imageURL = URL(fileURLWithPath: args[4]), textURL = URL(fileURLWithPath: args[5])
    let resources = URL(fileURLWithPath: args[6]), outPath = args[7]
    let config = MLModelConfiguration()
    config.computeUnits = computeUnits
    func timed<T>(_ f: () throws -> T) rethrows -> (T, Double) {
        let s = DispatchTime.now().uptimeNanoseconds
        let r = try f()
        return (r, Double(DispatchTime.now().uptimeNanoseconds - s) / 1e6)
    }
    // 1. 加载：本进程第一次、第二次（系统对编译过的模型有缓存，「第一次」不等于装好 App 后的第一次）
    let (imageModel, imageLoad1) = try timed { try MLModel(contentsOf: imageURL, configuration: config) }
    let (_, imageLoad2) = try timed { try MLModel(contentsOf: imageURL, configuration: config) }
    let (_, textLoad1) = try timed { try MLModel(contentsOf: textURL, configuration: config) }
    let (_, textLoad2) = try timed { try MLModel(contentsOf: textURL, configuration: config) }
    let clip = loadCLIP(image: imageURL, text: textURL, resources: resources)
    // 2. 读图（不计时）：和基线一样按 1,280 像素读进来
    let files = Array(try FileManager.default.contentsOfDirectory(atPath: imagesDir.path).filter { $0.hasSuffix(".jpg") }.sorted().prefix(n))
    final class Imgs: @unchecked Sendable {
        var v: [CGImage?]; let lock = NSLock()
        init(_ n: Int) { v = Array(repeating: nil, count: n) }
        func set(_ i: Int, _ x: CGImage?) { lock.lock(); v[i] = x; lock.unlock() }
    }
    let box = Imgs(files.count)
    DispatchQueue.concurrentPerform(iterations: files.count) { i in
        box.set(i, ImageAnalyzer.downsampledImage(at: imagesDir.appendingPathComponent(files[i]), maxPixel: ImageAnalyzer.analysisMaxPixel))
    }
    let images = box.v.compactMap { $0 }
    precondition(images.count == files.count, "有图读不出来")
    // 3. 图像编码，App 的做法（MLFeatureValue 裁剪缩放 + 预测），先热身
    _ = clip.benchmark(images: Array(images.prefix(64)), lanes: 4)
    var appPath: [String: Double] = [:]
    for lanes in [1, 4] {
        let (s, v) = clip.benchmark(images: images, lanes: lanes)
        precondition(v.allSatisfy { $0?.count == d }, "有图没算出向量")
        appPath["lanes\(lanes)_ms_per_image"] = s / Double(images.count) * 1000
        appPath["lanes\(lanes)_images_per_second"] = Double(images.count) / s
    }
    // 4. 只算模型：输入事先准备好（同样的裁剪缩放），4 个线程同时预测
    guard let imageIn = imageModel.modelDescription.inputDescriptionsByName.first(where: { $0.value.type == .image }),
          let constraint = imageIn.value.imageConstraint else { print("图像模型没有图片输入"); exit(1) }
    let opts: [MLFeatureValue.ImageOption: Any] = [.cropAndScale: VNImageCropAndScaleOption.centerCrop.rawValue]
    let inputs: [MLFeatureProvider] = images.map {
        try! MLDictionaryFeatureProvider(dictionary: [imageIn.key: try! MLFeatureValue(cgImage: $0, constraint: constraint, options: opts)])
    }
    final class Next: @unchecked Sendable {
        let lock = NSLock(); var i = 0
        func take(_ n: Int) -> Int? { lock.lock(); defer { lock.unlock() }; guard i < n else { return nil }; i += 1; return i - 1 }
    }
    func modelOnly(lanes: Int) -> Double {
        let next = Next(), group = DispatchGroup()
        let s = DispatchTime.now().uptimeNanoseconds
        for _ in 0..<lanes {
            group.enter()
            let th = Thread {
                while let i = next.take(inputs.count) { autoreleasepool { _ = try? imageModel.prediction(from: inputs[i]) } }
                group.leave()
            }
            th.qualityOfService = .userInitiated
            th.start()
        }
        group.wait()
        return Double(DispatchTime.now().uptimeNanoseconds - s) / 1e6 / Double(inputs.count)
    }
    _ = modelOnly(lanes: 4)
    let modelOnly4 = modelOnly(lanes: 4)
    let modelOnly1 = modelOnly(lanes: 1)
    // 5. 文本编码：COCO 里不同的描述各编码一次（App 的文本缓存命不中），一次一条
    let caps = try json(URL(fileURLWithPath: imagesDir.deletingLastPathComponent().appendingPathComponent("annotations/captions_val2017.json").path))
    var seen = Set<String>(), captions: [String] = []
    for a in caps["annotations"] as! [[String: Any]] {
        let t = (a["caption"] as! String).trimmingCharacters(in: .whitespacesAndNewlines)
        if seen.insert(t).inserted { captions.append(t) }
        if captions.count >= 520 { break }
    }
    for c in captions.prefix(20) { _ = clip.embed(text: c) }
    var textMs: [Double] = []
    for c in captions.dropFirst(20) {
        let (_, ms) = timed { clip.embed(text: c) }
        textMs.append(ms)
    }
    textMs.sort()
    let result: [String: Any] = [
        "image_model": projectRelative(imageURL.path), "text_model": projectRelative(textURL.path), "units": unitsName, "images": images.count,
        "image_model_bytes": fileBytes(imageURL), "text_model_bytes": fileBytes(textURL),
        "load_ms": ["image_first": imageLoad1, "image_second": imageLoad2, "text_first": textLoad1, "text_second": textLoad2],
        "image_app_path": appPath,
        "image_model_only_ms_per_image": ["lanes4": modelOnly4, "lanes1": modelOnly1],
        "text_ms_per_caption": ["median": textMs[textMs.count / 2], "mean": textMs.reduce(0, +) / Double(textMs.count),
                                "p90": textMs[Int(Double(textMs.count) * 0.9)], "count": textMs.count],
        "date": ISO8601DateFormatter().string(from: Date()),
    ]
    print(result)
    try writeJSON(result, outPath)

// MARK: - 只算图像模型的 A/B：几个模型在同一进程里交替量，排除时段不同带来的干扰
case "modelonly":
    // modelonly <val2017 目录> <张数> <轮数> <图像模型.mlmodelc>… [--units …]
    guard args.count >= 6 else { print("用法见文件开头"); exit(2) }
    let imagesDir = URL(fileURLWithPath: args[2]), n = Int(args[3])!, rounds = Int(args[4])!
    var modelArgs = Array(args[5...])
    for flag in ["--units", "--out"] {
        if let i = modelArgs.firstIndex(of: flag) { modelArgs.removeSubrange(i...min(i + 1, modelArgs.count - 1)) }
    }
    // 模型可以写成「路径@尺寸」：按这个边长准备输入（一个包带几种输入尺寸时，量非默认的那种）；
    // 「路径#函数名」（可以再接 @尺寸）：多函数的包里用哪个函数（MLModelConfiguration.functionName，macOS 15 / iOS 18 起）
    let specs: [(url: URL, size: Int?, function: String?)] = modelArgs.map { a0 in
        var a = a0
        var size: Int?
        if let at = a.lastIndex(of: "@"), let s = Int(a[a.index(after: at)...]) { size = s; a = String(a[..<at]) }
        var function: String?
        if let hash = a.lastIndex(of: "#") { function = String(a[a.index(after: hash)...]); a = String(a[..<hash]) }
        return (URL(fileURLWithPath: a), size, function)
    }
    let modelURLs = specs.map(\.url)
    let configs: [MLModelConfiguration] = specs.map { spec in
        let c = MLModelConfiguration()
        c.computeUnits = computeUnits
        if let f = spec.function {
            if #available(macOS 15.0, *) { c.functionName = f } else { print("多函数的包要 macOS 15"); exit(2) }
        }
        return c
    }
    let files = Array(try FileManager.default.contentsOfDirectory(atPath: imagesDir.path).filter { $0.hasSuffix(".jpg") }.sorted().prefix(n))
    let images = files.compactMap { ImageAnalyzer.downsampledImage(at: imagesDir.appendingPathComponent($0), maxPixel: 512) }
    let models = try zip(modelURLs, configs).map { try MLModel(contentsOf: $0, configuration: $1) }
    let opts: [MLFeatureValue.ImageOption: Any] = [.cropAndScale: VNImageCropAndScaleOption.centerCrop.rawValue]
    var inputSizes = [Int]()
    let inputs: [[MLFeatureProvider]] = zip(models, specs).map { m, spec in
        let (name, desc) = m.modelDescription.inputDescriptionsByName.first { $0.value.type == .image }!
        let c = desc.imageConstraint!
        inputSizes.append(spec.size ?? c.pixelsWide)
        return images.map { img in
            let v = spec.size.map { s in try! MLFeatureValue(cgImage: img, pixelsWide: s, pixelsHigh: s, pixelFormatType: c.pixelFormatType, options: opts) }
                ?? (try! MLFeatureValue(cgImage: img, constraint: c, options: opts))
            return try! MLDictionaryFeatureProvider(dictionary: [name: v])
        }
    }
    final class Next: @unchecked Sendable {
        let lock = NSLock(); var i = 0
        func take(_ n: Int) -> Int? { lock.lock(); defer { lock.unlock() }; guard i < n else { return nil }; i += 1; return i - 1 }
    }
    func run(_ m: MLModel, _ xs: [MLFeatureProvider], lanes: Int) -> Double {
        let next = Next(), group = DispatchGroup(), s = DispatchTime.now().uptimeNanoseconds
        for _ in 0..<lanes {
            group.enter()
            let th = Thread { while let i = next.take(xs.count) { autoreleasepool { _ = try? m.prediction(from: xs[i]) } }; group.leave() }
            th.qualityOfService = .userInitiated
            th.start()
        }
        group.wait()
        return Double(DispatchTime.now().uptimeNanoseconds - s) / 1e6 / Double(xs.count)
    }
    for (m, xs) in zip(models, inputs) { _ = run(m, Array(xs.prefix(50)), lanes: 4) }   // 热身
    var lanes4 = Array(repeating: [Double](), count: models.count), lanes1 = lanes4
    for r in 0..<rounds {
        let order = r % 2 == 0 ? Array(models.indices) : Array(models.indices.reversed())
        for k in order { lanes4[k].append(run(models[k], inputs[k], lanes: 4)) }
        for k in order { lanes1[k].append(run(models[k], Array(inputs[k].prefix(max(50, n / 4))), lanes: 1)) }
    }
    var result: [[String: Any]] = []
    for (k, u) in modelURLs.enumerated() {
        let s4 = lanes4[k].sorted(), s1 = lanes1[k].sorted()
        result.append(["model": projectRelative(u.path) + (specs[k].function.map { "#\($0)" } ?? "") + (specs[k].size.map { "@\($0)" } ?? ""),
                       "input_size": inputSizes[k],
                       "lanes4_ms": lanes4[k], "lanes1_ms": lanes1[k],
                       "lanes4_median_ms": s4[s4.count / 2], "lanes1_median_ms": s1[s1.count / 2]])
        print(String(format: "%@ @%ld  4 路每张中位数 %.3f ms，1 路 %.3f ms", u.path, inputSizes[k], s4[s4.count / 2], s1[s1.count / 2]))
    }
    // 加载时间：每轮按同样的顺序各新建一次 MLModel（系统缓存着编译好的模型，这是「再次打开 App」的情形）
    var loads = Array(repeating: [Double](), count: models.count)
    for r in 0..<rounds {
        let order = r % 2 == 0 ? Array(models.indices) : Array(models.indices.reversed())
        for k in order {
            let s = DispatchTime.now().uptimeNanoseconds
            _ = try MLModel(contentsOf: modelURLs[k], configuration: configs[k])
            loads[k].append(Double(DispatchTime.now().uptimeNanoseconds - s) / 1e6)
        }
    }
    for k in result.indices {
        let s = loads[k].sorted()
        result[k]["load_ms"] = loads[k]; result[k]["load_median_ms"] = s[s.count / 2]
        print(String(format: "%@  加载中位数 %.1f ms", modelURLs[k].path, s[s.count / 2]))
    }
    if let out = option("--out") {
        try writeJSON(["units": unitsName, "images": images.count, "rounds": rounds, "models": result,
                       "date": ISO8601DateFormatter().string(from: Date())], out)
    }

// MARK: - 只算文本模型的 A/B：几个文本模型在同一进程里交替量，一次一条（和 App 一样），连同加载时间
case "textonly":
    // textonly <captions_val2017.json> <条数> <轮数> <资源目录> <文本模型.mlmodelc>… [--units …] [--out 结果 JSON]
    guard args.count >= 7 else { print("用法见文件开头"); exit(2) }
    let capsURL = URL(fileURLWithPath: args[2]), n = Int(args[3])!, rounds = Int(args[4])!
    let resources = URL(fileURLWithPath: args[5])
    var modelArgs = Array(args[6...])
    for flag in ["--units", "--out"] {
        if let i = modelArgs.firstIndex(of: flag) { modelArgs.removeSubrange(i...min(i + 1, modelArgs.count - 1)) }
    }
    let modelURLs = modelArgs.map { URL(fileURLWithPath: $0) }
    guard let tok = CLIPTokenizer(vocabURL: resources.appendingPathComponent("clip-vocab.json"),
                                  mergesURL: resources.appendingPathComponent("clip-merges.txt")) else { print("词表加载失败"); exit(1) }
    // COCO 里不同的描述（App 的文本缓存命不中），分词事先做好，只量模型
    let caps = try json(capsURL)
    var seen = Set<String>(), captions: [String] = []
    for a in caps["annotations"] as! [[String: Any]] {
        let t = (a["caption"] as! String).trimmingCharacters(in: .whitespacesAndNewlines)
        if seen.insert(t).inserted { captions.append(t) }
        if captions.count >= n + 10 { break }
    }
    let ids = captions.map { tok.inputIDs(for: $0) }
    let config = MLModelConfiguration()
    config.computeUnits = computeUnits
    func inputs(for m: MLModel) -> [MLFeatureProvider] {
        let (name, desc) = m.modelDescription.inputDescriptionsByName.first { $0.value.type == .multiArray }!
        let shape = desc.multiArrayConstraint!.shape
        return ids.map { t in
            let a = try! MLMultiArray(shape: shape, dataType: .int32)
            a.withUnsafeMutableBufferPointer(ofType: Int32.self) { b, _ in
                for i in 0..<b.count { b[i] = 0 }
                for i in 0..<min(b.count, t.count) { b[i] = Int32(t[i]) }
            }
            return try! MLDictionaryFeatureProvider(dictionary: [name: MLFeatureValue(multiArray: a)])
        }
    }
    var loads = Array(repeating: [Double](), count: modelURLs.count), perCaption = loads
    for r in 0..<rounds {
        let order = r % 2 == 0 ? Array(modelURLs.indices) : Array(modelURLs.indices.reversed())
        for k in order {
            let s0 = DispatchTime.now().uptimeNanoseconds
            let m = try MLModel(contentsOf: modelURLs[k], configuration: config)
            loads[k].append(Double(DispatchTime.now().uptimeNanoseconds - s0) / 1e6)
            let xs = inputs(for: m)
            for x in xs.prefix(10) { _ = try m.prediction(from: x) }   // 热身
            var ms: [Double] = []
            for x in xs.dropFirst(10) {
                let s = DispatchTime.now().uptimeNanoseconds
                _ = try m.prediction(from: x)
                ms.append(Double(DispatchTime.now().uptimeNanoseconds - s) / 1e6)
            }
            ms.sort()
            perCaption[k].append(ms[ms.count / 2])
        }
    }
    var result: [[String: Any]] = []
    for (k, u) in modelURLs.enumerated() {
        let sl = loads[k].sorted(), sp = perCaption[k].sorted()
        result.append(["model": projectRelative(u.path), "load_ms": loads[k], "load_median_ms": sl[sl.count / 2],
                       "caption_median_ms_per_round": perCaption[k], "caption_ms_median": sp[sp.count / 2]])
        print(String(format: "%@  每条中位数 %.3f ms，加载中位数 %.1f ms", u.path, sp[sp.count / 2], sl[sl.count / 2]))
    }
    if let out = option("--out") {
        try writeJSON(["units": unitsName, "captions": n, "rounds": rounds, "models": result,
                       "date": ISO8601DateFormatter().string(from: Date())], out)
    }

default:
    print("未知子命令 \(args[1])，用法见文件开头")
    exit(2)
}
