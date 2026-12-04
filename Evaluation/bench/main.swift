// 建索引的计时基准（Mac）：用 App 自己的建索引代码（IndexingEngine、IndexStore、ImageAnalyzer、MobileCLIP），
// 把一个文件夹里的图片当成「导入的图片」建一遍索引，记下从开始扫描到「整个图库能按画面搜」和到「全部做完」各要多久。
//
// 用法：
//   bench engine <图片目录> <张数> <工作目录> <模型目录> [选项]
//       张数可以比图片多：图片按文件名排好后循环使用，每一份当成不同的图（COCO 5,000 张读两遍 = 一万张）。
//       工作目录里放图片的链接、导入清单和索引数据库，每次运行前清空。
//       选项：--until searchable|done（默认 done：等全部做完；searchable：能按画面搜以后就停）
//             --quick on|off（默认 on：快速通道；off：原来的「识别画面 → 识别图中文字」两步）
//             --lanes <N>（快速通道同时算几张，默认用 App 的默认值）
//             --json <文件>（把结果追加成一行 JSON）
//   bench startup <索引数据库> <模型目录> [--resources <目录>] [--parallel]
//       App 启动时各段要多久：读已有索引、加载 MobileCLIP 的图片模型 / 文字模型 / 词表（默认一样一样加载，
//       --parallel 三样同时加载）、131 条通用描述的文本编码、标签词典、中英对照表、近义词向量。
//       模型第一次加载要编译，之后系统有缓存：先跑一遍不算，再跑 3 遍取中位数。
//   bench reembed <索引数据库> <图片目录> <模型目录> [--resources <目录>] [--lanes N] [--path quick|old]
//       效果核对：按快速通道的做法（读小图 → 自己转正裁剪缩放 → MobileCLIP）重算这份索引里每张图的向量并写回
//       （--path old：按原来的做法，读最长边 1280 的图交给 MobileCLIP，用来看同一做法重算一遍差多少），
//       其余字段不动。图片按 COCO 的编号找文件（000000123456.jpg）。只给自己复制出来的那份数据库用，
//       拒绝改共用的 datasets/coco2017/index.sqlite。之后用 COCO 评测程序的 model 子命令测 R@1/5/10，和原来的向量比
//   bench verify <图片目录> <模型目录> [--count N] [--resources <目录>]
//       第 1 步的做法对这个模型成立吗：带方向的图直接算和先转正再算一样（余弦 > 0.999 算通过，退出码 0）；
//       另外报自己做输入和 MLFeatureValue 两种做法的余弦分布（和单元测试 quickVectorsMatchOldPath 查的一样，
//       换成任意模型、用真的照片），拿去和 S2 的比
//
// 量哪个模型（各个子命令都一样）：
//   默认在模型目录里找 App 用的那一对 <MobileCLIP.modelName>_image / _text；没有的话，目录里只有一对
//   <名字>_image / <名字>_text 就用那一对。
//   --model <名字>：找 <名字>_image / <名字>_text。
//   --image-model <路径>、--text-model <路径>：直接给模型的路径，名字随意（只给一个时，另一个按名字在模型目录里找）。
//   模型可以是编译好的 .mlmodelc，也可以是 .mlpackage / .mlmodel（先编译，不算进计时）。
//   向量记下的模型名：--model 给的名字，否则是图片模型的文件名去掉扩展名和结尾的 _image。
//
// 计时从调用 bootstrap（打开数据库、扫描、建索引）开始。模型在计时前加载好并预热（App 里模型和读索引同时进行，
// 启动各段的时间另外量）。「能按画面搜」= 第一轮做完（快速通道是第 1 步「画面语义」，原来的做法是第一步「识别画面」，
// 含 MobileCLIP）、所有图片的向量都写进了数据库和内存索引。

import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO

let args = CommandLine.arguments
guard args.count >= 2 else { print("用法见文件开头"); exit(2) }

func option(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}

@Sendable func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
/// 这台机器最近 1 分钟的平均负载（计时时机器忙不忙）
func loadavg() -> Double {
    var v = [Double](repeating: 0, count: 3)
    return getloadavg(&v, 3) > 0 ? v[0] : -1
}
@Sendable func seconds(since t: UInt64) -> Double { Double(now() - t) / 1e9 }

/// 要量的模型：名字（向量记下的模型名）和两个编译好的模型文件
struct ModelChoice {
    let id: String
    let image: URL
    let text: URL
    /// 原来给的路径（可能是 .mlpackage），打印用
    let imageSource: URL
    let textSource: URL
}

/// 按文件开头「量哪个模型」的规则找模型；.mlpackage / .mlmodel 先编译
func chooseModel(in models: URL) -> ModelChoice {
    let fm = FileManager.default
    func find(_ name: String, _ part: String) -> URL? {
        for ext in ["mlmodelc", "mlpackage", "mlmodel"] {
            let url = models.appendingPathComponent("\(name)_\(part).\(ext)")
            if fm.fileExists(atPath: url.path) { return url }
        }
        return nil
    }
    func baseName(_ url: URL) -> String {
        let base = url.deletingPathExtension().lastPathComponent
        return base.hasSuffix("_image") ? String(base.dropLast("_image".count)) : base
    }
    let imageOverride = option("--image-model").map { URL(fileURLWithPath: $0) }
    let textOverride = option("--text-model").map { URL(fileURLWithPath: $0) }
    let id: String
    if let name = option("--model") {
        id = name
    } else if let image = imageOverride {
        id = baseName(image)
    } else if find(MobileCLIP.modelName, "image") != nil {
        id = MobileCLIP.modelName
    } else {
        let names = Set(((try? fm.contentsOfDirectory(atPath: models.path)) ?? []).compactMap { file -> String? in
            let base = (file as NSString).deletingPathExtension
            return base.hasSuffix("_image") ? String(base.dropLast("_image".count)) : nil
        })
        guard names.count == 1, let only = names.first else {
            print("模型目录里没有 \(MobileCLIP.modelName)_image，<名字>_image 有 \(names.count) 种：用 --model <名字> 指定（\(models.path)）")
            exit(1)
        }
        id = only
    }
    guard let image = imageOverride ?? find(id, "image"), let text = textOverride ?? find(id, "text") else {
        print("找不到模型 \(id)_image / \(id)_text（\(models.path)）"); exit(1)
    }
    func compiled(_ url: URL) -> URL {
        guard ["mlpackage", "mlmodel"].contains(url.pathExtension.lowercased()) else { return url }
        do { return try MLModel.compileModel(at: url) } catch { print("编译模型失败：\(url.path)：\(error)"); exit(1) }
    }
    return ModelChoice(id: id, image: compiled(image), text: compiled(text), imageSource: image, textSource: text)
}

func loadCLIP(_ model: ModelChoice, resources: URL) -> MobileCLIP {
    guard let tok = CLIPTokenizer(vocabURL: resources.appendingPathComponent("clip-vocab.json"),
                                  mergesURL: resources.appendingPathComponent("clip-merges.txt")),
          let clip = MobileCLIP(imageModelURL: model.image, textModelURL: model.text, tokenizer: tok, modelID: model.id)
    else { print("模型或词表加载失败：\(model.imageSource.path)、\(model.textSource.path)"); exit(1) }
    return clip
}

/// 打印用：模型名、文件、输入尺寸和像素格式、第 1 步是自己做输入还是退回 MLFeatureValue
func describe(_ model: ModelChoice, _ clip: MobileCLIP) -> String {
    let spec = clip.imageInputSpec
    let format = spec.pixelFormat == kCVPixelFormatType_32BGRA ? "BGRA"
        : spec.pixelFormat == kCVPixelFormatType_32ARGB ? "ARGB" : String(format: "0x%08X", spec.pixelFormat)
    let own = QuickEncoder(clip).rendersInput ? "自己做输入" : "退回 MLFeatureValue(cgImage:)"
    return "模型 \(model.id)：\(model.imageSource.path) + \(model.textSource.lastPathComponent)；输入 \(spec.width)×\(spec.height) \(format)，第 1 步\(own)"
}

/// 把 count 张图（循环使用 images 里的文件）登记成导入的图片：建符号链接、写导入清单。时间越新的排越前
@MainActor
func prepareImports(images: [URL], count: Int, base: URL) throws {
    let fm = FileManager.default
    try? fm.removeItem(at: base)
    let dir = base.appendingPathComponent("Imported", isDirectory: true)
    try fm.createDirectory(at: dir, withIntermediateDirectories: true)
    var items: [ImportedImageStore.Item] = []
    items.reserveCapacity(count)
    let newest = Date(timeIntervalSince1970: 1_700_000_000)
    for i in 0..<count {
        let src = images[i % images.count]
        let name = String(format: "b%05d_", i) + src.lastPathComponent
        try fm.createSymbolicLink(at: dir.appendingPathComponent(name), withDestinationURL: src)
        items.append(ImportedImageStore.Item(fileName: name, originalName: name, importedAt: newest,
                                             creationDate: newest.addingTimeInterval(-Double(i)),
                                             pixelWidth: 0, pixelHeight: 0))
    }
    try JSONEncoder().encode(items).write(to: base.appendingPathComponent("imported.json"))
}

switch args[1] {

// MARK: - 端到端：扫描 → 各轮建索引
case "engine":
    guard args.count >= 6, let count = Int(args[3]) else { print("用法见文件开头"); exit(2) }
    let imagesDir = URL(fileURLWithPath: args[2])
    let work = URL(fileURLWithPath: args[4])
    let models = URL(fileURLWithPath: args[5])
    let resources = URL(fileURLWithPath: option("--resources") ?? "ImageSearch/Resources")
    let until = option("--until") ?? "done"
    let quick = (option("--quick") ?? "on") != "off"
    let lanes = option("--lanes").flatMap(Int.init)
    let images = try FileManager.default.contentsOfDirectory(atPath: imagesDir.path)
        .filter { $0.lowercased().hasSuffix(".jpg") || $0.lowercased().hasSuffix(".jpeg") || $0.lowercased().hasSuffix(".png") }
        .sorted().map { imagesDir.appendingPathComponent($0) }
    guard !images.isEmpty else { print("没有图片"); exit(1) }

    try prepareImports(images: images, count: count, base: work)
    let model = chooseModel(in: models)
    let clip = loadCLIP(model, resources: resources)
    print(describe(model, clip))
    // 预热：模型第一次预测要先装到神经网络引擎上（App 里加载模型时也一样，算在启动时间里）
    if let warm = ImageAnalyzer.downsampledImage(at: images[0], maxPixel: 512) {
        _ = clip.embed(image: warm)
        _ = QuickEncoder(clip).embed(warm, orientation: .up, timer: nil)
    }

    let tImports = now()
    let imports = ImportedImageStore(baseDirectory: work)
    let importsLoad = seconds(since: tImports)
    let dbURL = work.appendingPathComponent("index.sqlite")
    let engine = IndexingEngine(imports: imports, photos: PhotoLibraryService(),
                                openStore: { try IndexStore(url: dbURL) }, quickPass: quick, quickLanes: lanes ?? 0)
    engine.setEmbedder(clip)

    let t0 = now()
    await engine.bootstrap()
    var firstPassStart: Double?
    var searchable: Double?
    // 每 2 毫秒看一次：第一轮开始、第一轮做完（能按画面搜）
    while true {
        if firstPassStart == nil, engine.currentPass != nil { firstPassStart = seconds(since: t0) }
        if searchable == nil, !engine.lastPassStats.isEmpty {
            searchable = seconds(since: t0)
            if until == "searchable" { break }
        }
        if engine.phase == .done { break }
        try await Task.sleep(for: .milliseconds(2))
    }
    if until != "searchable" { await engine.waitUntilIdle() }
    let total = seconds(since: t0)

    let records = engine.records
    let withVector = records.values.filter { $0.clipEmbedding != nil && $0.clipModel == clip.modelID }.count
    let textPending = records.values.filter { $0.flags.contains(.textRecognitionPending) }.count
    let visionPending = records.values.filter { $0.flags.contains(.visionPending) }.count
    print(String(format: "图片 %d 张（%d 个文件循环使用）；读导入清单 %.2f 秒；快速通道 %@，同时 %d 张",
                 count, images.count, importsLoad, quick ? "开" : "关", engine.effectiveQuickLanes))
    print(String(format: "扫描到开始第一轮：%.2f 秒", firstPassStart ?? -1))
    print(String(format: "能按画面搜（第一轮做完）：%.2f 秒", searchable ?? -1))
    if until != "searchable" { print(String(format: "全部做完：%.2f 秒", total)) }
    print("内存索引 \(records.count) 条，有向量 \(withVector) 条，画面识别待做 \(visionPending) 条，文字待识别 \(textPending) 条")
    if engine.quickStallCount > 0 || engine.lastError != nil {
        print("卡住 \(engine.quickStallCount) 张；提示：\(engine.lastError ?? "")")
    }
    for s in engine.lastPassStats {
        print("· \(s.pass.title)：\(s.summary)\n  " + s.details.replacingOccurrences(of: "\n", with: "\n  "))
    }
    if let path = option("--json") {
        var row: [String: Any] = ["count": count, "files": images.count, "until": until,
                                  "first_pass_start_s": firstPassStart ?? -1, "searchable_s": searchable ?? -1,
                                  "records": records.count, "with_vector": withVector, "text_pending": textPending,
                                  "vision_pending": visionPending, "quick": quick, "lanes": engine.effectiveQuickLanes,
                                  "model": model.id, "own_input": QuickEncoder(clip).rendersInput,
                                  "stalls": engine.quickStallCount, "load_avg": loadavg(),
                                  "date": ISO8601DateFormatter().string(from: Date())]
        if until != "searchable" { row["done_s"] = total }
        row["passes"] = engine.lastPassStats.map { s -> [String: Any] in
            ["pass": s.pass.title, "images": s.images, "seconds": s.seconds, "concurrency": s.concurrency,
             "steps_ms": Dictionary(uniqueKeysWithValues: s.steps.map { ($0.step.name, $0.milliseconds) })]
        }
        let line = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
        let url = URL(fileURLWithPath: path)
        if let h = try? FileHandle(forWritingTo: url) {
            h.seekToEndOfFile(); h.write(line); h.write("\n".data(using: .utf8)!); try h.close()
        } else {
            try (line + "\n".data(using: .utf8)!).write(to: url)
        }
    }
    exit(0)

// MARK: - 启动各段
case "startup":
    guard args.count >= 4 else { print("用法见文件开头"); exit(2) }
    let db = URL(fileURLWithPath: args[2])
    let models = URL(fileURLWithPath: args[3])
    let resources = URL(fileURLWithPath: option("--resources") ?? "ImageSearch/Resources")
    let parallel = args.contains("--parallel")
    var row: [String: Any] = ["parallel": parallel]
    var t = now()
    let store = try IndexStore(url: db)
    let records = try await store.loadAll()
    row["index_load_s"] = seconds(since: t)
    row["records"] = records.count
    row["with_text"] = records.filter { !$0.ocrText.isEmpty }.count
    // 其中多少是图中文字的归一化（兼容字符、繁转简、小写）：载入每条记录时都要算一遍
    t = now()
    for r in records where !r.ocrText.isEmpty { _ = TextNormalizer.normalize(r.ocrText) }
    row["text_normalize_s"] = seconds(since: t)

    let config = MLModelConfiguration()
    config.computeUnits = MobileCLIP.defaultComputeUnits
    let model = chooseModel(in: models)
    let imageURL = model.image
    let textURL = model.text
    row["model"] = model.id
    final class Times: @unchecked Sendable { var image = 0.0, text = 0.0, tokenizer = 0.0 }
    let times = Times()
    t = now()
    let jobs: [@Sendable () -> Void] = [
        { let s = now(); _ = try? MLModel(contentsOf: imageURL, configuration: config); times.image = seconds(since: s) },
        { let s = now(); _ = try? MLModel(contentsOf: textURL, configuration: config); times.text = seconds(since: s) },
        { let s = now()
          _ = CLIPTokenizer(vocabURL: resources.appendingPathComponent("clip-vocab.json"),
                            mergesURL: resources.appendingPathComponent("clip-merges.txt"))
          times.tokenizer = seconds(since: s) },
    ]
    if parallel {
        DispatchQueue.concurrentPerform(iterations: jobs.count) { jobs[$0]() }
    } else {
        for job in jobs { job() }
    }
    row["models_total_s"] = seconds(since: t)
    row["image_model_s"] = times.image
    row["text_model_s"] = times.text
    row["tokenizer_s"] = times.tokenizer

    let clip = loadCLIP(model, resources: resources)
    t = now()
    let dictionary = try LabelDictionary(contentsOf: resources.appendingPathComponent("LabelDictionary.txt"))
    row["label_dictionary_s"] = seconds(since: t)
    t = now()
    let prompts = SearchEngine.genericPrompts(dictionary: dictionary)
    let liveDirection = SearchEngine.genericDirection(embedder: clip, dictionary: dictionary)
    row["generic_direction_s"] = seconds(since: t)
    row["generic_prompts"] = prompts.count
    // App 里的做法：每条描述的向量存进缓存文件。先写一遍缓存，再换一个新加载的模型（内存里的文本缓存是空的）从缓存读，
    // 量读缓存（含现算一条核对）要多久，并核对算出的通用方向和现算的一样
    let cacheURL = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("bench-prompt-cache-\(getpid()).plist")
    try? FileManager.default.removeItem(at: cacheURL)
    _ = PromptEmbeddingCache.genericDirection(for: clip, url: cacheURL, dictionary: dictionary)
    let fresh = loadCLIP(model, resources: resources)
    t = now()
    let cached = PromptEmbeddingCache.genericDirection(for: fresh, url: cacheURL, dictionary: dictionary)
    row["generic_from_cache_s"] = seconds(since: t)
    row["generic_from_cache"] = cached.fromCache
    if let a = liveDirection, let b = cached.direction {
        row["generic_cache_max_abs_diff"] = zip(a, b).map { abs($0 - $1) }.max() ?? -1
    }
    try? FileManager.default.removeItem(at: cacheURL)
    t = now()
    _ = clip.embed(text: "a photo of a dog playing on the beach at sunset")
    row["one_text_embedding_s"] = seconds(since: t)
    t = now()
    _ = try Glossary(contentsOf: resources.appendingPathComponent("cedict-glossary.tsv"))
    row["glossary_s"] = seconds(since: t)
    t = now()
    SemanticExpander.shared.warmUp()
    row["semantic_expander_s"] = seconds(since: t)
    row["load_avg"] = loadavg()
    for (k, v) in row.sorted(by: { $0.key < $1.key }) { print("\(k): \(v)") }
    if let path = option("--json") {
        let line = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
        let url = URL(fileURLWithPath: path)
        if let h = try? FileHandle(forWritingTo: url) {
            h.seekToEndOfFile(); h.write(line); h.write("\n".data(using: .utf8)!); try h.close()
        } else {
            try (line + "\n".data(using: .utf8)!).write(to: url)
        }
    }
    exit(0)

// MARK: - 效果核对：用快速通道的做法重算向量
case "reembed":
    guard args.count >= 5 else { print("用法见文件开头"); exit(2) }
    let db = URL(fileURLWithPath: args[2]).standardizedFileURL.resolvingSymlinksInPath()
    guard !db.path.hasSuffix("datasets/coco2017/index.sqlite") else {
        print("不改共用的 COCO 索引：先复制一份，再对复制出来的那份运行"); exit(2)
    }
    let imagesDir = URL(fileURLWithPath: args[3])
    let models = URL(fileURLWithPath: args[4])
    let resources = URL(fileURLWithPath: option("--resources") ?? "ImageSearch/Resources")
    let lanes = option("--lanes").flatMap(Int.init) ?? 6
    let oldPath = option("--path") == "old"
    let model = chooseModel(in: models)
    let clip = loadCLIP(model, resources: resources)
    print(describe(model, clip))
    let quick = QuickEncoder(clip)
    let store = try IndexStore(url: db)
    let records = try await store.loadAll()
    final class Vectors: @unchecked Sendable {
        let lock = NSLock()
        var byIndex: [Int: [Float]] = [:]
        var next = 0
        func take(_ n: Int) -> Int? { lock.withLock { guard next < n else { return nil }; next += 1; return next - 1 } }
    }
    let vectors = Vectors()
    let ids = records.map(\.id)
    let t = now()
    DispatchQueue.concurrentPerform(iterations: lanes) { _ in
        while let i = vectors.take(ids.count) {
            let name = Int(ids[i]).map { String(format: "%012d.jpg", $0) } ?? ids[i]
            let url = imagesDir.appendingPathComponent(name)
            let v = autoreleasepool { () -> [Float]? in
                if oldPath {
                    guard let image = ImageAnalyzer.downsampledImage(at: url, maxPixel: ImageAnalyzer.analysisMaxPixel) else { return nil }
                    return clip.embed(image: image)
                }
                guard let image = QuickEmbedding.fileThumbnail(at: url, minShortSide: quick.inputShortSide) else { return nil }
                return quick.embed(image, orientation: .up, timer: nil)
            }
            if let v { vectors.lock.withLock { vectors.byIndex[i] = v } }
        }
    }
    let elapsed = seconds(since: t)
    var updated: [ImageRecord] = []
    var diffs: [Float] = []
    for (i, r) in records.enumerated() {
        guard let v = vectors.byIndex[i] else { continue }
        if let old = r.clipEmbedding { diffs.append(MobileCLIP.similarity(old, v)) }
        var copy = r
        copy.clipEmbedding = v
        copy.clipModel = clip.modelID
        updated.append(copy)
    }
    try await store.upsert(updated)
    diffs.sort()
    print(String(format: "按%@做法重算 %d / %d 张，用时 %.1f 秒（同时 %d 张）", oldPath ? "原来的" : "快速通道的",
                 updated.count, records.count, elapsed, lanes))
    if !diffs.isEmpty {
        print(String(format: "和原来的向量的余弦相似度：最小 %.4f，5%% 分位 %.4f，中位数 %.4f",
                     diffs[0], diffs[diffs.count / 20], diffs[diffs.count / 2]))
    }
    exit(0)

// MARK: - 第 1 步的做法对这个模型成立吗
case "verify":
    // bench verify <图片目录> <模型目录> [--count N] [--resources <目录>]
    // 和单元测试 quickVectorsMatchOldPath 查的一样，只是换成任意模型、用真的照片：
    //   1. 方向：原样的像素 + 方向标记直接算，和 ImageIO 按方向转正以后再算，向量一样（余弦 > 0.999）
    //   2. 同一张图（最长边 1280）：自己做输入，和原来交给 MLFeatureValue(cgImage:) 中心裁剪缩放的，差多少
    //   3. 整条路：快速通道读小图 → 自己做输入，和原来读 1280 的图 → MLFeatureValue（就是 reembed 比的那个）
    guard args.count >= 4 else { print("用法：bench verify <图片目录> <模型目录> [--count N]"); exit(2) }
    let imagesDir = URL(fileURLWithPath: args[2])
    let models = URL(fileURLWithPath: args[3])
    let resources = URL(fileURLWithPath: option("--resources") ?? "ImageSearch/Resources")
    let count = option("--count").flatMap(Int.init) ?? 200
    let model = chooseModel(in: models)
    let clip = loadCLIP(model, resources: resources)
    print(describe(model, clip))
    let quick = QuickEncoder(clip)
    let files = try FileManager.default.contentsOfDirectory(atPath: imagesDir.path)
        .filter { $0.lowercased().hasSuffix(".jpg") }.sorted().prefix(count).map { imagesDir.appendingPathComponent($0) }
    /// 存成带方向标记的 TIFF（无损），再让 ImageIO 自己按方向转正读出来
    func imageIOUpright(_ raw: CGImage, orientation: CGImagePropertyOrientation) -> CGImage? {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, "public.tiff" as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dest, raw, [kCGImagePropertyOrientation: orientation.rawValue] as CFDictionary)
        guard CGImageDestinationFinalize(dest), let source = CGImageSourceCreateWithData(data, nil) else { return nil }
        let options = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                       kCGImageSourceCreateThumbnailWithTransform: true,
                       kCGImageSourceThumbnailMaxPixelSize: max(raw.width, raw.height)] as CFDictionary
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options)
    }
    let orientations: [CGImagePropertyOrientation] = [.right, .left, .down, .upMirrored, .rightMirrored,
                                                       .leftMirrored, .downMirrored]
    var orientationSims: [Float] = []
    var sameImageSims: [Float] = []
    var pipelineSims: [(Float, String)] = []
    for (k, url) in files.enumerated() {
        autoreleasepool {
            guard let full = ImageAnalyzer.downsampledImage(at: url, maxPixel: ImageAnalyzer.analysisMaxPixel),
                  let old = clip.embed(image: full) else { return }
            if let mine = quick.embed(full, orientation: .up, timer: nil) {
                sameImageSims.append(MobileCLIP.similarity(old, mine))
            }
            if let small = QuickEmbedding.fileThumbnail(at: url, minShortSide: quick.inputShortSide),
               let v = quick.embed(small, orientation: .up, timer: nil) {
                pipelineSims.append((MobileCLIP.similarity(old, v), url.lastPathComponent))
            }
            // 方向：前 70 张，每张一种方向（7 种轮流）；用小图，和第 1 步拿到的图一样大
            if k < 70, let small = QuickEmbedding.fileThumbnail(at: url, minShortSide: quick.inputShortSide) {
                let o = orientations[k % orientations.count]
                if let upright = imageIOUpright(small, orientation: o),
                   let a = quick.embed(small, orientation: o, timer: nil),
                   let b = quick.embed(upright, orientation: .up, timer: nil) {
                    orientationSims.append(MobileCLIP.similarity(a, b))
                }
            }
        }
    }
    func summary(_ v: [Float]) -> String {
        guard !v.isEmpty else { return "（没有）" }
        let s = v.sorted()
        return String(format: "%d 张：最小 %.4f，5%% 分位 %.4f，中位数 %.4f", s.count, s[0], s[s.count / 20], s[s.count / 2])
    }
    print("1. 方向（直接算 vs ImageIO 转正后再算）：\(summary(orientationSims))")
    print("2. 同一张 1280 的图（自己做输入 vs MLFeatureValue）：\(summary(sameImageSims))")
    print("3. 整条路（读小图自己做输入 vs 读 1280 的图交给 MLFeatureValue）：\(summary(pipelineSims.map(\.0)))")
    if let worst = pipelineSims.min(by: { $0.0 < $1.0 }) { print(String(format: "   最低的一张：%@（%.4f）", worst.1, worst.0)) }
    // 只有方向这一项定通过与否：两种做法缩放图片的算法不同，真照片上 2、3 两项连 S2 自己也有低到 0.95 的
    // （单元测试里 0.97 的门槛是对合成图案定的），这两项只报分布，拿去和 S2 的比；效果要看 COCO 的 Recall
    let ok = !orientationSims.isEmpty && orientationSims.allSatisfy { $0 > 0.999 } && !sameImageSims.isEmpty
    print(ok ? "通过：方向全部 > 0.999（2、3 两项只报分布，和 S2 的比）" : "没通过：方向有 ≤ 0.999 的，或者一张都没算出来")
    exit(ok ? 0 : 1)

default:
    print("未知的子命令：\(args[1])")
    exit(2)
}
