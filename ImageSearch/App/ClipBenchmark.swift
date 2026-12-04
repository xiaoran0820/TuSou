import CoreGraphics
import Foundation
import Observation

/// 测 MobileCLIP 在这台设备上同时算几张图最快（评测模式里的开发用工具，结果只显示在设置里，不保存）。
/// 取相册里最新的 60 张照片（只读本机数据，不联网），读成建索引时的大小（最长边 1280）；
/// 1、2、3、4、6、8 路各算两遍：先从少到多、再从多到少，抵消手机发热降频对后面几轮的影响
@Observable @MainActor
final class ClipBenchmark {
    struct Row: Identifiable, Sendable {
        let lanes: Int
        let imagesPerSecond: Double
        let speedup: Double
        /// 和一张一张算出的向量相比，最大差多少（1 − 余弦相似度）
        let maxDifference: Float
        /// 每遍平均有几张没算出来
        let failures: Int
        var id: Int { lanes }
    }

    static let lanesToTry = [1, 2, 3, 4, 6, 8]
    static let sampleSize = 60

    private(set) var isRunning = false
    private(set) var status: String?
    private(set) var rows: [Row] = []

    // MARK: 测快速通道（端到端）

    /// 「测快速通道」可选的张数
    static let quickPassCounts = [200, 500, 1_000, 2_000, 5_000, 10_000]
    static let minQuickPassImages = 50

    private(set) var quickPassRunning = false
    private(set) var quickPassStatus: String?
    /// 测完的结果（可以拷贝出去）
    private(set) var quickPassReport: String?

    func run(clip: MobileCLIP, photoIDs: [String]) async {
        guard !isRunning else { return }
        isRunning = true
        defer { isRunning = false }
        rows = []
        status = String(localized: "正在读取照片…")
        var images: [CGImage] = []
        for id in photoIDs.prefix(Self.sampleSize) {
            if let cg = await PhotoLibraryService.loadImage(localIdentifier: id, maxPixel: ImageAnalyzer.analysisMaxPixel)?.cgImage {
                images.append(cg)
            }
        }
        guard images.count >= 10 else {
            status = String(localized: "这台设备上能直接读到的照片不到 10 张，测不了")
            return
        }
        status = String(localized: "正在测：\(images.count) 张照片，每种路数算两遍，大约要半分钟到一分钟…")
        let lanesList = Self.lanesToTry
        let measured = await Task.detached(priority: .userInitiated) { [images] () -> [Row] in
            Self.measure(clip: clip, images: images, lanesList: lanesList)
        }.value
        rows = measured
        status = Self.summary(measured, imageCount: images.count)
    }

    nonisolated static func measure(clip: MobileCLIP, images: [CGImage], lanesList: [Int]) -> [Row] {
        _ = clip.benchmark(images: Array(images.prefix(10)), lanes: 1)   // 预热：第一次预测要加载到神经网络引擎上
        let reference = clip.benchmark(images: images, lanes: 1).vectors
        var seconds: [Int: Double] = [:], worst: [Int: Float] = [:], failed: [Int: Int] = [:]
        for lanes in lanesList + lanesList.reversed() {
            let (s, vectors) = clip.benchmark(images: images, lanes: lanes)
            seconds[lanes, default: 0] += s
            for (i, v) in vectors.enumerated() {
                guard let v, let r = reference[i] else { failed[lanes, default: 0] += 1; continue }
                worst[lanes] = max(worst[lanes] ?? 0, 1 - MobileCLIP.similarity(v, r))
            }
        }
        let count = Double(images.count * 2)
        let base = count / max(seconds[lanesList[0]] ?? 1, 0.000_001)
        return lanesList.map { lanes in
            let perSecond = count / max(seconds[lanes] ?? 1, 0.000_001)
            return Row(lanes: lanes, imagesPerSecond: perSecond, speedup: perSecond / base,
                       maxDifference: worst[lanes] ?? 0, failures: (failed[lanes] ?? 0) / 2)
        }
    }

    /// 端到端测建索引第 1 步（快速通道）：先照建索引的做法枚举整个相册（量出枚举本身要多久），
    /// 再取最新的 count 张，用一个临时的建索引引擎照第 1 步的做法跑一遍（读小图 → 预处理 → MobileCLIP → 写库），
    /// 写进临时数据库，做完第 1 步就停、删掉临时文件，不动真正的索引。只读本机数据，不联网（PhotoKit 不允许下载）
    func runQuickPass(clip: MobileCLIP, count: Int, lanes: Int, startup: StartupTimes) async {
        guard !quickPassRunning else { return }
        quickPassRunning = true
        defer { quickPassRunning = false }
        quickPassReport = nil
        quickPassStatus = String(localized: "正在枚举相册…")
        let library = PhotoLibraryService()
        let enumerationStart = DispatchTime.now().uptimeNanoseconds
        let all = await Task.detached(priority: .userInitiated) { library.fetchSnapshots() }.value
        let enumeration = Double(DispatchTime.now().uptimeNanoseconds - enumerationStart) / 1e9
        let newest = Array(all.prefix(count))
        guard newest.count >= Self.minQuickPassImages else {
            quickPassStatus = String(localized: "相册里的照片不到 \(Self.minQuickPassImages) 张，测不了")
            return
        }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("quick-pass-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let dbURL = directory.appendingPathComponent("index.sqlite")
        let engine = IndexingEngine(imports: ImportedImageStore(baseDirectory: directory),
                                    photos: FixedPhotoSource(newest),
                                    openStore: { try IndexStore(url: dbURL) },
                                    indexLimit: 0, quickPass: true, quickLanes: lanes)
        engine.setEmbedder(clip)
        quickPassStatus = String(localized: "正在测：最新 \(newest.count.formatted()) 张照片，第 1 步做完就停。测的时候别切出 App…")
        let thermalStart = ProcessInfo.processInfo.thermalState
        let start = DispatchTime.now().uptimeNanoseconds
        await engine.bootstrap()
        // 每 5 毫秒看一次：第 1 步做完（整个范围能按画面搜）就停
        while engine.lastPassStats.isEmpty, engine.phase != .done {
            try? await Task.sleep(for: .milliseconds(5))
        }
        let searchable = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
        await engine.stop()
        let thermalEnd = ProcessInfo.processInfo.thermalState
        let stats = engine.lastPassStats.first { $0.pass == .semantic }
        let withVector = engine.records.values.filter { $0.hasEmbedding(from: clip.modelID) }.count
        let result = QuickPassResult(libraryCount: all.count, enumeration: enumeration, images: newest.count,
                                     searchable: searchable, stats: stats, lanes: engine.effectiveQuickLanes,
                                     withVector: withVector, stalls: engine.quickStallCount,
                                     thermalStart: thermalStart, thermalEnd: thermalEnd)
        quickPassReport = Self.report(result, startup: startup)
        quickPassStatus = nil
    }

    struct QuickPassResult: Sendable {
        let libraryCount: Int
        let enumeration: Double
        let images: Int
        /// 从开始读索引、扫描算起，到第 1 步做完
        let searchable: Double
        let stats: IndexPassStats?
        let lanes: Int
        let withVector: Int
        let stalls: Int
        let thermalStart: ProcessInfo.ThermalState
        let thermalEnd: ProcessInfo.ThermalState
    }

    /// 测速结果（可以拷贝出去发给开发者）：设备型号和系统版本、枚举、第 1 步、推算一万张、启动各段
    nonisolated static func report(_ r: QuickPassResult, startup: StartupTimes) -> String {
        var lines: [String] = [String(localized: "图搜快速通道实测")]
        lines.append(String(localized: "设备：\(deviceModel) · \(ProcessInfo.processInfo.operatingSystemVersionString) · 温度：开始时\(thermalName(r.thermalStart))，结束时\(thermalName(r.thermalEnd))"))
        lines.append(String(localized: "枚举相册：共 \(r.libraryCount.formatted()) 张，用时 \(milliseconds(r.enumeration)) 毫秒"))
        lines.append(String(localized: "最新 \(r.images.formatted()) 张：从开始扫描到能按画面搜 \(String(format: "%.2f", r.searchable)) 秒（同时算 \(r.lanes) 张），算出向量 \(r.withVector.formatted()) 张，卡住 \(r.stalls) 张"))
        if let s = r.stats {
            lines.append(String(localized: "\(s.pass.title)：\(s.summary)"))
            lines.append(s.details)
            if s.imagesPerSecond > 0 {
                let pass = 10_000 / s.imagesPerSecond
                let enumeration = r.libraryCount > 0 ? r.enumeration * 10_000 / Double(r.libraryCount) : 0
                let overhead = max(0, r.searchable - s.seconds) * 10_000 / Double(max(r.images, 1))
                lines.append(String(localized: "推算一万张：第 1 步约 \(String(format: "%.1f", pass)) 秒，加上枚举相册约 \(String(format: "%.1f", enumeration)) 秒、扫描比对约 \(String(format: "%.1f", overhead)) 秒"))
            }
        }
        let startupLines = startup.lines
        if !startupLines.isEmpty {
            lines.append(String(localized: "这次打开 App："))
            lines.append(contentsOf: startupLines.map { "· " + $0 })
        }
        return lines.joined(separator: "\n")
    }

    private nonisolated static func milliseconds(_ s: Double) -> Int { Int((s * 1000).rounded()) }

    /// 设备型号（如 iPhone17,1；不是序列号）
    nonisolated static var deviceModel: String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { raw in
            String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }

    nonisolated static func thermalName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: String(localized: "正常")
        case .fair: String(localized: "偏热")
        case .serious: String(localized: "很热")
        case .critical: String(localized: "过热")
        @unknown default: String(localized: "未知")
        }
    }

    /// 一句话结论：最快是几路、几路就差不多到顶、各路结果是否一致
    nonisolated static func summary(_ rows: [Row], imageCount: Int) -> String {
        guard let best = rows.max(by: { $0.imagesPerSecond < $1.imagesPerSecond }) else { return "" }
        let enough = rows.first { $0.imagesPerSecond >= best.imagesPerSecond * 0.95 } ?? best
        let consistent = rows.allSatisfy { $0.maxDifference < 0.001 && $0.failures == 0 }
        let speedup = String(format: "%.1f", best.speedup)
        return String(localized: "用相册里最新的 \(imageCount) 张照片测：最快是同时算 \(best.lanes) 张，每秒 \(Int(best.imagesPerSecond.rounded())) 张，比一张一张算快 \(speedup) 倍；同时算 \(enough.lanes) 张就到了最快的 95%。")
            + (consistent ? String(localized: "各种路数算出的结果都和一张一张算的一致。")
                          : String(localized: "有的路数结果不一致或没算出来，见下面每一行。"))
    }
}

/// 测快速通道用：只给出事先取好的那几张照片，不监听相册变化
private final class FixedPhotoSource: PhotoSource, @unchecked Sendable {
    var onChange: (@Sendable () -> Void)?
    private let snapshots: [AssetSnapshot]
    init(_ snapshots: [AssetSnapshot]) { self.snapshots = snapshots }
    func startObserving() {}
    func fetchSnapshots() -> [AssetSnapshot] { snapshots }
}
