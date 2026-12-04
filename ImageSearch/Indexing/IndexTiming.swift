import Foundation
import Vision

/// 建索引时每张图要做的几步
enum IndexStep: Int, CaseIterable, Sendable {
    case load, thumbnail, preprocess, classify, faces, codes, embeddingWait, embedding, text, persist

    var name: String {
        switch self {
        case .load: String(localized: "读图")
        case .thumbnail: String(localized: "读小图")
        case .preprocess: String(localized: "预处理")
        case .classify: String(localized: "画面分类")
        case .faces: String(localized: "人脸")
        case .codes: String(localized: "二维码条码")
        case .embeddingWait: String(localized: "MobileCLIP 等锁")
        case .embedding: "MobileCLIP"
        case .text: String(localized: "文字识别")
        case .persist: String(localized: "写库")
        }
    }

    /// Vision 请求对应哪一步
    init(request: VNRequest) {
        switch request {
        case is VNClassifyImageRequest: self = .classify
        case is VNRecognizeTextRequest: self = .text
        case is VNDetectFaceRectanglesRequest: self = .faces
        default: self = .codes
        }
    }
}

/// 建索引分几轮做。默认（快速通道）：画面语义 → 画面标签、人脸和二维码 → 图中文字；
/// 评测模式里关掉快速通道时是原来的两步：识别画面（含 MobileCLIP）→ 图中文字
enum IndexPass: Sendable, Equatable {
    /// 快速通道（第 1 步）：只读小图、只算 MobileCLIP 向量。做完整个相册就能按画面搜
    case semantic
    /// 快速通道之后的第 2 步：画面分类、人脸、二维码条码（向量第 1 步已经算好）
    case visual
    /// 原来的第一步：画面分类、人脸、二维码条码、MobileCLIP，不做文字识别。做完整个相册就能按画面搜
    case content
    /// 最后一步：只做文字识别
    case text
    /// 原来的方式：一张图的全部识别一次做完
    case single

    var title: String {
        switch self {
        case .semantic: String(localized: "第 1 步：画面语义")
        case .visual: String(localized: "第 2 步：画面标签、人脸和二维码")
        case .content: String(localized: "第 1 步：识别画面")
        case .text: String(localized: "最后一步：识别图中文字")
        case .single: String(localized: "一步做完（原来的方式）")
        }
    }
}

/// 某一步平均每张图的耗时
struct StepTime: Sendable, Equatable {
    let step: IndexStep
    let milliseconds: Double
}

/// 一轮建索引的耗时统计。只留在内存里，给设置页看：用来在手机上量出各步骤实际花了多少时间
struct IndexPassStats: Sendable, Equatable {
    let pass: IndexPass
    let images: Int
    let seconds: Double
    /// false：这一轮中途停下了（相册有变化、开始重建、或者 App 被关掉）
    let finished: Bool
    /// 同时处理的图片数
    let concurrency: Int
    /// 这一轮做过的各步骤，单张图平均耗时
    let steps: [StepTime]
    /// 实际拿到的图（交给 Vision 之前）最长边的中位数和最大值，单位像素
    let medianLongSide: Int?
    let maxLongSide: Int?

    /// 「4,861 张 · 3 分 05 秒」
    var summary: String {
        let total = Int(seconds.rounded())
        let time = total >= 60 ? String(localized: "\(total / 60) 分 \(String(format: "%02d", total % 60)) 秒")
            : String(localized: "\(total) 秒")
        let text = String(localized: "\(images.formatted()) 张 · \(time)")
        return finished ? text : text + String(localized: "（中途停下）")
    }

    /// 每秒做完几张
    var imagesPerSecond: Double { seconds > 0 ? Double(images) / seconds : 0 }

    /// 平均每张、各步骤和图的尺寸
    var details: String {
        var lines: [String] = []
        if images > 0 {
            lines.append(String(localized: "平均每张 \(Int((seconds / Double(images) * 1000).rounded())) 毫秒（同时处理 \(concurrency) 张）"))
        }
        // 快速通道按这个速度推算一万张要多久（10 秒是目标）
        if pass == .semantic, images > 0, seconds > 0 {
            let perSecond = Int(imagesPerSecond.rounded())
            let tenThousand = Int((10_000 / imagesPerSecond).rounded())
            lines.append(String(localized: "每秒 \(perSecond) 张，照这个速度一万张约 \(tenThousand) 秒"))
        }
        if !steps.isEmpty {
            let parts = steps.map { "\($0.step.name) \(Int($0.milliseconds.rounded()))" }.joined(separator: " · ")
            lines.append(String(localized: "单张各步骤：\(parts) 毫秒"))
        }
        if let median = medianLongSide, let largest = maxLongSide {
            lines.append(String(localized: "拿到的图最长边：中位数 \(median) 像素，最大 \(largest) 像素"))
        }
        return lines.joined(separator: "\n")
    }
}

/// 收集建索引各步骤的耗时。分析在后台几个线程上同时进行，所以加锁
final class IndexTimer: @unchecked Sendable {
    static let shared = IndexTimer()

    private let lock = NSLock()
    private var totals: [IndexStep: Double] = [:]
    private var counts: [IndexStep: Int] = [:]
    private var longSides: [Int] = []

    func reset() {
        lock.lock()
        totals = [:]
        counts = [:]
        longSides = []
        lock.unlock()
    }

    func add(_ step: IndexStep, seconds: Double) {
        add(step, seconds: seconds, images: 1)
    }

    /// 一次做了好几张（例如一批写库）：平均到每张
    func add(_ step: IndexStep, seconds: Double, images: Int) {
        guard images > 0 else { return }
        lock.lock()
        totals[step, default: 0] += seconds
        counts[step, default: 0] += images
        lock.unlock()
    }

    /// 记下拿到的图的尺寸
    func addImage(width: Int, height: Int) {
        lock.lock()
        longSides.append(max(width, height))
        lock.unlock()
    }

    /// 计时一个同步的步骤
    func measure<T>(_ step: IndexStep, _ body: () throws -> T) rethrows -> T {
        let start = DispatchTime.now().uptimeNanoseconds
        defer { add(step, seconds: Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9) }
        return try body()
    }

    func stats(pass: IndexPass, images: Int, seconds: Double, finished: Bool, concurrency: Int) -> IndexPassStats {
        lock.lock()
        defer { lock.unlock() }
        let steps = IndexStep.allCases.compactMap { step -> StepTime? in
            guard let n = counts[step], n > 0 else { return nil }
            return StepTime(step: step, milliseconds: (totals[step] ?? 0) / Double(n) * 1000)
        }
        let sides = longSides.sorted()
        return IndexPassStats(pass: pass, images: images, seconds: seconds, finished: finished, concurrency: concurrency,
                              steps: steps, medianLongSide: sides.isEmpty ? nil : sides[sides.count / 2],
                              maxLongSide: sides.last)
    }
}
