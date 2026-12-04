import Accelerate
import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import Vision

/// 图片 → 向量（建索引时用）
protocol ImageEmbedder: Sendable {
    /// 生成向量的模型；换了模型，旧向量就要重算
    var modelID: String { get }
    func embed(image: CGImage) -> [Float]?
}

/// 英文描述 → 向量（检索时用）
protocol TextEmbedder: Sendable {
    var modelID: String { get }
    func embed(text: String) -> [Float]?
}

/// Apple 的 MobileCLIP-S2（Core ML 格式）：把图片和英文描述编码到同一个 512 维空间，
/// 用余弦相似度衡量"画面像不像这段描述"。完全在本机运行，不联网。
///
/// 模型文件不在 App 里时（例如从 GitHub 克隆、没有放模型），`load()` 返回 nil，App 退回原来的检索方式。
/// 模型许可：Apple Machine Learning Research Model License，仅限非商业研究用途（见 ThirdPartyNotices.md）。
final class MobileCLIP: ImageEmbedder, TextEmbedder, @unchecked Sendable {
    /// App 用哪个模型只在这里定：包里的 <modelName>_image.mlmodelc、<modelName>_text.mlmodelc
    /// （Xcode 从 MLModels/ 里同名的 .mlpackage 编译出来）。向量记下的 modelID 默认就是它
    static let modelName = "mobileclip_s2"
    /// 设置页上显示的模型名，和 modelName 一起改
    static let displayName = "MobileCLIP-S2"
    /// 生成向量的模型。检索只拿 modelID 相同的向量比，所以换了模型，旧向量不会和新向量混在一起
    let modelID: String

    private let imageModel: MLModel
    private let textModel: MLModel
    private let tokenizer: CLIPTokenizer
    private let imageInput: String
    private let imageConstraint: MLImageConstraint
    private let imageOutput: String
    private let textInput: String
    private let textShape: [NSNumber]
    private let textOutput: String
    /// 图片最多同时算几张（默认 recommendedImageConcurrency）。Core ML 的同一个 MLModel 支持多线程同时预测；
    /// 设置里可以改，重开 App 生效
    private let imageGate: DispatchSemaphore
    /// 文本编码一次只跑一张（查询很少，且要保护 textCache）
    private let textGate = DispatchSemaphore(value: 1)
    private var textCache: [String: [Float]] = [:]
    /// 每次图片编码的（等门时间, 预测时间），单位秒。由 App 侧设置，用来区分「在排队」和「在算」
    static var timingObserver: (@Sendable (TimeInterval, TimeInterval) -> Void)?

    static let imageConcurrencyKey = "clipImageConcurrency"

    /// 默认同时算 4 张图：建索引第 1 步本来就同时处理 4 张图，原来 CLIP 一次只让算 1 张，另外几张要排队等它
    /// （11-13 手机上 CLIP 这一步连排队平均每张 21 毫秒，排队占了多少当时没有单独记）。
    /// Mac 上 1 → 4 张快 3.9 倍，6～12 张不再变快，16 张反而慢一点，结果和一张一张算的完全一样。
    /// 手机上同时算几张最快，用设置里的「测 MobileCLIP 同时算几张最快」量（ClipBenchmark）
    static let recommendedImageConcurrency = 4
    static let maxImageConcurrency = 8

    /// 设置里的并发数（1～8）；没设置过是 recommendedImageConcurrency
    static var defaultImageConcurrency: Int {
        let v = UserDefaults.standard.integer(forKey: imageConcurrencyKey)
        return v <= 0 ? recommendedImageConcurrency : min(maxImageConcurrency, v)
    }

    /// 从 App 包加载（Xcode 会把 .mlpackage 编译成 .mlmodelc 放进包里）
    static func load(bundle: Bundle = .main) -> MobileCLIP? { loadTimed(bundle: bundle).clip }

    /// 加载各部分用了多久（秒）。三样同时加载，total 是从开始到全部加载好
    struct LoadTimes: Sendable, Equatable {
        var imageModel: Double = 0
        var textModel: Double = 0
        var tokenizer: Double = 0
        var total: Double = 0
    }

    /// 图片模型、文本模型和分词表三样同时加载（原来一样接一样，Mac 上 0.18 秒 → 0.09 秒），并记下各自的耗时
    static func loadTimed(bundle: Bundle = .main) -> (clip: MobileCLIP?, times: LoadTimes) {
        guard let imageURL = bundle.url(forResource: "\(modelName)_image", withExtension: "mlmodelc"),
              let textURL = bundle.url(forResource: "\(modelName)_text", withExtension: "mlmodelc") else {
            return (nil, LoadTimes())
        }
        final class Parts: @unchecked Sendable {
            let lock = NSLock()
            var image: MLModel?
            var text: MLModel?
            var tokenizer: CLIPTokenizer?
            var times = LoadTimes()
        }
        let parts = Parts()
        let start = DispatchTime.now().uptimeNanoseconds
        DispatchQueue.concurrentPerform(iterations: 3) { job in
            let t = DispatchTime.now().uptimeNanoseconds
            let config = MLModelConfiguration()
            config.computeUnits = defaultComputeUnits
            switch job {
            case 0:
                let model = try? MLModel(contentsOf: imageURL, configuration: config)
                let s = Double(DispatchTime.now().uptimeNanoseconds - t) / 1e9
                parts.lock.withLock { parts.image = model; parts.times.imageModel = s }
            case 1:
                let model = try? MLModel(contentsOf: textURL, configuration: config)
                let s = Double(DispatchTime.now().uptimeNanoseconds - t) / 1e9
                parts.lock.withLock { parts.text = model; parts.times.textModel = s }
            default:
                let tokenizer = CLIPTokenizer(bundle: bundle)
                let s = Double(DispatchTime.now().uptimeNanoseconds - t) / 1e9
                parts.lock.withLock { parts.tokenizer = tokenizer; parts.times.tokenizer = s }
            }
        }
        var times = parts.times
        times.total = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
        guard let image = parts.image, let text = parts.text, let tokenizer = parts.tokenizer else { return (nil, times) }
        return (MobileCLIP(imageModel: image, textModel: text, tokenizer: tokenizer), times)
    }

    /// modelID：向量记下的模型名。默认是 App 用的 modelName；计时、评测别的模型时传它自己的名字
    convenience init?(imageModelURL: URL, textModelURL: URL, tokenizer: CLIPTokenizer,
                      modelID: String = MobileCLIP.modelName,
                      computeUnits: MLComputeUnits = MobileCLIP.defaultComputeUnits,
                      imageConcurrency: Int = MobileCLIP.defaultImageConcurrency) {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        guard let image = try? MLModel(contentsOf: imageModelURL, configuration: config),
              let text = try? MLModel(contentsOf: textModelURL, configuration: config) else { return nil }
        self.init(imageModel: image, textModel: text, tokenizer: tokenizer, modelID: modelID, imageConcurrency: imageConcurrency)
    }

    init?(imageModel image: MLModel, textModel text: MLModel, tokenizer: CLIPTokenizer,
          modelID: String = MobileCLIP.modelName,
          imageConcurrency: Int = MobileCLIP.defaultImageConcurrency) {
        guard let imageIn = image.modelDescription.inputDescriptionsByName.first(where: { $0.value.type == .image }),
              let constraint = imageIn.value.imageConstraint,
              let textIn = text.modelDescription.inputDescriptionsByName.first(where: { $0.value.type == .multiArray }),
              let imageOut = image.modelDescription.outputDescriptionsByName.first(where: { $0.value.type == .multiArray }),
              let textOut = text.modelDescription.outputDescriptionsByName.first(where: { $0.value.type == .multiArray })
        else { return nil }
        self.modelID = modelID
        imageModel = image
        textModel = text
        self.tokenizer = tokenizer
        imageInput = imageIn.key
        imageConstraint = constraint
        imageOutput = imageOut.key
        textInput = textIn.key
        textShape = textIn.value.multiArrayConstraint?.shape ?? [1, NSNumber(value: CLIPTokenizer.contextLength)]
        textOutput = textOut.key
        imageGate = DispatchSemaphore(value: max(1, imageConcurrency))
    }

    /// 图片输入的宽、高和像素格式（从模型描述里读，S2 是 256×256 BGRA）。建索引的快速通道照这个自己做输入
    var imageInputSpec: (width: Int, height: Int, pixelFormat: OSType) {
        (imageConstraint.pixelsWide, imageConstraint.pixelsHigh, imageConstraint.pixelFormatType)
    }

    /// 输入已经做好（尺寸和像素格式同 imageInputSpec，已经转正、中心裁剪、缩放）：直接预测。
    /// 不经过 imageGate：快速通道自己控制同时几路，一次卡住的预测也不会占着门让后面的图一直等
    func embed(pixelBuffer: CVPixelBuffer) -> [Float]? {
        guard let input = try? MLDictionaryFeatureProvider(dictionary: [imageInput: MLFeatureValue(pixelBuffer: pixelBuffer)])
        else { return nil }
        AnalysisActivity.begin(.clip)
        defer { AnalysisActivity.end(.clip) }
        return predict(input)
    }

    /// iOS 模拟器跑不了神经网络引擎，只用 CPU；真机和 Mac 交给系统挑（优先神经网络引擎）
    static var defaultComputeUnits: MLComputeUnits {
        #if targetEnvironment(simulator)
        return .cpuOnly
        #else
        return .all
        #endif
    }

    func embed(image: CGImage) -> [Float]? {
        guard let input = modelInput(for: image) else { return nil }
        let start = DispatchTime.now().uptimeNanoseconds
        AnalysisActivity.begin(.clipWaiting)
        imageGate.wait()
        AnalysisActivity.end(.clipWaiting)
        let waited = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
        defer { imageGate.signal() }
        let predictStart = DispatchTime.now().uptimeNanoseconds
        AnalysisActivity.begin(.clip)
        let vector = predict(input)
        AnalysisActivity.end(.clip)
        let predicted = Double(DispatchTime.now().uptimeNanoseconds - predictStart) / 1e9
        Self.timingObserver?(waited, predicted)
        return vector
    }

    /// 和官方示例一样：中心裁成正方形，再缩放到模型的输入尺寸（S2 是 256×256）
    private func modelInput(for image: CGImage) -> MLFeatureProvider? {
        let options: [MLFeatureValue.ImageOption: Any] = [.cropAndScale: VNImageCropAndScaleOption.centerCrop.rawValue]
        guard let value = try? MLFeatureValue(cgImage: image, constraint: imageConstraint, options: options) else { return nil }
        return try? MLDictionaryFeatureProvider(dictionary: [imageInput: value])
    }

    private func predict(_ input: MLFeatureProvider) -> [Float]? {
        guard let out = try? imageModel.prediction(from: input).featureValue(for: imageOutput)?.multiArrayValue else { return nil }
        return Self.normalized(Self.floats(out))
    }

    /// 测速用：不经过并发门，开 lanes 个线程同时算（每个线程轮流取下一张），返回用时和每张的向量（算不出来的是 nil）。
    /// 用独立的线程而不是 GCD 的并发循环：后者同时跑的线程数不超过 CPU 核数，测不出「同时 8 张」
    func benchmark(images: [CGImage], lanes: Int) -> (seconds: TimeInterval, vectors: [[Float]?]) {
        final class Results: @unchecked Sendable {
            private let lock = NSLock()
            private var next = 0
            private(set) var vectors: [[Float]?]
            init(_ n: Int) { vectors = Array(repeating: nil, count: n) }
            /// 取下一张要算的图的序号；都分完了返回 nil
            func take(_ n: Int) -> Int? { lock.lock(); defer { lock.unlock() }; guard next < n else { return nil }; next += 1; return next - 1 }
            func set(_ i: Int, _ v: [Float]?) { lock.lock(); vectors[i] = v; lock.unlock() }
        }
        let results = Results(images.count)
        let group = DispatchGroup()
        let start = DispatchTime.now().uptimeNanoseconds
        for _ in 0..<max(1, lanes) {
            group.enter()
            let thread = Thread { [self] in
                while let i = results.take(images.count) {
                    results.set(i, autoreleasepool { modelInput(for: images[i]).flatMap(predict) })
                }
                group.leave()
            }
            thread.qualityOfService = .userInitiated
            thread.start()
        }
        group.wait()
        return (Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9, results.vectors)
    }

    func embed(text: String) -> [Float]? {
        textGate.wait()
        defer { textGate.signal() }
        if let hit = textCache[text] { return hit }
        guard let array = try? MLMultiArray(shape: textShape, dataType: .int32) else { return nil }
        let ids = tokenizer.inputIDs(for: text)
        array.withUnsafeMutableBufferPointer(ofType: Int32.self) { buffer, _ in
            for i in 0..<min(buffer.count, ids.count) { buffer[i] = ids[i] }
        }
        guard let input = try? MLDictionaryFeatureProvider(dictionary: [textInput: MLFeatureValue(multiArray: array)]),
              let out = try? textModel.prediction(from: input).featureValue(for: textOutput)?.multiArrayValue else {
            return nil
        }
        let vector = Self.normalized(Self.floats(out))
        if textCache.count >= 256 { textCache.removeAll() }
        textCache[text] = vector
        return vector
    }

    // MARK: - 向量工具

    static func floats(_ a: MLMultiArray) -> [Float] {
        let n = a.count
        switch a.dataType {
        case .float32:
            return a.withUnsafeBufferPointer(ofType: Float.self) { Array($0.prefix(n)) }
        case .double:
            return a.withUnsafeBufferPointer(ofType: Double.self) { $0.prefix(n).map { Float($0) } }
        #if arch(arm64)
        case .float16:
            // S2 输出的就是半精度：整段一次转换（逐个取 NSNumber 每张要多花几十微秒），数值完全一样
            return a.withUnsafeBufferPointer(ofType: Float16.self) { $0.prefix(n).map { Float($0) } }
        #endif
        default:
            return (0..<n).map { a[$0].floatValue }
        }
    }

    /// 缩放成单位向量（之后两个向量的点积就是余弦相似度）
    static func normalized(_ v: [Float]) -> [Float] {
        var sumOfSquares: Float = 0
        vDSP_svesq(v, 1, &sumOfSquares, vDSP_Length(v.count))
        let norm = sumOfSquares.squareRoot()
        guard norm > 0 else { return v }
        return v.map { $0 / norm }
    }

    /// 两个单位向量的余弦相似度
    static func similarity(_ a: [Float], _ b: [Float]) -> Float {
        var result: Float = 0
        vDSP_dotpr(a, 1, b, 1, &result, vDSP_Length(min(a.count, b.count)))
        return result
    }
}
