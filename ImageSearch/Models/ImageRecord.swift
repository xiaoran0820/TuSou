import Foundation

/// 图片来源：系统相册 / App 内导入
enum ImageSourceKind: Int, Sendable, Codable {
    case photoLibrary = 0
    case imported = 1
}

/// Vision 识别出的一个标签及置信度
struct LabelScore: Sendable, Hashable, Codable {
    let id: String          // Vision 标签，如 "beach"
    let confidence: Float   // 0...1
}

/// 额外的识别标记（位掩码，存进数据库）
struct RecordFlags: OptionSet, Sendable, Hashable {
    let rawValue: Int
    static let hasQRCode      = RecordFlags(rawValue: 1 << 0)
    static let hasBarcode     = RecordFlags(rawValue: 1 << 1)
    static let analysisFailed = RecordFlags(rawValue: 1 << 2)
    /// 当前设备跑不了场景分类模型（iOS 模拟器的限制），只有文字等其它识别结果
    static let classifierUnavailable = RecordFlags(rawValue: 1 << 3)
    /// 以下三项表示这项识别"没跑成"，而不是"没检测到"：此时人脸数 0、没有二维码、没有文字都不可信
    static let faceDetectionFailed    = RecordFlags(rawValue: 1 << 4)
    static let barcodeDetectionFailed = RecordFlags(rawValue: 1 << 5)
    static let textRecognitionFailed  = RecordFlags(rawValue: 1 << 6)
    /// 文字识别排在建索引的第二步、还没做到这张图（不是没跑成）：此时图中文字是空的，做完后清掉这个标记。
    /// 它不算「索引不完整」：「重新扫描」不会因为它重做整张图，第二步会自动补上
    static let textRecognitionPending = RecordFlags(rawValue: 1 << 7)
    /// 只拿到了很小的预览图（最长边不到 200 像素，多半是原图只在 iCloud、本机还没有较大的版本）：
    /// 画面识别不准，也没做文字识别（这么小的图认不出字）。算「索引不完整」，「重新扫描」时会重新读图识别
    static let smallPreview = RecordFlags(rawValue: 1 << 8)
    /// 图中文字是自动判断语言识别的（认得日文，见 ImageAnalyzer.recognizeText）。
    /// 2026-11-20 之前只按中英文识别，那时的记录没有这个标记：载入时标成「文字待识别」，建索引第二步重新识别一遍文字
    static let textAutoLanguage = RecordFlags(rawValue: 1 << 9)
    /// 建索引的快速通道（第 1 步）只算了 MobileCLIP 向量：画面分类、人脸、二维码条码还没做（不是没跑成，也不是没检测到）。
    /// 此时标签是空的、人脸数是 0，都不可信；第 2 步做完后清掉这个标记。和「文字待识别」一样不算「索引不完整」
    static let visionPending = RecordFlags(rawValue: 1 << 10)
    /// 「画面识别待做」时还没做的那几项识别（用「没跑成」的标记来指代识别项，检索时据此判断用不用得到）
    static let visionPendingAnalyses: RecordFlags = [.classifierUnavailable, .faceDetectionFailed, .barcodeDetectionFailed]

    /// 有任何一项识别没跑成：这张图的索引不完整，「重新扫描」时会重试
    static let incompleteAnalysis: RecordFlags = [.classifierUnavailable, .textRecognitionFailed,
                                                  .faceDetectionFailed, .barcodeDetectionFailed, .smallPreview]

    /// 可能没跑成的识别项（按界面展示顺序）
    static let analysisItems: [RecordFlags] = [
        .classifierUnavailable, .textRecognitionFailed, .faceDetectionFailed, .barcodeDetectionFailed,
    ]

    /// 识别项在界面上的名字（跟着界面语言）
    static func analysisName(_ flag: RecordFlags) -> String {
        switch flag {
        case .classifierUnavailable: return String(localized: "画面识别")
        case .textRecognitionFailed: return String(localized: "文字识别")
        case .faceDetectionFailed: return String(localized: "人脸检测")
        case .barcodeDetectionFailed: return String(localized: "二维码/条形码识别")
        default: return ""
        }
    }

    /// 其中没跑成的识别项的名字
    var unavailableAnalysisNames: [String] {
        Self.analysisItems.filter { contains($0) }.map(Self.analysisName)
    }
}

/// 一张图片的索引数据（全部在本机由 Vision 分析得到，持久化在 SQLite 中）
struct ImageRecord: Sendable, Identifiable, Hashable {
    let id: String                     // ImageID：p:<相册 localIdentifier> / i:<导入文件名>
    var source: ImageSourceKind
    var sourceModificationDate: Date?  // 用于判断照片是否被编辑过、需要重建索引
    /// 按置信度降序。改了以后检索用的派生数据跟着重算
    var labels: [LabelScore] { didSet { rebuildDerived() } }
    /// 图中文字。建索引第二步会改它：派生的 ocrCompact / ocrLower 要跟着重算，
    /// 否则同一次运行里第二步认出的字要等重开 App（从数据库重新载入）才搜得到
    var ocrText: String { didSet { rebuildDerived() } }
    var faceCount: Int
    var flags: RecordFlags
    var pixelWidth: Int
    var pixelHeight: Int
    var analyzerVersion: Int
    var indexedAt: Date
    /// MobileCLIP 的图片向量（512 维单位向量）；没有模型或还没算时为 nil
    var clipEmbedding: [Float]?
    /// 生成上面向量的模型；换了模型就要重算
    var clipModel: String?

    // —— 以下为检索用的派生数据，加载时计算，不存库 ——
    private(set) var labelMap: [String: Float] = [:]
    private(set) var ocrCompact: String = ""   // 去空白、繁转简、小写（匹配中文）
    private(set) var ocrLower: String = ""     // 小写、繁转简（匹配英文单词）

    init(id: String, source: ImageSourceKind, sourceModificationDate: Date?, labels: [LabelScore],
         ocrText: String, faceCount: Int, flags: RecordFlags, pixelWidth: Int, pixelHeight: Int,
         analyzerVersion: Int, indexedAt: Date, clipEmbedding: [Float]? = nil, clipModel: String? = nil) {
        self.id = id
        self.source = source
        self.sourceModificationDate = sourceModificationDate
        self.labels = labels
        self.ocrText = ocrText
        self.faceCount = faceCount
        self.flags = flags
        self.pixelWidth = pixelWidth
        self.pixelHeight = pixelHeight
        self.analyzerVersion = analyzerVersion
        self.indexedAt = indexedAt
        self.clipEmbedding = clipEmbedding
        self.clipModel = clipModel
        rebuildDerived()
    }

    /// 是否已经有指定模型算出的向量
    func hasEmbedding(from model: String) -> Bool { clipModel == model && clipEmbedding != nil }

    mutating func rebuildDerived() {
        var map: [String: Float] = [:]
        for l in labels { map[l.id] = max(map[l.id] ?? 0, l.confidence) }
        labelMap = map
        let normalized = TextNormalizer.normalize(ocrText)
        ocrLower = normalized
        ocrCompact = normalized.filter { !$0.isWhitespace }
    }

    func confidence(of label: String) -> Float { labelMap[label] ?? 0 }

    static func == (lhs: ImageRecord, rhs: ImageRecord) -> Bool {
        lhs.id == rhs.id && lhs.indexedAt == rhs.indexedAt
    }
    func hash(into hasher: inout Hasher) { hasher.combine(id); hasher.combine(indexedAt) }
}

/// 不进索引、每次从 PhotoKit / 导入清单读取的元数据
struct ImageMeta: Sendable, Hashable {
    var creationDate: Date?
    var isFavorite = false
    var isScreenshot = false
    var isSelfie = false
    var isPanorama = false
    var isLivePhoto = false
    var isPortrait = false
    var fileName: String?      // 导入图片的原始文件名
}

/// 统一的图片 ID：相册照片用 "p:" 前缀，导入图片用 "i:" 前缀
enum ImageID {
    static func photo(_ localIdentifier: String) -> String { "p:" + localIdentifier }
    static func imported(_ fileName: String) -> String { "i:" + fileName }

    static func source(of id: String) -> ImageSourceKind {
        id.hasPrefix("i:") ? .imported : .photoLibrary
    }
    /// 去掉前缀后的原始标识（localIdentifier 或文件名）
    static func rawValue(of id: String) -> String { String(id.dropFirst(2)) }
}

/// 文本归一化：兼容字符归一（全角字母数字转半角、半角片假名转全角…）、繁体转简体、小写。
/// 图中文字和中文查询都这样处理，所以繁体招牌也能用简体搜到；日文查询的检索词在匹配图中文字前也这样处理。
/// 原来用的「全角转半角」会把片假名也转成半角（ラーメン → ﾗｰﾒﾝ），改用 NFKC：汉字、英文、数字的结果和原来一样
enum TextNormalizer {
    static func normalize(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        var t = text.precomposedStringWithCompatibilityMapping
        t = t.applyingTransform(StringTransform("Hant-Hans"), reverse: false) ?? t
        return t.lowercased()
    }

    /// 日文查询：不做繁转简（「東」「車」「時」转成「东」「车」「时」以后，日文分词和日文词典都认不出来）
    static func normalizeJapanese(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        return text.precomposedStringWithCompatibilityMapping.lowercased()
    }

    /// 含汉字或假名：按中日文处理（不按英文单词切分、图中文字按子串匹配）
    static func containsCJK(_ s: String) -> Bool {
        s.unicodeScalars.contains { isCJK($0) }
    }

    static func isCJK(_ u: Unicode.Scalar) -> Bool {
        JapaneseText.isHan(u) || JapaneseText.isKana(u)
    }
}
