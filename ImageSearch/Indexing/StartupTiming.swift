import Darwin
import Foundation

/// 打开 App 到能搜，各段花了多久（秒）。只留在内存里，评测模式的设置页里显示，也写进「测快速通道」的结果。
/// 「从进程启动算起」的几项以系统记下的进程启动时刻为起点，包括系统拉起 App、界面第一次出现的时间
struct StartupTimes: Sendable, Equatable {
    /// 进程启动到开始加载（AppModel.start 被调用）
    var launchToStart: Double?
    /// 读已有索引：打开数据库、读出全部记录（和加载模型同时进行）
    var indexLoad: Double?
    var indexRecords = 0
    /// MobileCLIP 两个模型和分词表（三样同时加载）
    var modelLoad: MobileCLIP.LoadTimes?
    /// 131 条通用描述的文本向量（检索时扣掉向量里的通用成分要用）：从缓存读出并现算一条核对，或者全部现算
    var genericDirection: Double?
    var genericPrompts = 0
    var genericFromCache = false
    /// 查系统翻译的语言装没装（和上面几项同时进行，不挡着它们）
    var translatorStatus: Double?
    /// 后台读中英对照表、预热近义词扩展
    var glossary: Double?
    var semanticExpander: Double?
    /// 从进程启动算起：已有索引读好（按标签、文字能搜）、模型加载好（开始扫描相册、建索引）、能按画面搜
    var indexReadyAt: Double?
    var scanAllowedAt: Double?
    var semanticReadyAt: Double?

    /// 设置页和测速结果里的几行
    var lines: [String] {
        var out: [String] = []
        if let launch = launchToStart {
            out.append(String(localized: "进程启动到开始加载：\(Self.ms(launch)) 毫秒"))
        }
        if let index = indexLoad {
            out.append(String(localized: "读已有索引：\(Self.ms(index)) 毫秒（\(indexRecords.formatted()) 张）"))
        }
        if let m = modelLoad {
            out.append(String(localized: "加载 MobileCLIP（三样同时加载）：共 \(Self.ms(m.total)) 毫秒；图片模型 \(Self.ms(m.imageModel))、文本模型 \(Self.ms(m.textModel))、分词表 \(Self.ms(m.tokenizer)) 毫秒"))
        }
        if let generic = genericDirection {
            out.append(genericFromCache
                ? String(localized: "\(genericPrompts) 条通用描述的文本向量：\(Self.ms(generic)) 毫秒（从缓存读出，现算一条核对）")
                : String(localized: "\(genericPrompts) 条通用描述的文本向量：\(Self.ms(generic)) 毫秒（缓存里没有，全部现算）"))
        }
        if let translator = translatorStatus {
            out.append(String(localized: "查系统翻译语言：\(Self.ms(translator)) 毫秒（同时进行）"))
        }
        if let glossary, let semanticExpander {
            out.append(String(localized: "后台读词典：中英对照表 \(Self.ms(glossary)) 毫秒，近义词扩展 \(Self.ms(semanticExpander)) 毫秒"))
        }
        if let index = indexReadyAt, let scan = scanAllowedAt {
            var line = String(localized: "从进程启动算起：已有索引能搜 \(Self.sec(index)) 秒，开始建索引 \(Self.sec(scan)) 秒")
            if let semantic = semanticReadyAt {
                line += String(localized: "，能按画面搜 \(Self.sec(semantic)) 秒")
            }
            out.append(line)
        }
        return out
    }

    private static func ms(_ s: Double) -> Int { Int((s * 1000).rounded()) }
    private static func sec(_ s: Double) -> String { String(format: "%.2f", s) }

    /// 系统记下的本进程启动时刻（取不到时为 nil）
    static let processStart: Date? = {
        var info = kinfo_proc()
        var size = MemoryLayout<kinfo_proc>.stride
        var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()]
        guard sysctl(&mib, u_int(mib.count), &info, &size, nil, 0) == 0, size > 0 else { return nil }
        let t = info.kp_proc.p_un.__p_starttime
        return Date(timeIntervalSince1970: Double(t.tv_sec) + Double(t.tv_usec) / 1e6)
    }()

    /// 进程启动到现在多少秒
    static func sinceLaunch() -> Double? {
        processStart.map { Date().timeIntervalSince($0) }
    }
}

/// 启动时要算 131 条通用描述的文本向量（SearchEngine.genericDirection 用，扣掉描述向量里的通用成分），
/// Mac 上约 1 秒，手机上也是启动里最慢的一段。第一次算完把每条描述的向量存进 Caches，之后启动直接读出；
/// 每次启动现算其中第一条核对（顺带让文本模型热身，用户的第一次搜索不用再等），对不上（换了模型）就丢掉缓存全部重算。
/// 只缓存每条描述各自的向量，取平均这些步骤仍然由 SearchEngine 现算：那边改了描述或算法，也不会用到旧结果。
/// 缓存被系统清掉也没关系，下次启动重算一遍
final class PromptEmbeddingCache: TextEmbedder, @unchecked Sendable {
    let base: any TextEmbedder
    var modelID: String { base.modelID }

    private let url: URL
    private let lock = NSLock()
    private var stored: [String: [Float]]
    private var used: [String: [Float]] = [:]
    private var checked = false
    private var mismatched = false
    private(set) var hits = 0
    private(set) var misses = 0

    /// 核对时允许的最小余弦相似度：同一个模型、同一台设备算出的向量应当完全一样
    static let minimumAgreement: Float = 0.999

    init(base: any TextEmbedder, url: URL) {
        self.base = base
        self.url = url
        stored = Self.read(url)
    }

    /// Caches 里这个模型的缓存文件
    static func defaultURL(modelID: String) -> URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("TuSou", isDirectory: true)
            .appendingPathComponent("prompt-embeddings-\(modelID).plist")
    }

    /// 全部来自缓存（除了核对用的那一条）
    var servedFromCache: Bool { lock.withLock { misses == 0 && !mismatched && hits > 0 } }

    func embed(text: String) -> [Float]? {
        lock.lock()
        defer { lock.unlock() }
        if !checked {
            checked = true
            if let cached = stored[text] {
                guard let live = base.embed(text: text) else { return nil }
                if MobileCLIP.similarity(live, cached) < Self.minimumAgreement {
                    mismatched = true
                    stored = [:]
                }
                used[text] = live
                return live
            }
        }
        if let cached = stored[text] {
            hits += 1
            used[text] = cached
            return cached
        }
        guard let live = base.embed(text: text) else { return nil }
        misses += 1
        used[text] = live
        return live
    }

    /// 这次有现算的（或者缓存对不上）就把这次用到的描述向量写回缓存；写不成只是下次再算一遍
    func saveIfNeeded() {
        let snapshot: [String: [Float]]? = lock.withLock { (misses > 0 || mismatched) && !used.isEmpty ? used : nil }
        guard let snapshot else { return }
        let plist = snapshot.mapValues { v in v.withUnsafeBufferPointer { Data(buffer: $0) } }
        guard let data = try? PropertyListSerialization.data(fromPropertyList: plist, format: .binary, options: 0) else { return }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? data.write(to: url, options: .atomic)
    }

    private static func read(_ url: URL) -> [String: [Float]] {
        guard let data = try? Data(contentsOf: url),
              let plist = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Data] else { return [:] }
        return plist.compactMapValues { d in
            guard d.count % MemoryLayout<Float>.size == 0, !d.isEmpty else { return nil }
            var floats = [Float](repeating: 0, count: d.count / MemoryLayout<Float>.size)
            _ = floats.withUnsafeMutableBytes { d.copyBytes(to: $0) }
            return floats
        }
    }

    /// 用缓存算 SearchEngine 的通用方向，返回方向、用了几条描述、是否全部来自缓存
    static func genericDirection(for embedder: any TextEmbedder, url: URL? = nil,
                                 dictionary: LabelDictionary = .shared) -> (direction: [Float]?, prompts: Int, fromCache: Bool) {
        let cache = PromptEmbeddingCache(base: embedder, url: url ?? defaultURL(modelID: embedder.modelID))
        let direction = SearchEngine.genericDirection(embedder: cache, dictionary: dictionary)
        cache.saveIfNeeded()
        return (direction, cache.lock.withLock { cache.used.count }, cache.servedFromCache)
    }
}
