import Foundation
import Observation
import SwiftUI
import Translation

/// 把一段中文或日文整句翻成英文。没有可用的翻译时返回 nil，检索退回逐词翻译
@MainActor
protocol QueryTranslating: AnyObject {
    func english(for text: String, from language: QueryLanguage) async -> String?
}

/// 中文、日文查询的整句翻译：用 iOS 自带的翻译（Translation 框架），在本机完成，不联网。
/// 前提是系统里已经下载好对应的翻译语言（「中文（简体）」或「日语」，以及「英语」）。没有下载时这里什么都不做：
/// 图搜不会弹出下载提示，也不会自己下载，检索照旧逐词翻译。两种语言分别判断，只下载了一种时只有那一种整句翻译
@Observable @MainActor
final class SystemTranslator: QueryTranslating {
    enum Status: Equatable {
        /// iOS 18 以前的系统，或者模拟器
        case unsupported
        /// 系统支持，但翻译语言还没有下载
        case notInstalled
        case ready
    }

    static let languages: [QueryLanguage] = [.chinese, .japanese]

    private(set) var statuses: [QueryLanguage: Status] = [:]
    /// 设置里的开关：关掉后一律逐词翻译
    var isEnabled = UserDefaults.standard.object(forKey: Keys.enabled) as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(isEnabled, forKey: Keys.enabled)
            if isEnabled != oldValue { onChange?() }
        }
    }
    /// 翻译变得可用或不可用时调用：让当前的查询重新搜一遍
    @ObservationIgnored var onChange: (() -> Void)?

    func status(for language: QueryLanguage) -> Status { statuses[language] ?? .unsupported }
    /// 这种语言的查询现在会不会整句翻译
    func isActive(for language: QueryLanguage) -> Bool { isEnabled && status(for: language) == .ready }
    /// 至少有一种语言可以整句翻译（设置里的开关这时才能用）
    var anyReady: Bool { Self.languages.contains { status(for: $0) == .ready } }

    private enum Keys { static let enabled = "useSystemTranslation" }
    private static let target = Locale.Language(identifier: "en")
    private static func source(_ language: QueryLanguage) -> Locale.Language {
        Locale.Language(identifier: language == .japanese ? "ja" : "zh-Hans")
    }
    /// 翻译迟迟不回来时不让检索一直等：这一次退回逐词翻译
    private static let timeout: Duration = .seconds(3)
    private static let cacheLimit = 300

    private struct Request {
        let text: String
        let reply: Reply
    }

    /// 一次请求的回信：翻译结果和超时谁先到用谁的，只回一次
    private final class Reply {
        private var continuation: CheckedContinuation<String?, Never>?
        init(_ continuation: CheckedContinuation<String?, Never>) { self.continuation = continuation }
        func resume(_ value: String?) {
            continuation?.resume(returning: value)
            continuation = nil
        }
    }

    /// 一种源语言的翻译会话：配置、请求队列
    private final class Lane {
        /// TranslationSession.Configuration；iOS 18 才有这个类型，所以按 Any 存
        var configuration: Any?
        var requests: AsyncStream<Request>.Continuation?
        var generation = 0
    }

    @ObservationIgnored private var cache: [String: String] = [:]
    @ObservationIgnored private var lanes: [QueryLanguage: Lane] = [.chinese: Lane(), .japanese: Lane()]

    /// 查一次系统里有没有装好中文 → 英语、日语 → 英语的翻译语言（只是查询，不会触发下载）。启动和回到前台时调用
    func refreshStatus() async {
        let old = statuses
        var new: [QueryLanguage: Status] = [:]
        for language in Self.languages {
            #if targetEnvironment(simulator)
            new[language] = .unsupported   // 模拟器里用不了系统翻译
            #else
            if #available(iOS 18.0, *) {
                let source = Self.source(language)
                switch await LanguageAvailability().status(from: source, to: Self.target) {
                case .installed: new[language] = .ready
                case .supported: new[language] = .notInstalled
                default: new[language] = .unsupported
                }
                if new[language] == .ready, lanes[language]?.configuration == nil {
                    lanes[language]?.configuration = TranslationSession.Configuration(source: source, target: Self.target)
                }
            } else {
                new[language] = .unsupported
            }
            #endif
        }
        statuses = new
        if new != old { onChange?() }
    }

    /// 交给视图的 translationTask。只有语言已经装好、开关开着时才不是 nil：
    /// 语言没装时去翻译，系统会弹出下载提示，图搜不做这件事
    @available(iOS 18.0, *)
    func configuration(for language: QueryLanguage) -> TranslationSession.Configuration? {
        isActive(for: language) ? lanes[language]?.configuration as? TranslationSession.Configuration : nil
    }

    /// 在视图的 translationTask 闭包里调用。翻译会话只在这个闭包里有效，所以在这里循环处理翻译请求，
    /// 直到视图消失或配置变了（那时这个任务被取消，循环结束）
    @available(iOS 18.0, *)
    func serve(_ session: TranslationSession, language: QueryLanguage) async {
        guard let lane = lanes[language] else { return }
        lane.generation += 1
        let generation = lane.generation
        let (stream, continuation) = AsyncStream.makeStream(of: Request.self)
        lane.requests = continuation
        onChange?()
        for await request in stream {
            let text = try? await session.translate(request.text).targetText
            request.reply.resume(text)
        }
        if generation == lane.generation { lane.requests = nil }
    }

    func english(for text: String, from language: QueryLanguage) async -> String? {
        guard isActive(for: language), let requests = lanes[language]?.requests else { return nil }
        let key = language.rawValue + "\u{1}" + text
        if let hit = cache[key] { return hit }
        let result: String? = await withCheckedContinuation { continuation in
            let reply = Reply(continuation)
            requests.yield(Request(text: text, reply: reply))
            Task { @MainActor in
                try? await Task.sleep(for: Self.timeout)
                reply.resume(nil)
            }
        }
        if let result {
            if cache.count >= Self.cacheLimit { cache.removeAll() }
            cache[key] = result
        }
        return result
    }
}

/// 挂在根视图上：系统翻译可用时，让 SystemTranslator 拿到翻译会话（中文、日文各一个）
struct SystemTranslationHost: ViewModifier {
    let translator: SystemTranslator

    func body(content: Content) -> some View {
        if #available(iOS 18.0, *) {
            content
                .translationTask(translator.configuration(for: .chinese)) { session in
                    await translator.serve(session, language: .chinese)
                }
                .translationTask(translator.configuration(for: .japanese)) { session in
                    await translator.serve(session, language: .japanese)
                }
        } else {
            content
        }
    }
}
