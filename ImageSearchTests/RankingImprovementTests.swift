import Foundation
import Testing
@testable import ImageSearch

/// 按闭包返回向量的假 MobileCLIP 文字编码（通用描述有一百多条，没法一条条列出来）
struct ClosureTextEmbedder: TextEmbedder {
    let modelID = "fake-clip"
    let vector: @Sendable (String) -> [Float]?
    func embed(text: String) -> [Float]? { vector(text) }
}

@Suite("检索排序的两项改进（2026-11-20）")
struct RankingImprovementTests {
    private typealias F = Fixture

    private func record(_ id: String, labels: [String: Float] = [:], embedding: [Float]) -> ImageRecord {
        var r = F.record(id, labels: labels)
        r.clipEmbedding = embedding
        r.clipModel = "fake-clip"
        return r
    }

    private func dict(_ records: [ImageRecord]) -> [String: ImageRecord] {
        Dictionary(uniqueKeysWithValues: records.map { ($0.id, $0) })
    }

    private func engine(_ vectors: [String: [Float]], direction: [Float]?, correction: Float = SearchEngine.genericCorrection,
                        agreement: Float = SearchEngine.agreementWeight) -> SearchEngine {
        var o = SearchOptions.all
        o.genericCorrection = correction
        o.agreementWeight = agreement
        return SearchEngine(textEmbedder: FakeTextEmbedder(vectors: vectors), options: o, genericDirection: direction)
    }

    @Test("通用成分的方向：Vision 标签名每隔 10 个取一个拼成通用描述，向量取平均；一半以上编码不出来时不扣")
    func genericDirection() {
        let prompts = SearchEngine.genericPrompts(dictionary: .shared)
        #expect(prompts.count == (LabelDictionary.shared.allLabels.count + 9) / 10)
        #expect(prompts.allSatisfy { $0.hasPrefix("a photo of ") })
        #expect(SearchEngine.genericDirection(embedder: ClosureTextEmbedder { _ in [0.5, 0.25, 0] }) == [0.5, 0.25, 0])
        #expect(SearchEngine.genericDirection(embedder: ClosureTextEmbedder { _ in nil }) == nil)
        // 只有少数几条编码得出来：不够一半，不扣
        let few = Set(prompts.prefix(3))
        #expect(SearchEngine.genericDirection(embedder: ClosureTextEmbedder { few.contains($0) ? [1, 0, 0] : nil }) == nil)
    }

    // 「万金油」图 hub：和描述的原始相似度 0.35，比目标图 target 的 0.31 高，但它和通用方向更像（0.12 对 0）。
    // 两张图和通用方向的平均是 0.06：hub 扣掉 0.75 × 0.06 = 0.045，target 加回 0.045，变成 0.305 对 0.355
    private let query: [String: [Float]] = ["a photo of puppy": [1, 0, 0.5]]
    private let direction: [Float] = [0, 0, 1]
    private var hubAndTarget: [ImageRecord] {
        [record("hub", embedding: [0.29, 0, 0.12]), record("target", embedding: [0.31, 0, 0])]
    }

    @Test("扣掉通用成分：跟什么描述都有点像的图不再排到真正像的图前面；关掉就是原来的排序")
    func hubIsDemoted() {
        let records = hubAndTarget
        let on = engine(query, direction: direction)
            .rankBySimilarity(query: "puppy", ids: records.map(\.id), records: dict(records), now: F.now, calendar: F.calendar)
        #expect(on.hits.map(\.id) == ["target", "hub"])
        #expect(abs(on.hits[0].similarity - 0.355) < 0.0001)
        #expect(on.hits[0].reasons == ["相似度 0.355"])
        let off = engine(query, direction: direction, correction: 0)
            .rankBySimilarity(query: "puppy", ids: records.map(\.id), records: dict(records), now: F.now, calendar: F.calendar)
        #expect(off.hits.map(\.id) == ["hub", "target"])
        // 没算出通用方向（比如测试里的假模型）时也不扣
        let none = engine(query, direction: nil)
            .rankBySimilarity(query: "puppy", ids: records.map(\.id), records: dict(records), now: F.now, calendar: F.calendar)
        #expect(none.hits.map(\.id) == ["hub", "target"])
    }

    @Test("融合检索里也一样：扣过的相似度决定分数和排序")
    func hubIsDemotedInFusion() {
        let records = hubAndTarget
        let out = engine(query, direction: direction)
            .search(query: "puppy", ids: records.map(\.id), records: dict(records), metas: [:], now: F.now, calendar: F.calendar)
        #expect(out.hits.map(\.id) == ["target", "hub"])
        let off = engine(query, direction: direction, correction: 0)
            .search(query: "puppy", ids: records.map(\.id), records: dict(records), metas: [:], now: F.now, calendar: F.calendar)
        #expect(off.hits.map(\.id) == ["hub", "target"])
    }

    @Test("绝对门槛（至少 0.18）看原始相似度：扣过以后低于 0.18 的图照样算匹配；没过绝对门槛的图不当「最像的那张」")
    func absoluteFloorUsesRawSimilarity() {
        // a 原始相似度 0.19，但和通用方向很像（0.9 对平均 0.5），扣过以后只有 −0.11。
        // b 原始相似度 0，扣过以后反而是 0.3：它没过绝对门槛，不能拿它当「最像的那张」把 a 挤掉
        let records = [record("a", embedding: [0.19, 0, 0.9]), record("b", embedding: [0, 0, 0.1])]
        let out = engine(["a photo of puppy": [1, 0, 0]], direction: direction)
            .search(query: "puppy", ids: records.map(\.id), records: dict(records), metas: [:], now: F.now, calendar: F.calendar)
        #expect(out.hits.map(\.id) == ["a"])
        #expect(out.hits.first?.score == 0.5)   // 刚过线
    }

    @Test("单个词：画面标签和画面语义都认出来的图，排在只有画面语义认出来的前面；关掉就按相似度排")
    func agreementOrdersSingleWord() throws {
        let probe = SearchEngine(textEmbedder: FakeTextEmbedder())
        let plans = probe.plan(for: "狗", now: F.now, calendar: F.calendar)
        let label = try #require(plans.first?.orderedLabels.first?.label)
        let prompt = try #require(probe.semanticPrompt(for: plans, query: "狗"))
        // 两张图的画面语义分数都封顶（相似度 ≥ 0.30）；只有 labeled 有画面标签
        let records = [record("unlabeled", embedding: [0.33, 0, 0]), record("labeled", labels: [label: 0.9], embedding: [0.31, 0, 0])]
        let vectors = [prompt: [Float(1), 0, 0]]
        let on = engine(vectors, direction: nil)
            .search(query: "狗", ids: records.map(\.id), records: dict(records), metas: [:], now: F.now, calendar: F.calendar)
        #expect(on.hits.map(\.id) == ["labeled", "unlabeled"])
        #expect(on.hits.map(\.score) == [1, 1])          // 分数仍是最强的那一路
        #expect(abs(on.hits[0].support - 0.9) < 0.0001)  // 另一路（画面标签）的分数
        let off = engine(vectors, direction: nil, agreement: 0)
            .search(query: "狗", ids: records.map(\.id), records: dict(records), metas: [:], now: F.now, calendar: F.calendar)
        #expect(off.hits.map(\.id) == ["unlabeled", "labeled"])
    }

    @Test("多个词的查询不加印证分：描述句子时整句的画面语义比单个词的标签更可靠")
    func agreementSkipsMultiWordQueries() throws {
        let probe = SearchEngine(textEmbedder: FakeTextEmbedder())
        let plans = probe.plan(for: "红色的汽车", now: F.now, calendar: F.calendar)
        let car = try #require(plans.last?.orderedLabels.first?.label)
        let prompt = try #require(probe.semanticPrompt(for: plans, query: "红色的汽车"))
        let records = [record("redCar", embedding: [0.33, 0, 0]), record("labeledCar", labels: [car: 0.9], embedding: [0.31, 0, 0])]
        // 「汽车」有画面标签，多个词时要单独再比一次，所以也给它一个向量
        let word = try #require(plans.last?.promptWord)
        let out = engine([prompt: [1, 0, 0], "a photo of " + word: [1, 0, 0]], direction: nil)
            .search(query: "红色的汽车", ids: records.map(\.id), records: dict(records), metas: [:], now: F.now, calendar: F.calendar)
        #expect(out.hits.map(\.id) == ["redCar", "labeledCar"])
    }
}
