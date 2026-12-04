import Foundation
import Testing
@testable import ImageSearch

/// 启动时 131 条通用描述的文本向量走缓存（PromptEmbeddingCache）：第二次启动从缓存读，结果和现算的完全一样；
/// 模型变了（核对的那一条对不上）就全部重算
@Suite("启动：通用描述向量的缓存")
struct PromptEmbeddingCacheTests {
    /// 按文字确定地生成单位向量；salt 不同相当于换了模型
    final class FakeTextEmbedder: TextEmbedder, @unchecked Sendable {
        let modelID: String
        let salt: UInt64
        private let lock = NSLock()
        private var count = 0
        var calls: Int { lock.withLock { count } }

        init(modelID: String = "fake-text", salt: UInt64 = 0) {
            self.modelID = modelID
            self.salt = salt
        }

        func embed(text: String) -> [Float]? {
            lock.withLock { count += 1 }
            var state: UInt64 = 0xcbf2_9ce4_8422_2325 ^ salt
            for byte in text.utf8 { state = (state ^ UInt64(byte)) &* 0x1000_0000_01b3 }
            var v = [Float](repeating: 0, count: 512)
            for i in v.indices {
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                v[i] = Float(Int64(bitPattern: state >> 11) % 2001 - 1000) / 1000
            }
            return MobileCLIP.normalized(v)
        }
    }

    private func temporaryURL() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("prompt-cache-\(UUID().uuidString).plist")
    }

    @Test("第二次启动从缓存读：只现算核对的一条，通用方向和现算的完全一样")
    func secondLaunchReadsCache() throws {
        let url = temporaryURL()
        defer { try? FileManager.default.removeItem(at: url) }
        let live = FakeTextEmbedder()
        let reference = try #require(SearchEngine.genericDirection(embedder: live))

        let firstEmbedder = FakeTextEmbedder()
        let first = PromptEmbeddingCache.genericDirection(for: firstEmbedder, url: url)
        #expect(!first.fromCache)
        #expect(first.prompts > 100)
        #expect(firstEmbedder.calls == first.prompts)
        #expect(first.direction == reference)

        let secondEmbedder = FakeTextEmbedder()
        let second = PromptEmbeddingCache.genericDirection(for: secondEmbedder, url: url)
        #expect(second.fromCache)
        #expect(secondEmbedder.calls == 1)
        #expect(second.direction == reference)
    }

    @Test("模型变了：核对对不上，丢掉缓存全部重算，并把新结果写回缓存")
    func changedModelRecomputes() throws {
        let url = temporaryURL()
        defer { try? FileManager.default.removeItem(at: url) }
        _ = PromptEmbeddingCache.genericDirection(for: FakeTextEmbedder(salt: 1), url: url)

        let changed = FakeTextEmbedder(salt: 2)
        let reference = try #require(SearchEngine.genericDirection(embedder: FakeTextEmbedder(salt: 2)))
        let result = PromptEmbeddingCache.genericDirection(for: changed, url: url)
        #expect(!result.fromCache)
        #expect(changed.calls == result.prompts)
        #expect(result.direction == reference)

        let again = FakeTextEmbedder(salt: 2)
        let third = PromptEmbeddingCache.genericDirection(for: again, url: url)
        #expect(third.fromCache)
        #expect(again.calls == 1)
        #expect(third.direction == reference)
    }

    @Test("缓存文件坏了：当作没有缓存，全部现算")
    func corruptCacheIsIgnored() throws {
        let url = temporaryURL()
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("not a plist".utf8).write(to: url)
        let embedder = FakeTextEmbedder()
        let result = PromptEmbeddingCache.genericDirection(for: embedder, url: url)
        #expect(!result.fromCache)
        #expect(result.direction == SearchEngine.genericDirection(embedder: FakeTextEmbedder()))
    }
}
