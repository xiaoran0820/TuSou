import CoreGraphics
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers
@testable import ImageSearch

/// 只记第一次给的值（多个线程同时用，加锁）
final class FirstValue: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Int?
    var value: Int? { lock.lock(); defer { lock.unlock() }; return stored }
    func set(_ v: Int) { lock.lock(); if stored == nil { stored = v }; lock.unlock() }
}

/// 快速通道卡住以后，记下「降到一路」之后每张图开始时同时在做的张数
final class LaneProbe: @unchecked Sendable {
    private let lock = NSLock()
    private var current = 0
    private var sawStall = false
    private var drained = false
    private var after: [Int] = []
    /// 卡住、并且当时在做的都做完了以后，每张图开始时同时在做的张数（含它自己）
    var countsAfterDegrade: [Int] { lock.lock(); defer { lock.unlock() }; return after }

    func enter() {
        lock.lock()
        if sawStall, current == 0 { drained = true }
        current += 1
        if drained { after.append(current) }
        lock.unlock()
    }

    func leave(stalled: Bool) {
        lock.lock()
        current -= 1
        if stalled { sawStall = true }
        lock.unlock()
    }
}

/// 记下同时在做的最多张数
final class PeakConcurrency: @unchecked Sendable {
    private let lock = NSLock()
    private var current = 0
    private var peak = 0
    var maximum: Int { lock.lock(); defer { lock.unlock() }; return peak }
    func enter() { lock.lock(); current += 1; peak = max(peak, current); lock.unlock() }
    func leave() { lock.lock(); current -= 1; lock.unlock() }
}

@MainActor
@Suite("建索引快速通道：先只算向量，再识别画面标签，最后识别文字", .serialized)
struct QuickPassIndexingTests {
    private func makeEngine(photos: FakePhotos, store: FakeStore, analyze: @escaping IndexingEngine.Analyzer,
                            imports: ImportedImageStore? = nil, quickPass: Bool = true, quickLanes: Int = 0,
                            quickTimeout: TimeInterval = 20) -> IndexingEngine {
        let imports = imports ?? ImportedImageStore(baseDirectory: FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true))
        return IndexingEngine(imports: imports, photos: photos, openStore: { store }, textInSecondPass: true,
                              analyze: analyze, indexLimit: 0, skipTextRecognition: false, textPipeline: false,
                              quickPass: quickPass, quickLanes: quickLanes, quickTimeout: quickTimeout)
    }

    /// 假分析：快速通道只算向量（[1, 0]），第 2 步补画面标签，最后补文字；补算向量的写 [0, 1]。
    /// 第 2 步开始时，数一数数据库里已经有向量的记录（store 给了才数）
    private func analyzer(_ log: CallLog, store: FakeStore? = nil, embeddedWhenVisualStarts: FirstValue? = nil)
        -> IndexingEngine.Analyzer {
        { item, context in
            if Task.isCancelled { return nil }
            switch item {
            case .photo(let id, _, let modified):
                log.add("content:\(id)", deferText: context.deferText)
                var r = Fixture.record(id, labels: ["dog": 0.9], flags: context.deferText ? .textRecognitionPending : [],
                                       modified: modified)
                if let embedder = context.embedder { r.clipEmbedding = [1, 0]; r.clipModel = embedder.modelID }
                return r
            case .imported(let id, _):
                return Fixture.record(id)
            case .quick(let id, _, let modified):
                log.add("quick:\(id)")
                var r = Fixture.record(id, flags: [.visionPending, .textRecognitionPending], modified: modified)
                if let quick = context.quick { r.clipEmbedding = [1, 0]; r.clipModel = quick.modelID }
                return r
            case .embedding(var record, _):
                // 快速通道里补算向量时 context.quick 不为空
                log.add(context.quick != nil ? "embed-quick:\(record.id)" : "embed-old:\(record.id)")
                record.clipEmbedding = [0, 1]
                record.clipModel = context.embedder?.modelID
                return record
            case .visual(var record, _):
                if let store, let embeddedWhenVisualStarts {
                    embeddedWhenVisualStarts.set(await store.rows.values.filter { $0.clipEmbedding != nil }.count)
                }
                log.add("visual:\(record.id)")
                record.flags.remove(.visionPending)
                record.labels = [LabelScore(id: "dog", confidence: 0.9)]
                return record
            case .text(var record, _), .textInMemory(var record, _):
                log.add("text:\(record.id)")
                record.ocrText = "text-\(record.id)"
                record.flags.remove(.textRecognitionPending)
                record.flags.insert(.textAutoLanguage)
                return record
            }
        }
    }

    @Test("快速通道：等模型加载好才开始扫描；第 1 步（只算向量）全部写进数据库以后才开始第 2 步（画面标签），第 2 步做完才识别文字；三步的耗时都记下")
    func semanticPassFinishesFirst() async {
        let log = CallLog()
        let store = FakeStore()
        let embedded = FirstValue()
        let engine = makeEngine(photos: FakePhotos(count: 30), store: store,
                                analyze: analyzer(log, store: store, embeddedWhenVisualStarts: embedded))
        engine.holdScansUntilEmbedder()
        await engine.bootstrap()
        await engine.waitUntilIdle()
        // 模型还没好：不开始扫描（否则新装时第一次扫描会走原来的两步）
        #expect(log.calls.isEmpty)
        engine.setEmbedder(FakeImageEmbedder())
        await engine.waitUntilIdle()

        let calls = log.calls
        #expect(calls.filter { $0.hasPrefix("quick:") }.count == 30)
        #expect(calls.filter { $0.hasPrefix("visual:") }.count == 30)
        #expect(calls.filter { $0.hasPrefix("text:") }.count == 30)
        #expect(!calls.contains { $0.hasPrefix("content:") })
        let lastQuick = calls.lastIndex { $0.hasPrefix("quick:") } ?? .max
        let firstVisual = calls.firstIndex { $0.hasPrefix("visual:") } ?? -1
        let lastVisual = calls.lastIndex { $0.hasPrefix("visual:") } ?? .max
        let firstText = calls.firstIndex { $0.hasPrefix("text:") } ?? -1
        #expect(lastQuick < firstVisual)
        #expect(lastVisual < firstText)
        // 第 2 步开始时，30 张都已经带着向量写进了数据库（这时整个图库已经能按画面搜）
        #expect(embedded.value == 30)
        #expect(engine.lastPassStats.map(\.pass) == [.semantic, .visual, .text])
        #expect(engine.lastPassStats.allSatisfy { $0.images == 30 && $0.finished })
        #expect(engine.lastPassStats.map(\.concurrency) == [IndexingEngine.defaultQuickLanes, 4, 2])
        #expect(engine.visionPendingCount == 0)
        #expect(engine.textPendingCount == 0)
        #expect(engine.embeddedCount == 30)
        let rows = await store.rows
        #expect(rows.count == 30)
        #expect(rows.values.allSatisfy {
            $0.flags.isDisjoint(with: [.visionPending, .textRecognitionPending]) && $0.clipEmbedding == [1, 0]
                && $0.labels.first?.id == "dog" && $0.ocrText == "text-\($0.id)"
        })
    }

    @Test("评测模式里关掉快速通道：回到原来的两步（识别画面含向量 → 识别文字），不出现画面识别待做")
    func switchedOffUsesOldTwoPasses() async {
        let log = CallLog()
        let store = FakeStore()
        let engine = makeEngine(photos: FakePhotos(count: 25), store: store, analyze: analyzer(log), quickPass: false)
        engine.holdScansUntilEmbedder()
        await engine.bootstrap()
        engine.setEmbedder(FakeImageEmbedder())
        await engine.waitUntilIdle()
        #expect(!log.calls.contains { $0.hasPrefix("quick:") || $0.hasPrefix("visual:") })
        #expect(log.calls.filter { $0.hasPrefix("content:") }.count == 25)
        #expect(engine.lastPassStats.map(\.pass) == [.content, .text])
        #expect(engine.embeddedCount == 25)
        #expect(await store.rows.values.allSatisfy { !$0.flags.contains(.visionPending) })
    }

    @Test("重开 App：上次第 1 步做完的不再算向量，从第 2 步接着做；还没有记录的先走第 1 步")
    func resumesAfterReopen() async {
        let log = CallLog()
        let store = FakeStore()
        // 上次关掉时：p:0～p:2 第 1 步做完了（有向量，画面识别和文字待做）；p:3、p:4 还没轮到
        try? await store.upsert((0..<3).map { i -> ImageRecord in
            var r = Fixture.record("p:\(i)", flags: [.visionPending, .textRecognitionPending])
            r.clipEmbedding = [1, 0]
            r.clipModel = FakeImageEmbedder().modelID
            return r
        })
        let engine = makeEngine(photos: FakePhotos(count: 5), store: store, analyze: analyzer(log))
        engine.holdScansUntilEmbedder()
        await engine.bootstrap()
        // 载入时就如实报告：3 张画面识别还没做
        #expect(engine.records.values.filter { $0.flags.contains(.visionPending) }.count == 3)
        engine.setEmbedder(FakeImageEmbedder())
        await engine.waitUntilIdle()
        let calls = log.calls
        #expect(Set(calls.filter { $0.hasPrefix("quick:") }) == ["quick:p:3", "quick:p:4"])
        #expect(!calls.contains { $0.hasPrefix("embed-") || $0.hasPrefix("content:") })
        #expect(Set(calls.filter { $0.hasPrefix("visual:") }).count == 5)
        #expect(Set(calls.filter { $0.hasPrefix("text:") }).count == 5)
        let rows = await store.rows
        #expect(rows.count == 5)
        #expect(rows.values.allSatisfy {
            $0.flags.isDisjoint(with: [.visionPending, .textRecognitionPending]) && $0.clipEmbedding == [1, 0]
        })
    }

    @Test("重开时模型没能加载：没做完的画面识别和文字照样做完（新图片走原来的两步）")
    func resumesWithoutModel() async {
        let log = CallLog()
        let store = FakeStore()
        try? await store.upsert([Fixture.record("p:0", flags: [.visionPending, .textRecognitionPending])])
        let engine = makeEngine(photos: FakePhotos(count: 2), store: store, analyze: analyzer(log))
        engine.holdScansUntilEmbedder()
        await engine.bootstrap()
        engine.setEmbedder(nil)
        await engine.waitUntilIdle()
        let calls = log.calls
        #expect(calls.contains("visual:p:0"))
        #expect(calls.contains("content:p:1"))
        #expect(!calls.contains { $0.hasPrefix("quick:") })
        #expect(Set(calls.filter { $0.hasPrefix("text:") }) == ["text:p:0", "text:p:1"])
        #expect(await store.rows.values.allSatisfy { $0.flags.isDisjoint(with: [.visionPending, .textRecognitionPending]) })
    }

    @Test("旧索引升级：原来建好的记录照旧能用，不重做画面和文字识别；没有向量的只补算向量（也走快速通道）；还在等文字的只做文字")
    func upgradesOldIndex() async {
        let log = CallLog()
        let store = FakeStore()
        var done = Fixture.record("p:0", labels: ["cat": 0.8], ocr: "旧文字")
        done.flags.insert(.textAutoLanguage)
        done.clipEmbedding = [0.6, 0.8]
        done.clipModel = FakeImageEmbedder().modelID
        var noVector = Fixture.record("p:1", labels: ["cat": 0.8], ocr: "旧文字")
        noVector.flags.insert(.textAutoLanguage)
        var textPending = Fixture.record("p:2", labels: ["cat": 0.8], flags: .textRecognitionPending)
        textPending.clipEmbedding = [0.6, 0.8]
        textPending.clipModel = FakeImageEmbedder().modelID
        try? await store.upsert([done, noVector, textPending])
        let engine = makeEngine(photos: FakePhotos(count: 3), store: store, analyze: analyzer(log))
        engine.holdScansUntilEmbedder()
        await engine.bootstrap()
        engine.setEmbedder(FakeImageEmbedder())
        await engine.waitUntilIdle()
        #expect(Set(log.calls) == ["embed-quick:p:1", "text:p:2"])
        let rows = await store.rows
        #expect(rows["p:0"]?.clipEmbedding == [0.6, 0.8] && rows["p:0"]?.ocrText == "旧文字")
        #expect(rows["p:1"]?.clipEmbedding == [0, 1] && rows["p:1"]?.labels.first?.id == "cat" && rows["p:1"]?.ocrText == "旧文字")
        #expect(rows["p:2"]?.ocrText == "text-p:2" && rows["p:2"]?.labels.first?.id == "cat")
        #expect(engine.embeddedCount == 3)
        #expect(engine.visionPendingCount == 0)
    }

    /// 快速通道里用真的 QuickPassWatch：slow 里的图故意卡住（超过期限），其余每张 30 毫秒
    private func stallingAnalyzer(_ log: CallLog, slow: Set<String>, probe: LaneProbe) -> IndexingEngine.Analyzer {
        { item, context in
            if Task.isCancelled { return nil }
            switch item {
            case .quick(let id, _, let modified):
                var r = Fixture.record(id, flags: [.visionPending, .textRecognitionPending], modified: modified)
                guard let quick = context.quick, let watch = context.watch else {
                    log.add("quick-skipped:\(id)")
                    return r
                }
                probe.enter()
                let isSlow = slow.contains(id)
                let vector = await watch.run { () -> [Float] in
                    Thread.sleep(forTimeInterval: isSlow ? 0.6 : 0.03)
                    return [1, 0]
                }
                probe.leave(stalled: vector == nil)
                if let vector {
                    r.clipEmbedding = vector
                    r.clipModel = quick.modelID
                    log.add("quick:\(id)")
                } else {
                    log.add("stalled:\(id)")
                }
                return r
            case .embedding(var record, _):
                log.add("embed-quick:\(record.id)")
                record.clipEmbedding = [0, 1]
                record.clipModel = context.embedder?.modelID
                return record
            case .visual(var record, _):
                record.flags.remove(.visionPending)
                return record
            case .text(var record, _), .textInMemory(var record, _):
                record.flags.remove(.textRecognitionPending)
                return record
            case .photo(let id, _, _), .imported(let id, _):
                return Fixture.record(id)
            }
        }
    }

    @Test("快速通道卡住：超过期限的图这次不算向量，这一轮降到一次一张接着做；后面两步照常做完；下次扫描补上向量")
    func stallDegradesToOneLane() async {
        let log = CallLog()
        let store = FakeStore()
        let probe = LaneProbe()
        let engine = makeEngine(photos: FakePhotos(count: 40), store: store,
                                analyze: stallingAnalyzer(log, slow: ["p:1", "p:2"], probe: probe),
                                quickLanes: 4, quickTimeout: 0.15)
        engine.holdScansUntilEmbedder()
        await engine.bootstrap()
        engine.setEmbedder(FakeImageEmbedder())
        await engine.waitUntilIdle()
        #expect(engine.quickStallCount == 2)
        #expect(engine.lastError?.contains("MobileCLIP") == true)
        #expect(Set(log.calls.filter { $0.hasPrefix("stalled:") }) == ["stalled:p:1", "stalled:p:2"])
        #expect(log.calls.filter { $0.hasPrefix("quick:") }.count == 38)
        // 卡住以后（当时在做的做完了）：一次只做一张
        let after = probe.countsAfterDegrade
        #expect(after.count >= 20)
        #expect(after.allSatisfy { $0 == 1 }, "降级以后同时在做：\(after)")
        // 卡住的两张没有向量，但画面识别和文字照常做完
        let rows = await store.rows
        #expect(rows.count == 40)
        #expect(rows["p:1"]?.clipEmbedding == nil && rows["p:1"]?.clipModel == nil)
        #expect(rows.values.allSatisfy { $0.flags.isDisjoint(with: [.visionPending, .textRecognitionPending]) })
        #expect(engine.embeddedCount == 38)
        // 下次扫描：只给卡住的两张补算向量
        engine.scheduleRescan()
        await engine.waitUntilIdle()
        #expect(Set(log.calls.filter { $0.hasPrefix("embed-quick:") }) == ["embed-quick:p:1", "embed-quick:p:2"])
        #expect(engine.embeddedCount == 40)
    }

    @Test("快速通道同时几路：没设置时用默认的 4 路；评测模式里最多 12 路（设得更多也按 12 路），第 1 步真的同时算这么多张")
    func quickLanesUpToTwelve() async {
        let unset = makeEngine(photos: FakePhotos(count: 0), store: FakeStore(), analyze: analyzer(CallLog()))
        #expect(unset.effectiveQuickLanes == IndexingEngine.defaultQuickLanes)
        let tooMany = makeEngine(photos: FakePhotos(count: 0), store: FakeStore(), analyze: analyzer(CallLog()),
                                 quickLanes: 20)
        #expect(IndexingEngine.maxQuickLanes == 12)
        #expect(tooMany.effectiveQuickLanes == 12)

        let log = CallLog()
        let base = analyzer(log)
        let peak = PeakConcurrency()
        let engine = makeEngine(photos: FakePhotos(count: 36), store: FakeStore(), analyze: { item, context in
            guard case .quick = item else { return await base(item, context) }
            peak.enter()
            try? await Task.sleep(for: .milliseconds(60))
            peak.leave()
            return await base(item, context)
        }, quickLanes: 12)
        engine.holdScansUntilEmbedder()
        await engine.bootstrap()
        engine.setEmbedder(FakeImageEmbedder())
        await engine.waitUntilIdle()
        #expect(peak.maximum == 12)
        #expect(engine.lastPassStats.first?.pass == .semantic)
        #expect(engine.lastPassStats.first?.concurrency == 12)
        #expect(log.calls.filter { $0.hasPrefix("quick:") }.count == 36)
        #expect(engine.embeddedCount == 36)
    }

    @Test("快速通道卡住 3 次：这一轮剩下的先不算向量，画面标签、人脸、文字照样做完，并提示下次补上")
    func repeatedStallsSuspendQuickPass() async {
        let log = CallLog()
        let store = FakeStore()
        let engine = makeEngine(photos: FakePhotos(count: 30), store: store,
                                analyze: stallingAnalyzer(log, slow: ["p:0", "p:1", "p:2", "p:3"], probe: LaneProbe()),
                                quickLanes: 4, quickTimeout: 0.15)
        engine.holdScansUntilEmbedder()
        await engine.bootstrap()
        engine.setEmbedder(FakeImageEmbedder())
        await engine.waitUntilIdle()
        #expect(engine.quickStallCount >= IndexingEngine.maxQuickStalls)
        #expect(log.calls.contains { $0.hasPrefix("quick-skipped:") })
        #expect(engine.lastError?.contains("跳过") == true)
        let rows = await store.rows
        #expect(rows.count == 30)
        #expect(rows.values.allSatisfy { $0.flags.isDisjoint(with: [.visionPending, .textRecognitionPending]) })
        #expect(engine.embeddedCount < 30)
    }

    @Test("快速通道期间搜索：要看画面标签、二维码的检索，把画面识别还没做的图单独报告（还没检查，不算没跑成、也不算没查到）；只看图中文字的检索不报告")
    func searchReportsPendingVision() {
        let records = [Fixture.record("done", labels: ["cat": 0.9]),
                       Fixture.record("waiting", flags: [.visionPending, .textRecognitionPending]),
                       Fixture.record("other", ocr: "TUSOU")]
        let cat = Fixture.search("猫", records)
        #expect(cat.hits.map(\.id) == ["done"])
        #expect(cat.visionPendingCount == 1)
        #expect(cat.incomplete.isEmpty)
        let qr = Fixture.search("二维码", records)
        #expect(qr.visionPendingCount == 1)
        #expect(qr.incomplete.isEmpty)
        let textOnly = SearchEngine(options: SearchOptions(labels: false, expansion: false))
            .search(query: "TUSOU", ids: records.map(\.id), records: Dictionary(uniqueKeysWithValues: records.map { ($0.id, $0) }),
                    metas: [:], now: Fixture.now, calendar: Fixture.calendar)
        #expect(textOnly.hits.map(\.id) == ["other"])
        #expect(textOnly.visionPendingCount == 0)
        #expect(textOnly.textPendingCount == 1)
    }

    @Test("期限：做得完就返回结果；超过期限返回 nil 并记一次卡住（卡住的那一段在后台接着跑，结果丢掉）")
    func watchTimesOut() async {
        let watch = QuickPassWatch(timeout: 0.1)
        #expect(await watch.run { 7 } == 7)
        #expect(watch.stalls == 0)
        let late = await watch.run { () -> Int in Thread.sleep(forTimeInterval: 0.4); return 8 }
        #expect(late == nil)
        #expect(watch.stalls == 1)
    }

    // MARK: - 真的读文件、真的跑 Vision（不跑模型）

    /// 在临时目录里放几张 PNG，登记成导入的图片
    private func makeImports(count: Int) throws -> ImportedImageStore {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        let dir = base.appendingPathComponent("Imported", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var items: [ImportedImageStore.Item] = []
        for i in 0..<count {
            let name = "quick-\(i).png"
            let image = Self.patternImage(width: 300, height: 200, seed: i)
            let dest = try #require(CGImageDestinationCreateWithURL(dir.appendingPathComponent(name) as CFURL,
                                                                    UTType.png.identifier as CFString, 1, nil))
            CGImageDestinationAddImage(dest, image, nil)
            #expect(CGImageDestinationFinalize(dest))
            items.append(ImportedImageStore.Item(fileName: name, originalName: name, importedAt: Date(),
                                                 creationDate: Date(timeIntervalSince1970: TimeInterval(1_000_000 - i)),
                                                 pixelWidth: 300, pixelHeight: 200))
        }
        try JSONEncoder().encode(items).write(to: base.appendingPathComponent("imported.json"))
        return ImportedImageStore(baseDirectory: base)
    }

    @Test("真的读文件：第 1 步读小图算向量（短边读到模型输入那么大），第 2 步读原图跑 Vision，最后识别文字；每张都做完")
    func realFilesGoThroughAllThreePasses() async throws {
        let imports = try makeImports(count: 3)
        let store = FakeStore()
        let engine = IndexingEngine(imports: imports, photos: FakePhotos(count: 0), openStore: { store },
                                    textInSecondPass: true, indexLimit: 0, skipTextRecognition: false,
                                    textPipeline: false, quickPass: true, quickLanes: 2)
        engine.holdScansUntilEmbedder()
        await engine.bootstrap()
        engine.setEmbedder(FakeImageEmbedder())
        await engine.waitUntilIdle()
        let rows = await store.rows
        #expect(rows.count == 3)
        for r in rows.values {
            #expect(r.clipEmbedding == [1, 0] && r.clipModel == FakeImageEmbedder().modelID)
            #expect(r.flags.isDisjoint(with: [.visionPending, .textRecognitionPending, .analysisFailed]))
            #expect(r.source == .imported)
            // 第 2 步读的是原图（300×200，不到 1280 不缩小）
            #expect(r.pixelWidth == 300 && r.pixelHeight == 200)
        }
    }

    @Test("读小图：短边至少是要的大小、宽高比不变；原图本来就更小时按原图读")
    func fileThumbnailSize() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        func write(_ w: Int, _ h: Int) throws -> URL {
            let url = dir.appendingPathComponent("\(w)x\(h).png")
            let dest = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
            CGImageDestinationAddImage(dest, Self.patternImage(width: w, height: h, seed: 1), nil)
            #expect(CGImageDestinationFinalize(dest))
            return url
        }
        let wide = try #require(QuickEmbedding.fileThumbnail(at: try write(1600, 900), minShortSide: 256))
        #expect(min(wide.width, wide.height) >= 256 && min(wide.width, wide.height) <= 260)
        #expect(abs(Double(wide.width) / Double(wide.height) - 1600.0 / 900) < 0.02)
        let tall = try #require(QuickEmbedding.fileThumbnail(at: try write(600, 2000), minShortSide: 256))
        #expect(min(tall.width, tall.height) >= 256 && max(tall.width, tall.height) < 2000)
        let small = try #require(QuickEmbedding.fileThumbnail(at: try write(150, 100), minShortSide: 256))
        #expect(small.width == 150 && small.height == 100)
    }

    // MARK: - 方向和向量

    /// 左上、右上、左下、右下四块颜色各不相同的图（看得出方向和镜像）
    static func patternImage(width: Int, height: Int, seed: Int) -> CGImage {
        let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        let w = CGFloat(width), h = CGFloat(height)
        let colors: [(CGFloat, CGFloat, CGFloat)] = [(0.9, 0.1, 0.1), (0.1, 0.8, 0.2), (0.1, 0.2, 0.9), (0.95, 0.85, 0.1)]
        let rects = [CGRect(x: 0, y: h / 2, width: w / 2, height: h / 2), CGRect(x: w / 2, y: h / 2, width: w / 2, height: h / 2),
                     CGRect(x: 0, y: 0, width: w / 2, height: h / 2), CGRect(x: w / 2, y: 0, width: w / 2, height: h / 2)]
        for (k, rect) in rects.enumerated() {
            let c = colors[(k + seed) % 4]
            ctx.setFillColor(CGColor(red: c.0, green: c.1, blue: c.2, alpha: 1))
            ctx.fill(rect)
        }
        // 一个不对称的白色小块：左上角那一块里，靠左上
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        ctx.fill(CGRect(x: w * 0.05, y: h * 0.8, width: w * 0.12, height: h * 0.12))
        ctx.setFillColor(CGColor(gray: 0, alpha: 1))
        ctx.fillEllipse(in: CGRect(x: w * (0.3 + 0.05 * CGFloat(seed % 3)), y: h * 0.3, width: w * 0.25, height: h * 0.3))
        return ctx.makeImage()!
    }

    /// 画成 RGBA 字节（同样的格式，好逐个比较）
    private static func rgba(_ image: CGImage) -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: image.width * image.height * 4)
        let ctx = CGContext(data: &bytes, width: image.width, height: image.height, bitsPerComponent: 8,
                            bytesPerRow: image.width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        return bytes
    }

    /// 存成带方向标记的 TIFF（无损），再用 ImageIO 自己按方向转正读出来
    private static func imageIOUpright(_ raw: CGImage, orientation: CGImagePropertyOrientation) throws -> CGImage {
        let data = NSMutableData()
        let dest = try #require(CGImageDestinationCreateWithData(data, UTType.tiff.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, raw, [kCGImagePropertyOrientation: orientation.rawValue] as CFDictionary)
        #expect(CGImageDestinationFinalize(dest))
        let source = try #require(CGImageSourceCreateWithData(data, nil))
        let options = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                       kCGImageSourceCreateThumbnailWithTransform: true,
                       kCGImageSourceThumbnailMaxPixelSize: max(raw.width, raw.height)] as CFDictionary
        return try #require(CGImageSourceCreateThumbnailAtIndex(source, 0, options))
    }

    @Test("8 种方向转正的结果和 ImageIO 自己转正的逐像素一样")
    func orientationMatchesImageIO() throws {
        let raw = Self.patternImage(width: 60, height: 40, seed: 0)
        let all: [CGImagePropertyOrientation] = [.up, .upMirrored, .down, .downMirrored,
                                                 .leftMirrored, .right, .rightMirrored, .left]
        for o in all {
            let expected = try Self.imageIOUpright(raw, orientation: o)
            let mine = try #require(QuickEmbedding.upright(raw, orientation: o))
            #expect(mine.width == expected.width && mine.height == expected.height, "\(o.rawValue)")
            let a = Self.rgba(mine), b = Self.rgba(expected)
            let maxDiff = zip(a, b).map { abs(Int($0) - Int($1)) }.max() ?? 255
            #expect(maxDiff <= 2, "方向 \(o.rawValue) 最大差 \(maxDiff)")
        }
    }

    @Test("快速通道的向量：带方向的图直接算和先转正再算一样；和原来的做法（MLFeatureValue 裁剪缩放）几乎一样",
          .enabled(if: MobileCLIP.load() != nil))
    func quickVectorsMatchOldPath() throws {
        let clip = try #require(MobileCLIP.load())
        let encoder = QuickEncoder(clip)
        #expect(encoder.rendersInput)
        #expect(encoder.inputShortSide == min(clip.imageInputSpec.width, clip.imageInputSpec.height))
        // 方向：raw + 方向 和 ImageIO 转正后的图（方向 .up）算出来的向量一样
        let raw = Self.patternImage(width: 480, height: 320, seed: 2)
        for o in [CGImagePropertyOrientation.right, .left, .down, .upMirrored, .rightMirrored] {
            let upright = try Self.imageIOUpright(raw, orientation: o)
            let a = try #require(encoder.embed(raw, orientation: o, timer: nil))
            let b = try #require(encoder.embed(upright, orientation: .up, timer: nil))
            #expect(MobileCLIP.similarity(a, b) > 0.999, "方向 \(o.rawValue)")
        }
        // 和原来的做法比：同一张图，余弦相似度
        var sims: [Float] = []
        for seed in 0..<6 {
            let image = Self.patternImage(width: 640, height: 480, seed: seed)
            let old = try #require(clip.embed(image: image))
            let new = try #require(encoder.embed(image, orientation: .up, timer: nil))
            sims.append(MobileCLIP.similarity(old, new))
        }
        print("快速通道和原来做法的余弦相似度：\(sims.map { String(format: "%.4f", $0) })")
        #expect(sims.allSatisfy { $0 > 0.97 }, "\(sims)")
        // 输出是单位向量，维数从模型里来
        let v = try #require(encoder.embed(raw, orientation: .up, timer: nil))
        #expect(abs(MobileCLIP.similarity(v, v) - 1) < 0.001)
    }
}
