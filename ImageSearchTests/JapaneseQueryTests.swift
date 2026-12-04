import Foundation
import Testing
import UIKit
import Vision
@testable import ImageSearch

@Suite("日文查询")
struct JapaneseQueryTests {
    private typealias F = Fixture

    private func range(_ s: Date, _ e: Date) -> QueryTerm.Kind { .date(.range(start: s, end: e)) }

    @Test("归一化：片假名不再变成半角（ラーメン → ﾗｰﾒﾝ），半角片假名转回全角；日文查询不做繁转简")
    func normalization() {
        #expect(TextNormalizer.normalize("ラーメン") == "ラーメン")
        #expect(TextNormalizer.normalize("ｶﾞｰﾃﾞﾝ") == "ガーデン")
        #expect(TextNormalizer.normalize("ＡＢＣ１２３") == "abc123")
        #expect(TextNormalizer.normalize("營業時間") == "营业时间")      // 中文照旧繁转简
        #expect(TextNormalizer.normalize("東京駅") == "东京駅")         // 图中文字和匹配用的写法
        #expect(TextNormalizer.normalizeJapanese("東京駅") == "東京駅")  // 日文查询的写法
        #expect(TextNormalizer.containsCJK("ラーメン"))
        #expect(!TextNormalizer.containsCJK("ramen"))
    }

    @Test("看文字判断语言：假名、日文专用汉字 → 日文；简体专用字 → 中文；只有通用汉字时看哪种语言认识得多，一样多按界面语言")
    func languageDetection() {
        #expect(QueryLanguage.evident(in: "猫の写真") == .japanese)
        #expect(QueryLanguage.evident(in: "東京駅") == .japanese)
        #expect(QueryLanguage.evident(in: "发票") == .chinese)
        #expect(QueryLanguage.evident(in: "猫") == nil)
        let dict = LabelDictionary.shared
        #expect(QueryParser.language(of: "猫", dictionary: dict, prefersJapanese: false) == .chinese)
        #expect(QueryParser.language(of: "猫", dictionary: dict, prefersJapanese: true) == .japanese)
        // 日文界面里用中文搜：日文词典不认识「生日蛋糕」，中文认识
        #expect(QueryParser.language(of: "生日蛋糕", dictionary: dict, prefersJapanese: true) == .chinese)
        #expect(QueryParser.language(of: "海边", dictionary: dict, prefersJapanese: true) == .chinese)
        // 「写真」在日文里是停用词（照片），也算认识：一样多，按界面语言
        #expect(QueryParser.language(of: "写真", dictionary: dict, prefersJapanese: true) == .japanese)
        #expect(QueryParser.language(of: "cat", dictionary: dict, prefersJapanese: true) == .chinese)
    }

    @Test("日文分词：助词、「写真」不当检索词；地名整个切出；动词变形的词干认识；数量短语去掉")
    func segmentation() {
        #expect(F.words("猫の写真") == ["猫"])
        #expect(F.words("去年の東京タワーの夜景") == ["去年", "東京タワー", "夜景"])
        #expect(F.words("自転車に乗っている人") == ["自転車", "乗って", "人"])
        #expect(F.words("黒い猫が寝ている") == ["黒い", "猫", "寝"])
        #expect(F.words("二匹の猫") == ["猫"])
        #expect(F.words("スクショ") == ["スクショ"])
        #expect(F.words("QRコード") == ["qr code"])
        #expect(F.parse("猫の写真").allSatisfy { $0.language == .japanese })
    }

    @Test("日文的日期：一昨日、先週、先月、昨年")
    func japaneseDates() {
        #expect(F.parse("一昨日のラーメン") == [
            QueryTerm(text: "一昨日", kind: range(F.date(2026, 11, 7), F.date(2026, 11, 8)), language: .japanese),
            QueryTerm(text: "ラーメン", kind: .word, language: .japanese),
        ])
        // 「週」是日文专用字（简体写作「周」，Big5 里也没有这个写法）：按日文理解
        #expect(F.parse("先週") == [QueryTerm(text: "先週", kind: range(F.date(2026, 11, 2), F.date(2026, 11, 9)), language: .japanese)])
        #expect(F.parse("先月") == [QueryTerm(text: "先月", kind: range(F.date(2026, 10, 1), F.date(2026, 11, 1)))])
        #expect(F.parse("昨年") == [QueryTerm(text: "昨年", kind: range(F.date(2025, 1, 1), F.date(2026, 1, 1)))])
        // 「一昨年」里有「昨年」：长的先匹配
        #expect(F.parse("一昨年") == [QueryTerm(text: "一昨年", kind: range(F.date(2024, 1, 1), F.date(2025, 1, 1)))])
    }

    @Test("日文词找画面标签；理由里的标签名跟着界面语言")
    func labels() {
        let records = [F.record("dog", labels: ["dog": 0.9]), F.record("cat", labels: ["cat": 0.9])]
        let byID = Dictionary(uniqueKeysWithValues: records.map { ($0.id, $0) })
        for (language, name) in [(AppLanguage.japanese, "犬"), (.english, "dog"), (.chinese, "狗")] {
            let out = SearchEngine(displayLanguage: language)
                .search(query: "いぬ", ids: records.map(\.id), records: byID, metas: [:], now: F.now, calendar: F.calendar)
            #expect(out.hits.map(\.id) == ["dog"])
            #expect(out.hits.first?.reasons == ["\(name) · 置信度 90%"])
        }
    }

    @Test("日文词匹配图中的日文：汉字写法转成和图中文字一样再比（東京駅），片假名照样能比（ラーメン）；理由里显示原来的写法")
    func ocrMatching() {
        let records = [F.record("station", ocr: "東京駅 丸の内南口"), F.record("ramen", ocr: "ラーメン 一蘭\n営業時間 11:00〜23:00"),
                       F.record("receipt", ocr: "領収書\nお会計 ¥1,280"), F.record("other", ocr: "STARBUCKS")]
        let station = F.search("東京駅", records)
        #expect(station.hits.map(\.id) == ["station"])
        #expect(station.hits.first?.reasons == ["图中文字含「東京駅」"])
        #expect(F.search("ラーメン", records).hits.map(\.id) == ["ramen"])
        #expect(F.search("営業時間", records).hits.map(\.id) == ["ramen"])
        // 同义词也按日文去找：レシート → 領収書
        let receipt = F.search("レシート", records)
        #expect(receipt.hits.map(\.id) == ["receipt"])
        #expect(receipt.hits.first?.reasons == ["图中文字含「領収書」"])
        // 中文查询也能搜到图里的繁体、日文汉字（东京 → 東京）
        #expect(F.search("东京", records).hits.map(\.id) == ["station"])
    }

    @Test("整句翻译：日文查询交给日语 → 英语的翻译，去掉日期、开头的「私の」和结尾的「の写真」「で撮った写真」")
    func translationRequest() {
        let engine = SearchEngine(textEmbedder: FakeTextEmbedder())
        let a = engine.translationRequest(for: "黒い猫が寝ている", now: F.now, calendar: F.calendar)
        #expect(a?.text == "黒い猫が寝ている" && a?.language == .japanese)
        let b = engine.translationRequest(for: "去年のビールとおつまみの写真", now: F.now, calendar: F.calendar)
        #expect(b?.text == "ビールとおつまみ" && b?.language == .japanese)
        // 两个词都有挑好的英文：逐词拼
        #expect(engine.translationRequest(for: "赤い車", now: F.now, calendar: F.calendar) == nil)
        // 中文照旧
        let c = engine.translationRequest(for: "石头旁边成丛的白色小花", now: F.now, calendar: F.calendar)
        #expect(c?.language == .chinese)
        #expect(QueryParser.descriptiveJapaneseText("私の猫を探して", now: F.now, calendar: F.calendar) == "猫")
        #expect(QueryParser.descriptiveJapaneseText("昨日公園で撮った写真", now: F.now, calendar: F.calendar) == "公園")
        #expect(QueryParser.descriptiveJapaneseText("東京タワーの夜景", now: F.now, calendar: F.calendar) == "Tokyo Tower の夜景")
    }

    @Test("逐词拼的英文描述：日文词表、地名表")
    func prompts() {
        let engine = SearchEngine(textEmbedder: FakeTextEmbedder())
        func prompt(_ q: String) -> String? {
            engine.semanticPrompt(for: engine.plan(for: q, now: F.now, calendar: F.calendar), query: q)
        }
        #expect(prompt("赤い車") == "a photo of red car")
        #expect(prompt("富士山と桜") == "a photo of Mt. Fuji cherry blossoms")
        // 只有通用汉字的「犬」：日文界面按日文理解 → dog（中文界面按中文理解 → 中文词典里的 canine）
        let japaneseUI = SearchEngine(textEmbedder: FakeTextEmbedder(), prefersJapanese: true)
        #expect(japaneseUI.semanticPrompt(for: japaneseUI.plan(for: "犬", now: F.now, calendar: F.calendar), query: "犬")
                == "a photo of dog")
        // 英文：照片属性短语不进描述
        #expect(prompt("live photo") == nil)
        #expect(prompt("screenshots of receipts") == "a photo of receipts")
    }

    @Test("文字识别自动判断语言（不再指定 [简体, 繁体, 英文]）")
    func textRequestDetectsLanguage() {
        var detects: Bool?
        _ = ImageAnalyzer.recognizeText { request in
            if let r = request as? VNRecognizeTextRequest { detects = r.automaticallyDetectsLanguage }
        }
        #expect(detects == true)
    }

    /// 白底黑字的测试图
    private func image(_ lines: [String], font: UIFont) -> CGImage? {
        let size = CGSize(width: 1000, height: 120 * lines.count + 80)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        return UIGraphicsImageRenderer(size: size, format: format).image { ctx in
            UIColor.white.setFill()
            ctx.fill(CGRect(origin: .zero, size: size))
            for (i, line) in lines.enumerated() {
                (line as NSString).draw(at: CGPoint(x: 40, y: 40 + 120 * i), withAttributes: [.font: font, .foregroundColor: UIColor.black])
            }
        }.cgImage
    }

    /// 开发集里的中文小票（Evaluation/images，不随仓库上传；没有时这条测试跳过）
    static let receiptImage = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Evaluation/images/doc_receipt_cn.jpg")

    /// Mac（macOS 15.7.2）上只自动判断时，这张图的三行会被认成拉丁文（「收银员：012」→「4KERA : 012」），靠中文优先的第二遍补上；
    /// iOS 18.6 模拟器里只自动判断就认对了（2026-11-21 去掉第二遍试过）。这条测试只保证最后的文字里有这几行
    @Test("开发集里的中文小票：夹着数字的行也认出来",
          .enabled(if: FileManager.default.fileExists(atPath: JapaneseQueryTests.receiptImage.path)))
    func chineseReceiptLines() throws {
        let image = try #require(ImageAnalyzer.downsampledImage(at: Self.receiptImage, maxPixel: ImageAnalyzer.analysisMaxPixel))
        let receipt = ImageAnalyzer.recognizeText(image)
        #expect(receipt.text.contains("收银员"))
        #expect(receipt.text.contains("纯牛奶"))
        #expect(receipt.text.contains("鲜果生活超市"))
    }

    @Test("真的识别一次（模拟器里文字识别能跑）：日文的假名认得出来，简体中文也没被认成日文字形")
    func realRecognition() throws {
        let font = UIFont.systemFont(ofSize: 60)
        let japanese = ImageAnalyzer.recognizeText(try #require(image(["ラーメン 一蘭", "きっぷうりば"], font: font)))
        #expect(!japanese.failed)
        #expect(japanese.text.contains("ラーメン"))
        #expect(japanese.text.contains("きっぷうりば"))
        let chinese = ImageAnalyzer.recognizeText(try #require(image(["发票 金额", "欢迎光临"], font: font)))
        #expect(chinese.text.contains("发票"))
        #expect(chinese.text.contains("欢迎光临"))
    }
}

extension JapaneseQueryTests {
    @Test("认出来的多半是中文时，再用中文优先认一遍：至少两个汉字、假名不到一成；日文句子、英文里的零星汉字不算")
    func chineseSecondPassRule() {
        #expect(ImageAnalyzer.looksChinese(["鲜果生活超市", "4KERA : 012"]))
        #expect(ImageAnalyzer.looksChinese(["加", "時", "有", "即", "實自取", "價每款", "マ", "家常便餸", "外賣自取"]))   // 繁体菜单里混进一个假名
        #expect(!ImageAnalyzer.looksChinese(["東京駅丸の内南口", "きっぷうりば"]))
        #expect(!ImageAnalyzer.looksChinese(["R脆IOS", "TACOS"]))   // 英文菜单里一个零星汉字
        #expect(!ImageAnalyzer.looksChinese(["BLUE HARBOR COFFEE"]))
    }
}

@Suite("已有照片重新识别文字（加日文）")
struct TextUpgradeTests {
    private typealias F = Fixture

    @Test("11-20 之前识别的（没有「自动判断语言」标记）标成待识别，旧文字留着；没跑成、小预览图、已经是新方式的不动")
    func marksOnlyOldText() {
        let old = IndexingEngine.markedForTextUpgrade(F.record("old", ocr: "旧文字"))
        #expect(old.flags.contains(.textRecognitionPending))
        #expect(old.ocrText == "旧文字")
        for flags: RecordFlags in [.textAutoLanguage, .smallPreview, .textRecognitionFailed, .analysisFailed,
                                    .textRecognitionPending] {
            #expect(IndexingEngine.markedForTextUpgrade(F.record("x", flags: flags)).flags == flags)
        }
        var otherVersion = F.record("v")
        otherVersion.analyzerVersion = ImageAnalyzer.version - 1
        #expect(IndexingEngine.markedForTextUpgrade(otherVersion).flags.isEmpty)
    }

    @Test("文字识别完改了记录里的文字：检索马上用新文字（原来要重开 App 才搜得到）")
    func newTextIsSearchableRightAway() {
        var r = F.record("p", ocr: "STARBUCKS COFFEE")
        #expect(F.search("グラフ", [r]).hits.isEmpty)
        #expect(F.search("starbucks", [r]).hits.map(\.id) == ["p"])
        r.ocrText = "y=f(x)のグラフをCとする。"
        #expect(F.search("グラフ", [r]).hits.map(\.id) == ["p"])
        #expect(F.search("starbucks", [r]).hits.isEmpty)
        r.labels = [LabelScore(id: "dog", confidence: 0.9)]
        #expect(F.search("狗", [r]).hits.map(\.id) == ["p"])
    }

    @Test("第二步读不到图时：留着旧文字，标成没跑成（「重新扫描」时整张重做）")
    func keepsOldTextWhenImageIsGone() async throws {
        let old = IndexingEngine.markedForTextUpgrade(F.record("i:gone.png", ocr: "旧文字"))
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("missing-\(UUID().uuidString).png")
        let r = try #require(await IndexingEngine.process(.text(record: old, location: .file(url)), context: .init()))
        #expect(r.ocrText == "旧文字")
        #expect(r.flags.contains(.textRecognitionFailed))
        #expect(!r.flags.contains(.textRecognitionPending))
    }
}
