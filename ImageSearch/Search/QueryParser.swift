import Foundation
import NaturalLanguage

/// 元数据类条件：来自 PhotoKit 属性（截图、收藏…）或 Vision 附加检测（人脸、二维码…）
enum MetaPredicate: Sendable, Hashable {
    case screenshot, favorite, selfie, panorama, livePhoto, portrait
    case faces(atLeast: Int)
    case qrCode, barcode, hasText, imported

    /// 相册元数据或图片来源：只能按记录判断，MobileCLIP 的画面语义比对不能代替。
    /// 人脸、二维码、文字这类画面内容不算
    var isLibraryAttribute: Bool {
        switch self {
        case .screenshot, .favorite, .selfie, .panorama, .livePhoto, .portrait, .imported: return true
        case .faces, .qrCode, .barcode, .hasText: return false
        }
    }

    /// 界面上显示的名字（跟着界面语言）
    var title: String {
        switch self {
        case .screenshot: return String(localized: "截图")
        case .favorite: return String(localized: "个人收藏")
        case .selfie: return String(localized: "自拍")
        case .panorama: return String(localized: "全景")
        case .livePhoto: return String(localized: "实况照片")
        case .portrait: return String(localized: "人像模式")
        case .faces(let n): return n >= 3 ? String(localized: "多人合影") : String(localized: "有人脸")
        case .qrCode: return String(localized: "二维码")
        case .barcode: return String(localized: "条形码")
        case .hasText: return String(localized: "含文字")
        case .imported: return String(localized: "导入的图片")
        }
    }

    func matches(id: String, record: ImageRecord?, meta: ImageMeta?) -> Bool {
        switch self {
        case .screenshot: return meta?.isScreenshot == true
        case .favorite: return meta?.isFavorite == true
        case .selfie: return meta?.isSelfie == true
        case .panorama: return meta?.isPanorama == true
        case .livePhoto: return meta?.isLivePhoto == true
        case .portrait: return meta?.isPortrait == true
        case .faces(let n): return (record?.faceCount ?? 0) >= n
        case .qrCode: return record?.flags.contains(.hasQRCode) == true
        case .barcode: return record?.flags.contains(.hasBarcode) == true
        case .hasText: return (record?.ocrCompact.count ?? 0) >= 4
        case .imported: return ImageID.source(of: id) == .imported
        }
    }
}

/// 日期条件
enum DateFilter: Sendable, Hashable {
    case range(start: Date, end: Date)   // [start, end)
    case month(Int)                      // 任意年份的某个月

    func contains(_ date: Date, calendar: Calendar) -> Bool {
        switch self {
        case .range(let s, let e): return date >= s && date < e
        case .month(let m): return calendar.component(.month, from: date) == m
        }
    }
}

struct QueryTerm: Sendable, Hashable {
    enum Kind: Sendable, Hashable {
        case word
        case date(DateFilter)
    }
    let text: String
    let kind: Kind
    /// 整条查询按中文还是日文理解（英文单词跟着整条查询）
    var language: QueryLanguage = .chinese
}

/// 把用户输入拆成检索词：日期表达式、中文或日文分词、英文短语
enum QueryParser {
    private static let countingPhrase = try! NSRegularExpression(
        pattern: "^[一二两三四五六七八九十几半多]+[只头匹个辆条张位对棵朵片块本支根把件双名座间台架艘颗粒杯碗盘份层群]?$")

    /// 「两头」「三个」「一群」这类「数字 + 量词」，以及单独的「两」「三」
    static func isCountingPhrase(_ s: String) -> Bool {
        countingPhrase.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) != nil
    }

    static let stopWords: Set<String> = [
        "的", "了", "在", "和", "与", "跟", "及", "或", "是", "有", "着", "把", "被", "给", "很", "都", "也", "还",
        "一", "张", "个", "只", "条", "头", "匹", "位", "些", "点", "种", "一张", "一个", "一些", "那", "这", "那些", "这些",
        "我", "我的", "你", "他", "她", "它", "我们", "里", "里面", "中", "上", "下", "旁", "旁边",
        "照片", "图片", "图", "相片", "图像", "相册", "关于", "有关", "带", "带有", "包含", "含有", "所有", "全部",
        "找", "搜", "搜索", "查找", "看看", "显示", "拍", "拍的", "时候", "时",
        "小", "大", "老", "新", "旧", "好", "美", "美丽", "漂亮", "可爱", "好看", "超", "特别", "非常", "很多",
        "the", "a", "an", "of", "with", "in", "on", "at", "and", "or", "to", "for", "my", "me", "is", "are",
        "photo", "photos", "picture", "pictures", "image", "images", "pic", "pics", "show", "find",
        "from", "taken", "some", "all", "any", "this", "that", "these", "those", "our", "your",
    ]

    /// 元数据关键词 → 条件与权重（中文、英文、日文）
    static let metaKeywords: [String: (MetaPredicate, Float)] = {
        var m: [String: (MetaPredicate, Float)] = [:]
        func put(_ words: [String], _ p: MetaPredicate, _ w: Float = 1.0) { for x in words { m[x] = (p, w) } }
        put(["截图", "截屏", "屏幕截图", "屏幕快照", "screenshot", "screenshots",
             "スクリーンショット", "スクショ", "画面キャプチャ"], .screenshot)
        put(["收藏", "喜欢", "最爱", "个人收藏", "favorite", "favorites", "favourite",
             "お気に入り"], .favorite)
        put(["自拍", "selfie", "selfies", "自撮り", "セルフィー"], .selfie)
        put(["全景", "全景图", "panorama", "パノラマ"], .panorama)
        put(["实况", "实况照片", "动态照片", "livephoto", "live photo", "ライブフォト", "live photos"], .livePhoto)
        put(["人像模式", "景深", "ポートレート", "portrait mode"], .portrait)
        put(["人", "人脸", "脸", "面孔", "人像", "人物", "face", "faces", "顔", "人の顔"], .faces(atLeast: 1), 0.85)
        put(["合影", "合照", "集体照", "大合照", "group", "group photo", "集合写真", "記念写真"], .faces(atLeast: 3), 0.95)
        put(["二维码", "qr", "qrcode", "二维", "qr code", "qrコード"], .qrCode)
        put(["条形码", "条码", "barcode", "バーコード"], .barcode)
        put(["文字", "有文字", "文本", "text", "テキスト"], .hasText, 0.9)
        put(["导入", "已导入", "imported", "読み込み", "インポート"], .imported)
        return m
    }()

    /// 字母和假名（或汉字）连写的常用词 → 切分前换成的词
    static let mixedScriptAliases: [String: String] = ["qrコード": "qr code", "qr码": "qr code", "tシャツ": "t-shirt",
                                                       "t恤": "t-shirt"]

    /// 按语言归一化，再把字母和假名连写的词换掉（按文字体系切开就散了：qrコード → qr + コード）
    private static func normalized(_ raw: String, _ language: QueryLanguage) -> String {
        var text = language == .japanese ? TextNormalizer.normalizeJapanese(raw) : TextNormalizer.normalize(raw)
        for (alias, word) in mixedScriptAliases where text.contains(alias) {
            text = text.replacingOccurrences(of: alias, with: " \(word) ")
        }
        return text
    }

    /// 查询按哪种语言理解：文字本身看得出来时就用它（QueryLanguage.evident）；只有中日通用的汉字时，
    /// 按中文、日文各切一遍，认不出的字少的那种胜出（「生日蛋糕」中文认识、日文不认识），一样多时按界面语言
    static func language(of raw: String, dictionary: LabelDictionary, glossary: Glossary = .shared,
                         prefersJapanese: Bool) -> QueryLanguage {
        if let evident = QueryLanguage.evident(in: raw) { return evident }
        guard raw.unicodeScalars.contains(where: JapaneseText.isHan) else { return .chinese }
        let zh = unknownCharacters(raw, .chinese, dictionary, glossary)
        let ja = unknownCharacters(raw, .japanese, dictionary, glossary)
        if zh != ja { return zh < ja ? .chinese : .japanese }
        return prefersJapanese ? .japanese : .chinese
    }

    /// 按这种语言切词以后，有几个中日文字落在不认识的词里（停用词、量词短语算认识）
    private static func unknownCharacters(_ raw: String, _ language: QueryLanguage, _ dict: LabelDictionary,
                                          _ glossary: Glossary) -> Int {
        var text = normalized(raw, language)
        _ = extractDates(from: &text, now: Date(), calendar: .current)
        var n = 0
        for run in scriptRuns(text) where run.isCJK {
            if language == .japanese {
                n += segmentJapanese(run.text, dict).filter { !isKnownJapanese($0, dict) }.reduce(0) { $0 + $1.count }
            } else {
                n += segmentChinese(run.text, dict, glossary: glossary)
                    .filter { !isKnown($0, dict, glossary: glossary) }.reduce(0) { $0 + $1.count }
            }
        }
        return n
    }

    /// 认识的词会被单独切出来：词典词、照片属性词、以及能翻成英文给 MobileCLIP 的常用词（红色、夜晚、骑…）
    static func isKnown(_ term: String, _ dict: LabelDictionary) -> Bool {
        dict.knowsChinese(term) || metaKeywords[term] != nil || PromptLexicon.english[term] != nil
    }

    /// 日文里认识的词：日文标签词典、照片属性词、日文常用词表
    static func isKnownJapanese(_ term: String, _ dict: LabelDictionary) -> Bool {
        dict.knowsJapanese(term) || metaKeywords[term] != nil || JapaneseLexicon.english[term] != nil
    }

    /// 分词时也认中英对照表里的词，但只认拆不成已知词的：「富士山」里的「富士」不认识，所以整体保留；
    /// 「骑自行车」能拆成「骑」+「自行车」，就照旧拆开，原有查询的理解不变
    static func isKnown(_ term: String, _ dict: LabelDictionary, glossary: Glossary) -> Bool {
        if isKnown(term, dict) { return true }
        guard term.count >= 2, glossary.english(for: term) != nil else { return false }
        return !splitsIntoKnownWords(term, dict)
    }

    /// term 能否整个切成已知词（词典词、照片属性词、常用词表里的词）
    private static func splitsIntoKnownWords(_ term: String, _ dict: LabelDictionary) -> Bool {
        let chars = Array(term)
        var reachable = [true] + Array(repeating: false, count: chars.count)
        for end in 1...chars.count {
            for start in 0..<end where reachable[start] && isKnown(String(chars[start..<end]), dict) {
                reachable[end] = true
                break
            }
        }
        return reachable[chars.count]
    }

    /// prefersJapanese：只有中日通用汉字的查询按日文理解（界面是日文时），见 QueryLanguage.detect
    static func parse(_ raw: String, dictionary: LabelDictionary, glossary: Glossary = .shared, now: Date = Date(),
                      calendar: Calendar = .current, prefersJapanese: Bool = false) -> [QueryTerm] {
        let language = Self.language(of: raw, dictionary: dictionary, glossary: glossary, prefersJapanese: prefersJapanese)
        var text = normalized(raw, language)
        var terms: [QueryTerm] = []
        terms += extractDates(from: &text, now: now, calendar: calendar)

        // 按标点/符号切成片段，片段内再按中日文/非中日文切分
        for run in scriptRuns(text) {
            let words: [String]
            if !run.isCJK {
                words = segmentLatin(run.text, dictionary)
            } else if language == .japanese {
                words = segmentJapanese(run.text, dictionary)
            } else {
                words = segmentChinese(run.text, dictionary, glossary: glossary)
            }
            terms += words.map { QueryTerm(text: $0, kind: .word) }
        }

        var seen = Set<QueryTerm>()
        return terms.filter { seen.insert($0).inserted }.map {
            QueryTerm(text: $0.text, kind: $0.kind, language: language)
        }
    }

    // MARK: - 整句翻译用的文本

    /// 开头的「帮我」「给我」「我想」只有后面跟着「找、搜、查、看」时才是套话（「给新娘打伞的男人」里的「给」不是）
    private static let leadingRequest = try! NSRegularExpression(pattern: "^请?(帮我|帮忙|给我|我想要?|我要)(?=[找搜查看])")
    /// 开头单独成词的「找」「搜索」「所有」不是画面内容（「搜救犬」「显示器」是完整的词，不受影响）
    private static let leadingFillers: Set<String> = [
        "请", "找", "找找", "找到", "找出", "找一下", "搜", "搜索", "搜一下", "查找", "看看", "一下", "所有", "全部", "的",
    ]
    private static let photoWords: Set<String> = ["照片", "图片", "相片", "图像", "图"]
    private static let trailingFillers: Set<String> = ["的", "拍", "拍的", "拍摄"]

    /// 查询里描述画面的那部分，给系统翻译整句译成英文用：
    /// 去掉日期表达式、removing 里的词（「截图」「收藏」这类照片属性）、开头的「帮我找」和结尾的「的照片」。
    /// 「黑白照片」里的「照片」前面没有「的」，是画面内容，不去掉。
    /// 地名表里的地名先换成表里的英文名（太平山顶夜景 → Victoria Peak 夜景），翻译时不会再被意译。
    /// 没剩下内容时返回空字符串
    static func descriptiveText(_ raw: String, removing words: [String] = [], now: Date = Date(),
                                calendar: Calendar = .current) -> String {
        var text = TextNormalizer.normalize(raw)
        _ = extractDates(from: &text, now: now, calendar: calendar)
        for w in words {
            if let r = text.range(of: w) { text.replaceSubrange(r, with: " ") }
        }
        text = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        if let m = leadingRequest.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
           let r = Range(m.range, in: text) {
            text.removeSubrange(r)
        }
        // 按词去掉开头和结尾的套话
        let tokenizer = NLTokenizer(unit: .word)
        tokenizer.string = text
        tokenizer.setLanguage(.simplifiedChinese)
        let ranges = tokenizer.tokens(for: text.startIndex..<text.endIndex)
        let tokens = ranges.map { String(text[$0]) }
        var first = 0, last = tokens.count - 1
        while first <= last {
            if leadingFillers.contains(tokens[first]) {
                first += 1
            } else if tokens[first] == "我", first < last, tokens[first + 1] == "的" {
                first += 2      // 「我的猫」→ 猫
            } else {
                break
            }
        }
        if last > first, photoWords.contains(tokens[last]), tokens[last - 1] == "的" { last -= 2 }   // 「的照片」
        while last >= first, trailingFillers.contains(tokens[last]) { last -= 1 }
        guard first <= last else { return "" }
        text = String(text[ranges[first].lowerBound..<ranges[last].upperBound])
        for name in PromptLexicon.placeNamesLongestFirst {
            text = text.replacingOccurrences(of: name, with: " \(PromptLexicon.placeNames[name] ?? name) ")
        }
        return text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    /// 开头的「私の」「うちの」：「私の猫」→ 猫
    private static let japaneseLeadingFiller = try! NSRegularExpression(
        pattern: "^(?:私|わたし|僕|ぼく|俺|自分|うち)の")
    /// 结尾的「の写真」「で撮った写真」「を探して」「を見せてください」这类套话（「家族写真」「白黒写真」里的「写真」也去掉，译文意思不变）
    private static let japaneseTrailingFiller = try! NSRegularExpression(
        pattern: "(?:の|で|に)?(?:撮った|撮影した)?(?:の)?(?:写真|画像|フォト|写メ)?(?:を|が)?"
            + "(?:探して|探す|さがして|見せて|みせて|見たい|検索して|検索)?(?:ください|下さい)?$")
    /// 去掉日期以后开头剩下的助词：「去年の京都」→「の京都」→「京都」
    private static let japaneseLeadingParticles = try! NSRegularExpression(pattern: "^(?:の|で|に|を|は|が|と|から)+")

    /// 日文查询里描述画面的那部分，给系统翻译（日语 → 英语）整句译成英文用。作用同 descriptiveText（那边是中文）：
    /// 去掉日期表达式、removing 里的词（スクショ、お気に入り这类照片属性）、开头的「私の」、结尾的「の写真」「を探して」。
    /// 地名表里的地名先换成表里的英文名。没剩下内容时返回空字符串
    static func descriptiveJapaneseText(_ raw: String, removing words: [String] = [], now: Date = Date(),
                                        calendar: Calendar = .current) -> String {
        var text = TextNormalizer.normalizeJapanese(raw)
        _ = extractDates(from: &text, now: now, calendar: calendar)
        for w in words {
            if let r = text.range(of: w) { text.replaceSubrange(r, with: " ") }
        }
        text = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        func strip(_ regex: NSRegularExpression) {
            if let m = regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
               let r = Range(m.range, in: text), !r.isEmpty {
                text.removeSubrange(r)
            }
        }
        strip(japaneseLeadingParticles)
        strip(japaneseLeadingFiller)
        strip(japaneseTrailingFiller)
        text = text.trimmingCharacters(in: .whitespaces)
        for name in JapaneseLexicon.placeNamesLongestFirst {
            text = text.replacingOccurrences(of: name, with: " \(JapaneseLexicon.placeNames[name] ?? name) ")
        }
        return text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    // MARK: - 日期

    /// 日期表达式的正则：只编译一次。每次检索会解析 1～2 次查询，原来每次解析都重新编译这 5 条
    private enum DatePatternKind {
        case yearMonth, yearMonthSeparator, yearOnly, monthOnly, yearLoose
    }

    private static let datePatterns: [(regex: NSRegularExpression, kind: DatePatternKind)] = [
        (try! NSRegularExpression(pattern: #"(\d{4})\s*年\s*(\d{1,2})\s*月份?"#), .yearMonth),
        (try! NSRegularExpression(pattern: #"(\d{4})[-./](\d{1,2})(?!\d)"#), .yearMonthSeparator),
        (try! NSRegularExpression(pattern: #"(\d{4})\s*年"#), .yearOnly),
        (try! NSRegularExpression(pattern: #"(?<!\d)(\d{1,2})\s*月份?"#), .monthOnly),
        (try! NSRegularExpression(pattern: #"(?<![\d.])((?:19|20)\d{2})(?![\d.])"#), .yearLoose),
    ]

    private static func extractDates(from text: inout String, now: Date, calendar: Calendar) -> [QueryTerm] {
        var out: [QueryTerm] = []
        func yearRange(_ y: Int) -> DateFilter? {
            guard let s = calendar.date(from: DateComponents(year: y, month: 1, day: 1)),
                  let e = calendar.date(byAdding: .year, value: 1, to: s) else { return nil }
            return .range(start: s, end: e)
        }
        func monthRange(_ y: Int, _ m: Int) -> DateFilter? {
            guard (1...12).contains(m), let s = calendar.date(from: DateComponents(year: y, month: m, day: 1)),
                  let e = calendar.date(byAdding: .month, value: 1, to: s) else { return nil }
            return .range(start: s, end: e)
        }
        func interval(_ c: Calendar.Component, offset: Int) -> DateFilter? {
            guard let ref = calendar.date(byAdding: c, value: offset, to: now),
                  let i = calendar.dateInterval(of: c, for: ref) else { return nil }
            return .range(start: i.start, end: i.end)
        }

        // 顺序很重要：先匹配更长的表达式（正则已经编译好，见 datePatterns）
        func filter(for kind: DatePatternKind, _ g: [String]) -> DateFilter? {
            switch kind {
            case .yearMonth, .yearMonthSeparator:
                guard let y = Int(g[1]), let m = Int(g[2]) else { return nil }
                return monthRange(y, m)
            case .yearOnly, .yearLoose:
                guard let y = Int(g[1]) else { return nil }
                return yearRange(y)
            case .monthOnly:
                guard let m = Int(g[1]), (1...12).contains(m) else { return nil }
                return .month(m)
            }
        }
        for (regex, kind) in Self.datePatterns {
            while let m = regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) {
                let groups = (0..<m.numberOfRanges).map { i -> String in
                    guard let r = Range(m.range(at: i), in: text) else { return "" }
                    return String(text[r])
                }
                if let f = filter(for: kind, groups) {
                    out.append(QueryTerm(text: groups[0].trimmingCharacters(in: .whitespaces), kind: .date(f)))
                }
                text.replaceSubrange(Range(m.range, in: text)!, with: " ")
            }
        }

        // 中文、英文、日文。日文只收汉字写法和不易误配的假名写法：「きょう」会出现在「きょうと」（京都）里
        let relative: [([String], DateFilter?)] = [
            (["今天", "今日", "today", "本日"], interval(.day, offset: 0)),
            (["昨天", "昨日", "yesterday"], interval(.day, offset: -1)),
            (["前天", "一昨日", "おととい"], interval(.day, offset: -2)),
            (["本周", "这周", "这星期", "这个星期", "本星期", "this week", "今週"], interval(.weekOfYear, offset: 0)),
            (["上周", "上星期", "上个星期", "last week", "先週"], interval(.weekOfYear, offset: -1)),
            (["本月", "这个月", "this month", "今月"], interval(.month, offset: 0)),
            (["上个月", "上月", "last month", "先月"], interval(.month, offset: -1)),
            (["今年", "this year"], interval(.year, offset: 0)),
            (["去年", "last year", "昨年"], interval(.year, offset: -1)),
            (["前年", "一昨年", "おととし"], interval(.year, offset: -2)),
        ]
        // 长的先匹配：「一昨日」里有「昨日」，「一昨年」里有「昨年」
        let pairs = relative.flatMap { words, filter in words.map { ($0, filter) } }
            .sorted { $0.0.count > $1.0.count }
        for (w, filter) in pairs {
            guard let filter, text.contains(w) else { continue }
            text = text.replacingOccurrences(of: w, with: " ")
            out.append(QueryTerm(text: w, kind: .date(filter)))
        }
        return out
    }

    // MARK: - 切分

    struct Run { var isCJK: Bool; var text: String }

    /// 按文字体系切分：连续中文为一段，连续字母/数字/空格为一段，其它符号作分隔
    static func scriptRuns(_ s: String) -> [Run] {
        var runs: [Run] = []
        var current: Run?
        func flush() {
            if let c = current, !c.text.trimmingCharacters(in: .whitespaces).isEmpty { runs.append(c) }
            current = nil
        }
        for ch in s {
            let cjk = ch.unicodeScalars.allSatisfy { TextNormalizer.isCJK($0) }
            if cjk {
                if current?.isCJK != true { flush(); current = Run(isCJK: true, text: "") }
                current!.text.append(ch)
            } else if ch.isLetter || ch.isNumber || ch == " " || ch == "'" || ch == "-" {
                if current?.isCJK != false { flush(); current = Run(isCJK: false, text: "") }
                current!.text.append(ch)
            } else {
                flush()
            }
        }
        flush()
        return runs
    }

    /// 中文分词：整词命中词典 → 直接用；否则用 NLTokenizer 分词，再把相邻可组成词典词的片段合并
    static func segmentChinese(_ s: String, _ dict: LabelDictionary, glossary: Glossary = .shared) -> [String] {
        let isKnown: (String) -> Bool = { Self.isKnown($0, dict, glossary: glossary) }
        if isKnown(s) { return [s] }
        // 地名表里的地名先整个切出来，两边剩下的照常分词。
        // 否则「太平山上」会被分成「太平」+「山上」，地名又被拆开逐词翻译
        for name in PromptLexicon.placeNamesLongestFirst {
            guard let r = s.range(of: name) else { continue }
            let before = String(s[..<r.lowerBound]), after = String(s[r.upperBound...])
            return (before.isEmpty ? [] : segmentChinese(before, dict, glossary: glossary)) + [name]
                + (after.isEmpty ? [] : segmentChinese(after, dict, glossary: glossary))
        }
        let tokenizer = NLTokenizer(unit: .word)
        tokenizer.string = s
        tokenizer.setLanguage(.simplifiedChinese)
        let tokens = tokenizer.tokens(for: s.startIndex..<s.endIndex).map { String(s[$0]) }

        // 贪心合并：如 "生日"+"蛋糕" → "生日蛋糕"
        var merged: [String] = []
        var i = 0
        while i < tokens.count {
            var best = 1
            var j = min(tokens.count, i + 4)
            while j > i + 1 {
                if isKnown(tokens[i..<j].joined()) { best = j - i; break }
                j -= 1
            }
            merged.append(tokens[i..<(i + best)].joined())
            i += best
        }

        // 认识的词单独成词；停用词作分隔；相邻的未知片段拼回一个词（如 萨摩+耶 → 萨摩耶）
        var out: [String] = []
        var unknown = ""
        func flushUnknown() {
            guard !unknown.isEmpty else { return }
            out += unknown.count >= 3 ? forwardMaxMatch(unknown, dict, glossary: glossary) : [unknown]
            unknown = ""
        }
        for t in merged {
            if isKnown(t) {
                flushUnknown()
                out.append(t)
            } else if stopWords.contains(t) {
                flushUnknown()
            } else {
                unknown += t
            }
        }
        flushUnknown()
        // 「两头」「三个」「一群」这类数量短语不当检索条件：它们没有英文、只能去图中文字里找，整句就没有图能完全匹配
        return out.filter { !$0.isEmpty && !stopWords.contains($0) && (isKnown($0) || !isCountingPhrase($0)) }
    }

    /// 日文分词：整段认识 → 直接用；地名先整个切出来；其余用 NLTokenizer（日文）分词，
    /// 相邻能组成已知词的片段合并（自転+車 → 自転車），助词和「写真」这类停用词作分隔，相邻的未知片段拼回一个词
    static func segmentJapanese(_ s: String, _ dict: LabelDictionary) -> [String] {
        let isKnown: (String) -> Bool = { Self.isKnownJapanese($0, dict) }
        if isKnown(s) { return [s] }
        for name in JapaneseLexicon.placeNamesLongestFirst {
            guard let r = s.range(of: name) else { continue }
            let before = String(s[..<r.lowerBound]), after = String(s[r.upperBound...])
            return (before.isEmpty ? [] : segmentJapanese(before, dict)) + [name]
                + (after.isEmpty ? [] : segmentJapanese(after, dict))
        }
        let tokenizer = NLTokenizer(unit: .word)
        tokenizer.string = s
        tokenizer.setLanguage(.japanese)
        let tokens = tokenizer.tokens(for: s.startIndex..<s.endIndex).map { String(s[$0]) }

        var merged: [String] = []
        var i = 0
        while i < tokens.count {
            var best = 1
            var j = min(tokens.count, i + 4)
            while j > i + 1 {
                if isKnown(tokens[i..<j].joined()) { best = j - i; break }
                j -= 1
            }
            merged.append(tokens[i..<(i + best)].joined())
            i += best
        }

        var out: [String] = []
        var unknown = ""
        func flushUnknown() {
            if !unknown.isEmpty { out.append(unknown); unknown = "" }
        }
        for t in merged {
            if isKnown(t) {
                flushUnknown()
                out.append(t)
            } else if JapaneseLexicon.stopWords.contains(t) {
                flushUnknown()
            } else {
                unknown += t
            }
        }
        flushUnknown()
        // 「二匹」「三人」这类数量短语不当检索条件（整句翻译时它们还在译文里）
        return out.filter { !$0.isEmpty && !JapaneseLexicon.stopWords.contains($0)
            && (isKnown($0) || !JapaneseLexicon.isCountingPhrase($0)) }
    }

    /// 正向最大匹配，用于把较长的未知词拆出词典里认识的部分（剩余部分保留为未知词）
    private static func forwardMaxMatch(_ s: String, _ dict: LabelDictionary, glossary: Glossary) -> [String] {
        let chars = Array(s)
        var out: [String] = []
        var unknown = ""
        var i = 0
        var knownChars = 0
        while i < chars.count {
            var matched: String?
            var len = min(max(dict.maxChineseKeyLength, min(glossary.maxKeyLength, 8)), chars.count - i)
            while len >= 2 {
                let cand = String(chars[i..<(i + len)])
                if isKnown(cand, dict, glossary: glossary) { matched = cand; break }
                len -= 1
            }
            if let m = matched {
                if !unknown.isEmpty { out.append(unknown); unknown = "" }
                out.append(m); knownChars += m.count; i += m.count
            } else {
                unknown.append(chars[i]); i += 1
            }
        }
        if !unknown.isEmpty { out.append(unknown) }
        // 认识的部分太少就保持原词，交给语义扩展 / 联网翻译
        return knownChars * 2 >= chars.count ? out : [s]
    }

    /// 英文：按空格切词，合并成词典里的多词短语（如 birthday cake → birthday_cake）和照片属性短语（qr code、live photo）
    static func segmentLatin(_ s: String, _ dict: LabelDictionary) -> [String] {
        let words = s.split(separator: " ").map(String.init).filter { !$0.isEmpty }
        var out: [String] = []
        var i = 0
        while i < words.count {
            var taken = 1
            var j = min(words.count, i + 3)
            while j > i + 1 {
                let phrase = words[i..<j].joined(separator: " ")
                if dict.knowsEnglish(phrase) || metaKeywords[phrase] != nil { taken = j - i; break }
                j -= 1
            }
            let w = words[i..<(i + taken)].joined(separator: " ")
            if !stopWords.contains(w) {
                // 纯数字只在 ≥2 位时保留（可匹配图中文字，如金额、单号）
                if w.allSatisfy(\.isNumber) { if w.count >= 2 { out.append(w) } } else { out.append(w) }
            }
            i += taken
        }
        return out
    }
}
