import Foundation

/// 一个检索词被"理解"成了什么（用于界面展示，让用户知道为什么搜到这些图）
struct TermInterpretation: Sendable, Hashable, Identifiable {
    enum Via: Sendable, Hashable {
        case dictionary              // 内置词典
        case semantic                // 本机词向量近义词（iOS 自带，离线）
        case meta                    // 截图、收藏、人脸、二维码…
        case date                    // 日期
        case textOnly                // 只匹配图中文字
    }
    var id: String { term }
    let term: String
    let via: Via
    let labelNames: [String]        // 展示用的中文标签名（前几个）
    /// 这个词也由 MobileCLIP 的画面语义比对
    var bySemantic = false
}

struct SearchHit: Sendable, Identifiable, Hashable {
    let id: String
    let score: Float
    let matchedTerms: Int
    let reasons: [String]
    /// 与 MobileCLIP 描述的相似度（没有算过线时为 0）：得分相同时按它排
    var similarity: Float = 0
    /// 每个检索词除了最强的一路证据，其它几路（画面标签、画面语义、图中文字…）也对得上的分数，按检索词平均。
    /// 排序时加上 SearchOptions.agreementWeight 倍
    var support: Float = 0
}

/// 这次检索用到的某项识别，在一部分图片上没跑成（结果可能不全）
struct IncompleteAnalysis: Sendable, Hashable {
    let name: String    // 如 "人脸检测"
    let count: Int      // 没跑成的图片数
}

struct SearchOutcome: Sendable {
    let query: String
    let interpretations: [TermInterpretation]
    let hits: [SearchHit]
    let termCount: Int
    let fullMatchCount: Int
    /// 没有高置信度结果时，放宽阈值后得到的"可能相关"结果
    let isLowConfidence: Bool
    /// 检索依赖的识别没跑成的图片：让用户分清"没有"和"没检测成"
    let incomplete: [IncompleteAnalysis]
    /// 还没建好索引（或索引没能保存）的图片数：它们没有参与这次检索
    let pendingCount: Int
    /// 图片本身读取失败、一项识别都没做成的图片数
    let unreadableCount: Int
    /// 这次检索要看图中文字，但文字还在等建索引第二步识别的图片数
    var textPendingCount = 0
    /// 这次检索要看画面标签、人脸或二维码，但建索引的快速通道只算了向量、这几项还没识别的图片数（speed 会话加的）
    var visionPendingCount = 0
    /// 交给 MobileCLIP 比对画面的英文描述（没用到时为 nil）
    var semanticPrompt: String? = nil
    /// 这句描述是系统翻译整句译出来的（否则是逐词拼出来的，或者查询本来就是英文）
    var promptIsTranslated = false

    /// 同时符合全部检索词的结果（只有一个词时就是全部结果）
    var fullHits: [SearchHit] { hits.filter { $0.matchedTerms == termCount } }
    /// 主列表：有完全匹配时只放完全匹配；一张都没有时，放全部（都只符合部分条件）
    var primaryHits: [SearchHit] { fullMatchCount > 0 ? fullHits : hits }
    /// 有完全匹配时，只符合部分条件的结果默认收起（「骑自行车的人」不该列出所有有人的照片）
    var collapsedHits: [SearchHit] { fullMatchCount > 0 ? hits.filter { $0.matchedTerms < termCount } : [] }

    static func empty(_ q: String = "") -> SearchOutcome {
        SearchOutcome(query: q, interpretations: [], hits: [], termCount: 0, fullMatchCount: 0,
                      isLowConfidence: false, incomplete: [], pendingCount: 0, unreadableCount: 0)
    }
}

/// 检索时启用哪些信号。App 里全部启用；评测时关掉一部分做对比实验
struct SearchOptions: Sendable, Hashable {
    /// Vision 画面标签（中文词经词典映射到标签）
    var labels = true
    /// 图中文字：检索词本身出现在图里（以及文件名）
    var text = true
    /// 扩展：同义词跨语言匹配图中文字（发票 → RECEIPT），词典外的词用系统词向量找近义词
    var expansion = true
    /// MobileCLIP：描述与画面的语义相似度
    var semantic = true
    /// 画面语义过线：图片 ≥ 30 张时，相似度要比这次检索的平均高出多少个标准差
    var semanticMinZ: Float = SearchEngine.semanticMinZ
    /// 画面语义过线：最多比这次最像的那张低多少（nil 表示不限）
    var semanticMaxGap: Float? = SearchEngine.semanticMaxGap
    /// 多个词时，有独立识别依据（画面标签、人脸等）的词要单独再和画面比一次，过线的 z 门槛（nil 表示不逐词核对）
    var termCheckMinZ: Float? = SearchEngine.termCheckMinZ
    /// 逐词核对时的绝对相似度下限（比整句低：图里较小的东西单独比对，相似度本来就低）
    var termCheckMinSimilarity: Float = SearchEngine.termCheckMinSimilarity
    /// 整句描述匹配得很强（相似度 ≥ 这个值）时不再逐词核对（nil 表示总是核对）
    var termCheckBypassSimilarity: Float? = SearchEngine.termCheckBypassSimilarity
    /// 过线的 z 门槛随图库大小提高，让「纯属偶然」能过线的图大约保持在几张（semanticMinZ 是下限）
    var semanticAdaptiveZ = true
    /// 画面语义比对时扣掉「跟什么描述都有点像」的通用成分，扣多少（0 表示不扣，就是原来的算法），见 SearchEngine.genericCorrection
    var genericCorrection: Float = SearchEngine.genericCorrection
    /// 单个词的查询排序时，几路识别都对得上（比如画面标签认出是狗、画面语义也像狗）的分数加上这个倍数；
    /// 0 表示只看最强的一路，就是原来的算法。多个词的查询不加：描述一句话时，整句的画面语义比单个词的标签可靠
    var agreementWeight: Float = SearchEngine.agreementWeight

    static let all = SearchOptions()
}

/// 检索引擎：纯本机计算（不联网），输入索引记录 + 元数据，输出按相关度排序的结果
struct SearchEngine: Sendable {
    let dictionary: LabelDictionary
    let expander: SemanticExpander
    /// MobileCLIP 的文字编码；没有模型时为 nil，检索退回画面标签 + 图中文字
    let textEmbedder: (any TextEmbedder)?
    var options: SearchOptions
    /// 中英对照表：内置词表和标签词典都翻不了的中文词（富士山、东京塔…），靠它转成英文交给 MobileCLIP
    let glossary: Glossary
    /// MobileCLIP 描述向量里的通用成分（genericDirection(embedder:) 算出来的）；nil 表示不扣
    let genericDirection: [Float]?
    /// 只有中日通用汉字的查询（猫、写真、夜景）按日文理解：界面是日文时为 true。带假名的查询总是按日文理解
    let prefersJapanese: Bool
    /// 界面上显示标签名用的语言（检索本身不看它）
    let displayLanguage: AppLanguage

    /// MobileCLIP 相似度至少要到这个值才算匹配。依据：5 张测试图里对得上的图文最低 0.203、对不上的最高 0.134
    static let semanticMinSimilarity: Float = 0.18
    /// 图片较多时，相似度还要比这次检索的平均水平高出这么多个标准差。
    /// 原来是 1.5，等于每次都放进图库里相似度最高的 7% 左右，图库越大混进的不相关图越多。
    /// 2026-11-10 按 118 张评测集的诊断改成 2.5；图库更大时由 requiredZ 自动提高（COCO 的 5,000 张约为 3.1）
    static let semanticMinZ: Float = 2.5
    /// 门槛随图库大小提高时，让偶然过线的图期望约有这么多张；z 最高提到 semanticMaxZ
    static let semanticChanceMatches = 5.0
    static let semanticMaxZ: Float = 3.5
    /// 整句描述相似度达到这个值，就不再逐词核对
    static let termCheckBypassSimilarity: Float? = 0.25
    /// 与这次最像的那张图相比，相似度最多低多少才算匹配（nil 表示不限）。
    /// 在 COCO 上，z 3.0 加上这一条让单个物体查询显示的不相关图从 35% 降到 25%，找到的相关图从 76% 降到 72%
    static let semanticMaxGap: Float? = 0.10
    /// 多个词时逐词核对画面的 z 门槛和绝对相似度下限（低于整句的 0.18：图里较小的东西单独比对，相似度本来就低）
    static let termCheckMinZ: Float? = 1.5
    static let termCheckMinSimilarity: Float = 0.15
    /// 图片少于这个数时标准差不可靠，只看绝对相似度
    static let semanticMinSampleForZ = 30

    /// 标签置信度低于该值不算命中（Vision 低置信度标签噪声较大）
    static let labelThreshold: Float = 0.25
    /// 一个结果都没有时放宽到这个阈值，给出"可能相关"的结果
    static let fallbackThreshold: Float = 0.08
    static let ocrScore: Float = 0.8
    /// 只有一个汉字出现在图中文字里（搜「花」时菜单上的「花生」）是很弱的证据：排在画面语义匹配（最低 0.5）后面
    static let ocrSingleCharScore: Float = 0.45
    /// 日期词（如 2024）也去匹配图中文字（截图、票据上的日期），分数低于拍摄日期命中的 1.0，排在它们后面
    static let ocrDateScore: Float = 0.7
    static let ocrSynonymScore: Float = 0.65
    static let fileNameScore: Float = 0.6
    static let maxSynonymNeedles = 12

    init(dictionary: LabelDictionary = .shared, expander: SemanticExpander = .shared,
         textEmbedder: (any TextEmbedder)? = nil, options: SearchOptions = .all, glossary: Glossary = .shared,
         genericDirection: [Float]? = nil, displayLanguage: AppLanguage = .current, prefersJapanese: Bool? = nil) {
        self.dictionary = dictionary
        self.expander = expander
        self.textEmbedder = textEmbedder
        self.options = options
        self.glossary = glossary
        self.genericDirection = genericDirection
        self.displayLanguage = displayLanguage
        self.prefersJapanese = prefersJapanese ?? (displayLanguage == .japanese)
    }

    // MARK: - 扣掉通用成分（「万金油」图）

    /// 有些照片跟什么描述都有点像，不处理的话每次检索都容易混进来。原因是 MobileCLIP 的描述向量里有一大块是所有描述共有的
    /// （「一张照片」这类意思）：把一批通用描述的向量取平均，得到这个方向；比对时每张图的相似度
    /// 减去 λ ×（这张图和这个方向的相似度 − 这批图的平均），λ 就是这个值。
    /// 在 COCO 5,000 张上只看 MobileCLIP 的排序：中文物体查询 mAP 0.559 → 0.608，中文短语对应的图排第 1 的 29.3% → 31.0%。
    /// λ 取 0.5～1.25 结果都差不多，取中间的 0.75。
    /// 扣过的相似度用来排序和算相对门槛（z 值、和最像的那张差多少）；绝对门槛（至少 0.18 等）是按原始相似度定的，照旧看原始相似度
    static let genericCorrection: Float = 0.75
    /// 通用描述：Vision 标签名每隔这么多个取一个，拼成「a photo of 标签名」（约 130 条）。
    /// 在 COCO 上取 33 条到全部 1,303 条，结果几乎一样；130 条在 Mac 上编码约 0.3 秒
    static let genericPromptStride = 10

    /// 排序：几路识别互相印证的分数的倍数，见 SearchOptions.agreementWeight（数值由 COCO 上的对比定，见 eval/LOG.md）
    static let agreementWeight: Float = 0.5

    static func genericPrompts(dictionary: LabelDictionary) -> [String] {
        let labels = dictionary.allLabels.sorted()
        return stride(from: 0, to: labels.count, by: genericPromptStride).map {
            "a photo of " + dictionary.englishName(for: labels[$0])
        }
    }

    /// 通用成分的方向：通用描述向量的平均（不再缩放成单位向量）。一半以上编码不出来时返回 nil，检索就不扣
    static func genericDirection(embedder: any TextEmbedder, dictionary: LabelDictionary = .shared) -> [Float]? {
        let prompts = genericPrompts(dictionary: dictionary)
        var sum: [Float] = []
        var n = 0
        for p in prompts {
            guard let v = embedder.embed(text: p), !v.isEmpty else { continue }
            if sum.isEmpty { sum = [Float](repeating: 0, count: v.count) }
            guard v.count == sum.count else { continue }
            for k in v.indices { sum[k] += v[k] }
            n += 1
        }
        guard n > 0, n * 2 >= prompts.count else { return nil }
        return sum.map { $0 / Float(n) }
    }

    /// 一张图与描述向量的相似度：raw 是原始的余弦相似度，adjusted 是扣掉通用成分以后的（没扣时两者相同）
    struct Similarity: Sendable {
        let id: String
        let raw: Float
        var adjusted: Float
    }

    /// 每张有向量的图与描述向量的相似度（按 ids 的顺序，没有向量的图不在里面）。
    /// 有通用成分的方向、而且 options.genericCorrection > 0 时，adjusted 扣掉通用成分，见 genericCorrection
    func similarities(to query: [Float], ids: [String], records: [String: ImageRecord], modelID: String) -> [Similarity] {
        let direction = options.genericCorrection > 0 ? genericDirection : nil
        var sims: [Similarity] = []
        var generic: [Float] = []
        sims.reserveCapacity(ids.count)
        for id in ids {
            guard let r = records[id], r.clipModel == modelID, let e = r.clipEmbedding else { continue }
            let s = MobileCLIP.similarity(e, query)
            sims.append(Similarity(id: id, raw: s, adjusted: s))
            if let direction { generic.append(MobileCLIP.similarity(e, direction)) }
        }
        if !generic.isEmpty {
            let mean = generic.reduce(0, +) / Float(generic.count)
            let lambda = options.genericCorrection
            for i in sims.indices { sims[i].adjusted -= lambda * (generic[i] - mean) }
        }
        return sims
    }

    /// 一张图与描述的语义匹配：分数（0.5～1）、扣掉通用成分后的相似度（排序和显示用）和原始相似度（绝对门槛用）
    struct SemanticMatch: Sendable {
        let score: Float
        let similarity: Float
        var raw: Float

        init(score: Float, similarity: Float, raw: Float? = nil) {
            self.score = score
            self.similarity = similarity
            self.raw = raw ?? similarity
        }
    }

    struct Needle: Sendable {
        /// 去图中文字里找的写法（和图中文字一样归一化过）
        let text: String
        let isCJK: Bool
        /// 界面上显示的写法：日文检索词要先转成和图中文字一样的写法才能匹配（東京 → 东京），显示时用原来的
        let display: String

        init(text: String, isCJK: Bool, display: String? = nil) {
            self.text = text
            self.isCJK = isCJK
            self.display = display ?? text
        }
    }

    struct TermPlan {
        let term: String
        /// 这个词按中文还是日文理解（英文单词不分，跟着整条查询）
        var language: QueryLanguage = .chinese
        var labels: [String: Float] = [:]
        /// 打分时的遍历顺序：权重高的在前；同分时优先显示名与检索词相同的标签（猫 而不是 猫科）
        var orderedLabels: [(label: String, weight: Float)] = []
        var metas: [(MetaPredicate, Float)] = []
        var date: DateFilter?
        var ocrNeedle: Needle?
        var synonymNeedles: [Needle] = []
        var via: TermInterpretation.Via = .textOnly
        /// 词典里直接查到的标签（与是否启用画面标签无关，用来给 MobileCLIP 翻译）
        var dictionaryLabels: [WeightedLabel] = []
        /// 放进 MobileCLIP 描述时的英文；转不成英文的中文词为 nil
        var promptWord: String?
        /// 含相册属性（截图、收藏…）或来源条件：只按记录判断，不进 MobileCLIP 描述
        var hasLibraryAttribute: Bool { metas.contains { $0.0.isLibraryAttribute } }
        /// 有独立的识别依据（词典直接对应的画面标签、人脸 / 二维码等检测）：多个词时，这个词要有自己的证据才算命中。
        /// 只看词典里的正式同义词（权重 1）：扩展猜的、复合标签拆出来的部件（red_wine 里的 red）、「相关词」都不算
        var hasIndependentDetector: Bool { dictionaryLabels.contains { $0.weight >= 1.0 } || !metas.isEmpty }
    }

    // MARK: - 理解检索词

    func plan(for query: String, now: Date = Date(), calendar: Calendar = .current) -> [TermPlan] {
        QueryParser.parse(query, dictionary: dictionary, glossary: glossary, now: now, calendar: calendar,
                          prefersJapanese: prefersJapanese).map { term -> TermPlan in
            var p = makePlan(term)
            p.orderedLabels = p.labels.map { (label: $0.key, weight: $0.value) }.sorted { a, b in
                if a.weight != b.weight { return a.weight > b.weight }
                return preferredLabel(a.label, over: b.label, term: p.term, language: p.language)
            }
            p.promptWord = promptWord(for: p)
            return p
        }
    }

    /// 同分时优先名字与检索词相同的标签（猫 而不是 猫科），再优先名字短的。日文检索词比日文名，其余比中文名
    private func preferredLabel(_ a: String, over b: String, term: String, language: QueryLanguage = .chinese) -> Bool {
        let an = dictionary.name(for: a, in: language), bn = dictionary.name(for: b, in: language)
        if (an == term) != (bn == term) { return an == term }
        return an.count != bn.count ? an.count < bn.count : a < b
    }

    /// 有 MobileCLIP 时，常用词表或中英对照表里有英文的词（菜单、下雨、富士山）交给画面语义比对，
    /// 不再拆字或找近义词去猜标签：「菜单」拆出「菜」会匹配食物，「富士山」拆出「山」会匹配所有的山
    private func lexiconLeadsToSemantic(_ t: String, language: QueryLanguage = .chinese) -> Bool {
        guard options.semantic && textEmbedder != nil else { return false }
        if language == .japanese { return JapaneseLexicon.english[t] != nil }
        return PromptLexicon.english[t] != nil || glossary.english(for: t) != nil
    }

    /// 这个词放进 MobileCLIP 描述时的英文：英文词原样；中文词先查常用词表，再取词典里的标签名。
    /// 日期和相册属性（截图、收藏、自拍等）只按各自的条件判断，不进描述；人脸、二维码这类画面内容照常进描述
    private func promptWord(for p: TermPlan) -> String? {
        guard p.date == nil, !p.hasLibraryAttribute else { return nil }
        if !TextNormalizer.containsCJK(p.term) { return p.term }
        let lexicon = p.language == .japanese ? JapaneseLexicon.english[p.term] : PromptLexicon.english[p.term]
        if let lexicon { return lexicon }
        let best = p.dictionaryLabels.filter { $0.weight >= 1.0 }
            .min { preferredLabel($0.label, over: $1.label, term: p.term, language: p.language) }
        if let best { return dictionary.englishName(for: best.label) }
        // 中文词最后查中英对照表（富士山 → Mt. Fuji）。日文词没有对照表，交给系统翻译（见 textForTranslation）
        return p.language == .chinese ? glossary.english(for: p.term) : nil
    }

    /// 词数达到这个数，就算每个词都有现成的英文，也整句翻译：词和词的关系（谁在做什么、在哪里、有几个）逐词拼不出来。
    /// 在 COCO 的 300 条中文短语上，取 3 和取 4 相比，对应的图排进前 5 名的从 52.0% 到 53.3%，其它评测结果不变
    static let sentenceTranslationMinTerms = 3

    /// 要交给系统翻译整句译成英文的中文：查询里描述画面的部分（不含日期和「截图」「收藏」这类照片属性）。
    /// 不需要整句翻译时为 nil，照旧逐词拼描述：
    /// - 没有 MobileCLIP，或者查询里没有中文；
    /// - 只有一个词，而且逐词能翻出英文：系统翻译单个词没有上下文，容易翻错（「汉堡」→ Hamburg，「建筑」→ Construct）；
    /// - 两个词，每个词在常用词表或标签词典里都有专门挑好的英文（「红色的汽车」「骑自行车的人」）。
    /// 其余的整句翻译：有词逐词翻不出来、有词的英文只来自中英对照表（「小花」→ popular young actress）、或者有三个词以上
    func textForTranslation(_ query: String, now: Date = Date(), calendar: Calendar = .current) -> String? {
        translationRequest(for: query, now: now, calendar: calendar)?.text
    }

    /// 交给系统翻译的文字和它的语言（中文、日文分别用各自的翻译语言），规则见 textForTranslation
    func translationRequest(for query: String, now: Date = Date(),
                            calendar: Calendar = .current) -> (text: String, language: QueryLanguage)? {
        guard options.semantic, textEmbedder != nil, TextNormalizer.containsCJK(query) else { return nil }
        let plans = plan(for: query, now: now, calendar: calendar)
        let descriptive = plans.filter { $0.date == nil && !$0.hasLibraryAttribute }
        guard !descriptive.isEmpty else { return nil }
        if descriptive.count == 1 {
            guard descriptive[0].promptWord == nil else { return nil }
        } else if descriptive.count < Self.sentenceTranslationMinTerms, descriptive.allSatisfy(hasCuratedEnglish) {
            return nil
        }
        let language = plans[0].language   // 整条查询的语言（每个词都一样）
        let attributes = plans.filter(\.hasLibraryAttribute).map(\.term)
        let text = language == .japanese
            ? QueryParser.descriptiveJapaneseText(query, removing: attributes, now: now, calendar: calendar)
            : QueryParser.descriptiveText(query, removing: attributes, now: now, calendar: calendar)
        return TextNormalizer.containsCJK(text) ? (text, language) : nil
    }

    /// 这个词的英文是专门为找图挑好的：本来就是英文、在常用词表里、或者直接对应一个画面标签。
    /// 只在中英对照表里查得到的不算（对照表每个词只留一个释义，不一定是找图时的意思）
    private func hasCuratedEnglish(_ p: TermPlan) -> Bool {
        let lexicon = p.language == .japanese ? JapaneseLexicon.english[p.term] : PromptLexicon.english[p.term]
        return !TextNormalizer.containsCJK(p.term) || lexicon != nil || p.dictionaryLabels.contains { $0.weight >= 1.0 }
    }

    /// 系统翻译出来的英文整理成描述：去掉两头的标点和开头的「a photo of」。
    /// 没有内容、或者还夹着中文（没翻出来）时返回 nil，检索退回逐词翻译
    static func cleanedTranslation(_ raw: String?) -> String? {
        guard let raw, !TextNormalizer.containsCJK(raw) else { return nil }
        var t = raw.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            .trimmingCharacters(in: .punctuationCharacters.union(.whitespaces))
        for prefix in ["a photo of ", "photo of ", "photos of ", "a picture of ", "picture of ", "pictures of ",
                       "an image of ", "image of ", "images of "] where t.lowercased().hasPrefix(prefix) {
            t = String(t.dropFirst(prefix.count))
            break
        }
        return t.isEmpty ? nil : t
    }

    /// 给 MobileCLIP 的英文描述。有系统翻译的整句译文时直接用它；
    /// 全英文且不含日期的查询直接用原文（去掉 screenshot、favorite 这类照片属性词）；
    /// 否则把能转成英文的词按原顺序拼起来
    func semanticPrompt(for plans: [TermPlan], query: String, translation: String? = nil) -> String? {
        if let translation { return "a photo of " + translation }
        if isWholeEnglish(plans, query: query) {
            var words = query.lowercased().split(whereSeparator: \.isWhitespace).map(String.init)
            let attributes = plans.filter(\.hasLibraryAttribute).map { $0.term.lowercased().split(separator: " ").map(String.init) }
            if !attributes.isEmpty {
                // 去掉 screenshot、live photo 这类照片属性（可能是几个词的短语），以及去掉以后留在两头的 of、with…
                words = words.map { $0.trimmingCharacters(in: .punctuationCharacters) }.filter { !$0.isEmpty }
                for attribute in attributes where !attribute.isEmpty && words.count >= attribute.count {
                    if let start = (0...(words.count - attribute.count))
                        .first(where: { Array(words[$0..<($0 + attribute.count)]) == attribute }) {
                        words.removeSubrange(start..<(start + attribute.count))
                    }
                }
                while let first = words.first, QueryParser.stopWords.contains(first) { words.removeFirst() }
                while let last = words.last, QueryParser.stopWords.contains(last) { words.removeLast() }
            }
            return words.isEmpty ? nil : "a photo of " + words.joined(separator: " ")
        }
        let words = plans.compactMap(\.promptWord)
        // 介词短语放到后面，更像英文：「夜晚的城市」→ city at night，「下雨的街道」→ street in the rain
        let isPhrase: (String) -> Bool = { w in ["at ", "in ", "on ", "under ", "with ", "by ", "during "].contains { w.hasPrefix($0) } }
        let ordered = words.filter { !isPhrase($0) } + words.filter(isPhrase)
        return ordered.isEmpty ? nil : "a photo of " + ordered.joined(separator: " ")
    }

    private func isWholeEnglish(_ plans: [TermPlan], query: String) -> Bool {
        !TextNormalizer.containsCJK(query) && !plans.contains { $0.date != nil }
    }

    /// 哪些检索词被描述覆盖（这些词可以由画面语义匹配来满足；日期、属性等仍要各自满足）。
    /// 整句翻译时，描述画面的词都在译文里，包括逐词翻译时翻不出来的词
    private func coveredTerms(_ plans: [TermPlan], query: String, translated: Bool = false) -> [Bool] {
        let whole = translated || isWholeEnglish(plans, query: query)
        return plans.map { whole ? ($0.date == nil && !$0.hasLibraryAttribute) : $0.promptWord != nil }
    }

    private func makePlan(_ term: QueryTerm) -> TermPlan {
        switch term.kind {
        case .date(let f):
            var p = TermPlan(term: term.text)
            p.language = term.language
            p.date = f
            p.via = .date
            let compact = term.text.filter { !$0.isWhitespace }
            p.ocrNeedle = Needle(text: compact, isCJK: TextNormalizer.containsCJK(compact))
            return p
        case .word:
            return planWord(term.text, language: term.language)
        }
    }

    private func planWord(_ t: String, language: QueryLanguage = .chinese) -> TermPlan {
        var p = TermPlan(term: t)
        p.language = language
        let isCJK = TextNormalizer.containsCJK(t)
        if options.text {
            if isCJK {
                // 日文检索词没做繁转简，匹配图中文字前转成和图中文字一样的写法（東京駅 → 东京駅）
                p.ocrNeedle = Needle(text: language == .japanese ? TextNormalizer.normalize(t) : t, isCJK: true, display: t)
            } else if t.count >= 2 {
                p.ocrNeedle = Needle(text: t, isCJK: false)
            }
        }

        func merge(_ hits: [WeightedLabel], scale: Float = 1) {
            for h in hits { p.labels[h.label] = max(p.labels[h.label] ?? 0, h.weight * scale) }
        }

        if let meta = QueryParser.metaKeywords[t] {
            p.metas.append(meta)
            p.via = .meta
        }

        var direct: [WeightedLabel] = []
        if isCJK && language == .japanese {
            direct = dictionary.lookupJapanese(t)
            if options.labels {
                if !direct.isEmpty {
                    merge(direct)
                    if p.metas.isEmpty { p.via = .dictionary }
                } else if options.expansion && !lexiconLeadsToSemantic(t, language: .japanese) {
                    // 包含词典里的词，如「黒猫」包含「猫」。日文没有系统词向量，不找近义词
                    if let sub = longestKnownJapaneseSubstring(of: t) {
                        merge(dictionary.lookupJapanese(sub), scale: sub.count >= 2 ? 0.8 : 0.6)
                    }
                    if !p.labels.isEmpty && p.metas.isEmpty { p.via = .semantic }
                }
            }
        } else if isCJK {
            direct = dictionary.lookupChinese(t)
            if options.labels {
                if !direct.isEmpty {
                    merge(direct)
                    if p.metas.isEmpty { p.via = .dictionary }
                } else if options.expansion && !lexiconLeadsToSemantic(t) {
                    // 1) 包含词典里的词，如「小猫咪」包含「猫咪」
                    if let sub = longestKnownSubstring(of: t) {
                        merge(dictionary.lookupChinese(sub), scale: sub.count >= 2 ? 0.8 : 0.6)
                    }
                    // 2) 本机词向量近义词，如「喵星人」→「猫咪」
                    if p.labels.isEmpty {
                        for (neighbor, d) in expander.chineseNeighbors(of: t, where: { dictionary.knowsChinese($0) }) {
                            merge(dictionary.lookupChinese(neighbor), scale: SemanticExpander.weight(forDistance: d))
                        }
                    }
                    // 3) 仍然没有：只在图中文字里查找这个词
                    if !p.labels.isEmpty && p.metas.isEmpty { p.via = .semantic }
                }
            }
        } else {
            direct = dictionary.lookupEnglish(t)
            if options.labels {
                for (label, w) in englishLabels(for: t, useNeighbors: options.expansion) {
                    p.labels[label] = max(p.labels[label] ?? 0, w)
                }
                if !p.labels.isEmpty && p.metas.isEmpty { p.via = direct.isEmpty ? .semantic : .dictionary }
            }
        }
        p.dictionaryLabels = direct

        // 同义词也去匹配图中文字（跨语言）：收据 → 小票/发票/receipt，invoice → 发票。
        // 日文检索词再加上日文同义词（レシート → 領収書），转成和图中文字一样的写法
        if options.text && options.expansion {
            var seen: Set<String> = [t]
            for hit in direct.sorted(by: { $0.weight > $1.weight }) where hit.weight >= 1.0 {
                var synonyms = dictionary.textSynonyms(for: hit.label).map { (text: $0, display: $0) }
                if language == .japanese {
                    synonyms = dictionary.japaneseTextSynonyms(for: hit.label)
                        .map { (text: TextNormalizer.normalize($0), display: $0) } + synonyms
                }
                for s in synonyms where !seen.contains(s.text) {
                    seen.insert(s.text)
                    p.synonymNeedles.append(Needle(text: s.text, isCJK: TextNormalizer.containsCJK(s.text), display: s.display))
                    if p.synonymNeedles.count >= Self.maxSynonymNeedles { break }
                }
                if p.synonymNeedles.count >= Self.maxSynonymNeedles { break }
            }
        }
        return p
    }

    /// 英文词/短语 → 标签：先查词典（含复数还原），查不到再用英文词向量找近义词
    func englishLabels(for text: String, useNeighbors: Bool = true) -> [String: Float] {
        let normalized = normalizeEnglish(text)
        var out: [String: Float] = [:]
        let whole = dictionary.lookupEnglish(normalized)
        if !whole.isEmpty { return merged(whole) }
        for w in normalized.split(separator: " ").map(String.init) where !QueryParser.stopWords.contains(w) {
            out.merge(singleEnglishWord(w, useNeighbors: useNeighbors), uniquingKeysWith: max)
        }
        return out
    }

    private func singleEnglishWord(_ w: String, useNeighbors: Bool) -> [String: Float] {
        let hits = dictionary.lookupEnglish(w)
        if !hits.isEmpty { return merged(hits) }
        guard useNeighbors else { return [:] }
        var out: [String: Float] = [:]
        for (neighbor, d) in expander.englishNeighbors(of: w, where: { dictionary.knowsEnglish($0) }) {
            out.merge(merged(dictionary.lookupEnglish(neighbor), scale: SemanticExpander.weight(forDistance: d)),
                      uniquingKeysWith: max)
        }
        return out
    }

    private func merged(_ hits: [WeightedLabel], scale: Float = 1) -> [String: Float] {
        var out: [String: Float] = [:]
        for h in hits { out[h.label] = max(out[h.label] ?? 0, h.weight * scale) }
        return out
    }

    private func normalizeEnglish(_ text: String) -> String {
        text.lowercased()
            .replacingOccurrences(of: "-", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters))
    }

    private func longestKnownSubstring(of s: String) -> String? {
        let chars = Array(s)
        guard chars.count > 1 else { return nil }
        for len in stride(from: min(chars.count - 1, dictionary.maxChineseKeyLength), through: 1, by: -1) {
            for start in 0...(chars.count - len) {
                let sub = String(chars[start..<(start + len)])
                if dictionary.knowsChinese(sub) { return sub }
            }
        }
        return nil
    }

    /// 日文词里认识的最长一段（至少一个汉字，或两个字以上）：「黒猫」→「猫」
    private func longestKnownJapaneseSubstring(of s: String) -> String? {
        let chars = Array(s)
        guard chars.count > 1 else { return nil }
        for len in stride(from: min(chars.count - 1, dictionary.maxJapaneseKeyLength), through: 1, by: -1) {
            for start in 0...(chars.count - len) {
                let sub = String(chars[start..<(start + len)])
                if len == 1, !sub.unicodeScalars.allSatisfy(JapaneseText.isHan) { continue }   // 单个假名不算
                if dictionary.knowsJapanese(sub) { return sub }
            }
        }
        return nil
    }

    func interpretations(of plans: [TermPlan], covered: [Bool]? = nil) -> [TermInterpretation] {
        plans.enumerated().map { k, p in
            let names = p.labels.sorted { $0.value > $1.value }.map { dictionary.localizedName(for: $0.key, in: displayLanguage) }
            var unique: [String] = []
            for n in names where !unique.contains(n) && n != p.term { unique.append(n) }
            var shown = Array(unique.prefix(4))
            for (m, _) in p.metas where !shown.contains(m.title) && m.title != p.term { shown.insert(m.title, at: 0) }
            return TermInterpretation(term: p.term, via: p.via, labelNames: shown, bySemantic: covered?[k] ?? false)
        }
    }

    // MARK: - 打分排序

    /// translation：系统翻译对 textForTranslation(query) 给出的整句译文；没有时为 nil，照旧逐词拼描述
    func search(query: String, ids: [String], records: [String: ImageRecord], metas: [String: ImageMeta],
                translation: String? = nil, now: Date = Date(), calendar: Calendar = .current) -> SearchOutcome {
        let plans = plan(for: query, now: now, calendar: calendar)
        guard !plans.isEmpty else { return .empty(query) }

        // MobileCLIP：描述与画面的语义相似度
        let translated = Self.cleanedTranslation(translation)
        var prompt: String?
        var semantic: [String: SemanticMatch] = [:]
        if options.semantic, textEmbedder != nil, let p = semanticPrompt(for: plans, query: query, translation: translated) {
            prompt = p
            semantic = semanticMatches(prompt: p, ids: ids, records: records)
        }
        let covered = prompt == nil ? plans.map { _ in false }
                                    : coveredTerms(plans, query: query, translated: translated != nil)
        let checks = termChecks(plans, covered: covered, ids: ids, records: records)

        var hits = rank(plans, covered: covered, semantic: semantic, termChecks: checks, ids: ids, records: records,
                        metas: metas, threshold: Self.labelThreshold, calendar: calendar)
        var lowConfidence = false
        if hits.isEmpty {
            hits = rank(plans, covered: covered, semantic: semantic, termChecks: checks, ids: ids, records: records,
                        metas: metas, threshold: Self.fallbackThreshold, calendar: calendar)
            lowConfidence = !hits.isEmpty
        }
        let full = hits.filter { $0.matchedTerms == plans.count }.count
        let cov = coverage(for: plans, ids: ids, records: records,
                           semanticModel: prompt == nil ? nil : textEmbedder?.modelID)
        return SearchOutcome(query: query, interpretations: interpretations(of: plans, covered: covered), hits: hits,
                             termCount: plans.count, fullMatchCount: full, isLowConfidence: lowConfidence,
                             incomplete: cov.incomplete, pendingCount: cov.pending, unreadableCount: cov.unreadable,
                             textPendingCount: cov.textPending, visionPendingCount: cov.visionPending,
                             semanticPrompt: prompt, promptIsTranslated: prompt != nil && translated != nil)
    }

    /// 评测用（第 0 轮「只用 MobileCLIP」）：把每张有向量的图按与描述的相似度从高到低全部列出，不设门槛，
    /// 和评测程序的方案 E 一样。查询翻不成英文描述时没有结果
    func rankBySimilarity(query: String, ids: [String], records: [String: ImageRecord],
                          translation: String? = nil, now: Date = Date(), calendar: Calendar = .current) -> SearchOutcome {
        let pending = ids.filter { records[$0] == nil }.count
        let translated = Self.cleanedTranslation(translation)
        guard let embedder = textEmbedder,
              let prompt = semanticPrompt(for: plan(for: query, now: now, calendar: calendar), query: query,
                                          translation: translated),
              let v = embedder.embed(text: prompt) else {
            return SearchOutcome(query: query, interpretations: [], hits: [], termCount: 1, fullMatchCount: 0,
                                 isLowConfidence: false, incomplete: [], pendingCount: pending, unreadableCount: 0)
        }
        let missing = ids.filter { id in
            records[id].map { $0.clipModel != embedder.modelID || $0.clipEmbedding == nil } ?? false
        }.count
        var hits = similarities(to: v, ids: ids, records: records, modelID: embedder.modelID).map { s in
            SearchHit(id: s.id, score: s.adjusted, matchedTerms: 1,
                      reasons: [String(localized: "相似度 \(String(format: "%.3f", s.adjusted))")],   // 缩略图上放得下
                      similarity: s.adjusted)
        }
        hits.sort { $0.similarity > $1.similarity }
        return SearchOutcome(query: query, interpretations: [], hits: hits, termCount: 1, fullMatchCount: hits.count,
                             isLowConfidence: false,
                             incomplete: missing > 0
                                ? [IncompleteAnalysis(name: String(localized: "画面语义比对"), count: missing)] : [],
                             pendingCount: pending, unreadableCount: 0, semanticPrompt: prompt,
                             promptIsTranslated: translated != nil)
    }

    /// 每张有向量的图与描述的相似度，换算成分数；不够格的不出现在结果里
    func semanticMatches(prompt: String, ids: [String], records: [String: ImageRecord]) -> [String: SemanticMatch] {
        let n = ids.count
        let z = options.semanticAdaptiveZ ? Self.requiredZ(count: n, floor: options.semanticMinZ) : options.semanticMinZ
        return semanticMatches(prompt: prompt, ids: ids, records: records, minZ: z, maxGap: options.semanticMaxGap)
    }

    /// 图库越大，同样的 z 门槛能「纯属偶然」过线的图越多：按正态分布让偶然过线的图期望约 semanticChanceMatches 张，
    /// 不低于 floor、不高于 semanticMaxZ。118 张时取下限 2.5，1,000 张约 2.6，5,000 张约 3.1，2 万张约 3.5
    static func requiredZ(count: Int, floor: Float) -> Float {
        guard count > 0 else { return floor }
        let tail = min(0.5, semanticChanceMatches / Double(count))   // 要求 P(Z ≥ z) = tail
        var lo = 0.0, hi = 8.0
        for _ in 0..<60 {
            let mid = (lo + hi) / 2
            if 0.5 * erfc(mid / 2.0.squareRoot()) > tail { lo = mid } else { hi = mid }
        }
        return min(max(floor, Float(lo)), semanticMaxZ)
    }

    func semanticMatches(prompt: String, ids: [String], records: [String: ImageRecord],
                         minZ: Float, maxGap: Float?, minSimilarity: Float = semanticMinSimilarity) -> [String: SemanticMatch] {
        guard let embedder = textEmbedder, let query = embedder.embed(text: prompt) else { return [:] }
        let sims = similarities(to: query, ids: ids, records: records, modelID: embedder.modelID)
        guard !sims.isEmpty else { return [:] }
        // 相对门槛（z 值、和最像的那张差多少）和分数看扣过通用成分的相似度，绝对门槛看原始相似度
        let n = Float(sims.count)
        let mean = sims.reduce(0) { $0 + $1.adjusted } / n
        let std = (sims.reduce(0) { $0 + ($1.adjusted - mean) * ($1.adjusted - mean) } / n).squareRoot()
        // 「和最像的那张差多少」从过了绝对门槛的图里找最像的：扣过以后，原始相似度不够的图也可能排到最前面
        let best = sims.filter { $0.raw >= minSimilarity }.map(\.adjusted).max() ?? 0
        var out: [String: SemanticMatch] = [:]
        for s in sims {
            if let maxGap, s.adjusted < best - maxGap { continue }
            let score = Self.semanticScore(similarity: s.adjusted, raw: s.raw, mean: mean, std: std, count: sims.count,
                                           minZ: minZ, minSimilarity: minSimilarity)
            if score > 0 { out[s.id] = SemanticMatch(score: score, similarity: s.adjusted, raw: s.raw) }
        }
        return out
    }

    /// 相似度换算成分数（0 表示不算匹配）。绝对值要够；图片较多时还要明显高于这次检索的平均水平，
    /// 避免"泛泛有点像"的图都进来。刚过线是 0.5，相似度每高 0.12 封顶到 1。
    /// raw：原始相似度，绝对门槛看它（没给就看 similarity）；similarity 是扣过通用成分的，z 值和分数看它
    static func semanticScore(similarity s: Float, raw: Float? = nil, mean: Float, std: Float, count: Int,
                              minZ: Float = semanticMinZ, minSimilarity: Float = semanticMinSimilarity) -> Float {
        guard (raw ?? s) >= minSimilarity else { return 0 }
        if count >= semanticMinSampleForZ {
            guard std > 0.0001, (s - mean) / std >= minZ else { return 0 }
        }
        return 0.5 + 0.5 * min(1, max(0, (s - semanticMinSimilarity) / 0.12))
    }

    /// 检索词依赖哪些识别：标签 → 画面识别，图中文字 → 文字识别，人脸 / 二维码 / 条码 → 对应检测
    static func requiredAnalyses(for plans: [TermPlan]) -> RecordFlags {
        var need: RecordFlags = []
        for p in plans {
            if !p.labels.isEmpty { need.insert(.classifierUnavailable) }
            if p.ocrNeedle != nil || !p.synonymNeedles.isEmpty { need.insert(.textRecognitionFailed) }
            for (m, _) in p.metas {
                switch m {
                case .faces: need.insert(.faceDetectionFailed)
                case .qrCode, .barcode: need.insert(.barcodeDetectionFailed)
                case .hasText: need.insert(.textRecognitionFailed)
                default: break
                }
            }
        }
        return need
    }

    /// 这次检索覆盖得怎么样，四种情况分开数：
    /// 还没建好索引的（pending）、图片读取失败的（unreadable）、某项需要的识别没跑成的（incomplete）、
    /// 要看图中文字但文字还在等第二步识别的（textPending）
    private func coverage(for plans: [TermPlan], ids: [String], records: [String: ImageRecord], semanticModel: String?)
        -> (pending: Int, unreadable: Int, incomplete: [IncompleteAnalysis], textPending: Int, visionPending: Int) {
        let need = Self.requiredAnalyses(for: plans)
        var pending = 0, unreadable = 0, missingEmbedding = 0, textPending = 0, visionPending = 0
        var counts: [Int: Int] = [:]
        for id in ids {
            guard let r = records[id] else { pending += 1; continue }
            if r.flags.contains(.analysisFailed) { unreadable += 1; continue }
            if need.contains(.textRecognitionFailed), r.flags.contains(.textRecognitionPending) { textPending += 1 }
            // 快速通道只算了向量：要看画面标签、人脸、二维码的检索，这些图算「还没检查」，不是「没查到」
            if r.flags.contains(.visionPending), !need.isDisjoint(with: RecordFlags.visionPendingAnalyses) { visionPending += 1 }
            var missing = r.flags.intersection(need)
            // 只拿到小预览图的没做文字识别：要看图中文字时，算「没能完成文字识别」
            if need.contains(.textRecognitionFailed), r.flags.contains(.smallPreview) { missing.insert(.textRecognitionFailed) }
            if let m = semanticModel, !r.hasEmbedding(from: m) { missingEmbedding += 1 }
            guard !missing.isEmpty else { continue }
            for flag in RecordFlags.analysisItems where missing.contains(flag) {
                counts[flag.rawValue, default: 0] += 1
            }
        }
        var incomplete = RecordFlags.analysisItems.compactMap { flag in
            counts[flag.rawValue].map { IncompleteAnalysis(name: RecordFlags.analysisName(flag), count: $0) }
        }
        // 刚装上模型、还在补算向量时：这些图暂时只能按标签和文字匹配
        if missingEmbedding > 0 {
            incomplete.append(IncompleteAnalysis(name: String(localized: "画面语义比对"), count: missingEmbedding))
        }
        return (pending, unreadable, incomplete, textPending, visionPending)
    }

    /// 多个词时，有独立识别依据（画面标签、人脸等）的词要单独再和画面比一次：
    /// 不然「椅子 餐桌」这种组合，只像其中一样东西的图也会因为整句描述有点像而两个词都算命中。
    /// 颜色、「夜晚」这类没有独立识别依据的词，照旧由整句描述的匹配来满足
    private func termChecks(_ plans: [TermPlan], covered: [Bool], ids: [String],
                            records: [String: ImageRecord]) -> [Int: [String: SemanticMatch]] {
        guard let minZ = options.termCheckMinZ, covered.filter({ $0 }).count >= 2 else { return [:] }
        var out: [Int: [String: SemanticMatch]] = [:]
        for (k, p) in plans.enumerated() where covered[k] && p.hasIndependentDetector {
            guard let word = p.promptWord else { continue }
            out[k] = semanticMatches(prompt: "a photo of " + word, ids: ids, records: records, minZ: minZ, maxGap: nil,
                                     minSimilarity: options.termCheckMinSimilarity)
        }
        return out
    }

    /// covered[k]：第 k 个检索词是否被 MobileCLIP 的描述覆盖；被覆盖的词，画面语义匹配也算命中（取两者较高的分数）。
    /// termChecks[k]：这个词单独比对过线的图；有这一项时，画面语义匹配只对这些图算数
    private func rank(_ plans: [TermPlan], covered: [Bool], semantic: [String: SemanticMatch],
                      termChecks: [Int: [String: SemanticMatch]],
                      ids: [String], records: [String: ImageRecord], metas: [String: ImageMeta],
                      threshold: Float, calendar: Calendar) -> [SearchHit] {
        var hits: [SearchHit] = []
        for id in ids {
            let record = records[id]
            let meta = metas[id]
            let match = semantic[id]
            var matched = 0
            var total: Float = 0
            var reasons: [String] = []
            var support: Float = 0
            for (k, p) in plans.enumerated() {
                var e = evidence(p, id: id, record: record, meta: meta, threshold: threshold, calendar: calendar)
                if covered[k], let match,
                   termChecks[k].map({ $0[id] != nil }) ?? true
                    || options.termCheckBypassSimilarity.map({ match.raw >= $0 }) ?? false {
                    e.consider(.semantic, match.score,
                               String(localized: "画面语义相符 · 相似度 \(String(format: "%.2f", match.similarity))"))
                }
                if e.best > 0 {
                    matched += 1
                    total += e.best
                    support += e.support
                    if let reason = e.reason, !reasons.contains(reason) { reasons.append(reason) }
                }
            }
            if matched > 0 {
                hits.append(SearchHit(id: id, score: total / Float(plans.count), matchedTerms: matched, reasons: reasons,
                                      similarity: match?.similarity ?? 0, support: support / Float(plans.count)))
            }
        }
        // 排序：命中的检索词数量 → 平均得分（单个词的查询再加上几路识别互相印证的分）→ 画面语义相似度（语义分数封顶后靠它分高低）
        // → 时间新的在前（ids 已按时间倒序）
        let order = Dictionary(ids.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
        let weight = plans.count == 1 ? options.agreementWeight : 0
        hits.sort {
            if $0.matchedTerms != $1.matchedTerms { return $0.matchedTerms > $1.matchedTerms }
            let a = $0.score + weight * $0.support, b = $1.score + weight * $1.support
            if abs(a - b) > 0.0001 { return a > b }
            if $0.similarity != $1.similarity { return $0.similarity > $1.similarity }
            return (order[$0.id] ?? 0) < (order[$1.id] ?? 0)
        }
        return hits
    }

    /// 一个检索词在一张图上的证据。分好几路：画面标签、图中文字（含同义词和文件名）、相册属性和检测（截图、人脸…）、
    /// 拍摄日期、画面语义。打分和理由用最强的一项；support 是其它几路各自最好的分数加起来，排序时用来区分「几路都对得上」和「只有一路对得上」
    struct TermEvidence {
        enum Channel: Int, CaseIterable { case label, text, attribute, date, semantic }
        private(set) var best: Float = 0
        private(set) var reason: String?
        private var channels = [Float](repeating: 0, count: Channel.allCases.count)
        /// 除了最强的那一路，其它几路加起来
        var support: Float { channels.reduce(0, +) - (channels.max() ?? 0) }

        mutating func consider(_ channel: Channel, _ s: Float, _ r: @autoclosure () -> String) {
            channels[channel.rawValue] = max(channels[channel.rawValue], s)
            if s > best { best = s; reason = r() }
        }
    }

    private func evidence(_ p: TermPlan, id: String, record: ImageRecord?, meta: ImageMeta?,
                          threshold: Float, calendar: Calendar) -> TermEvidence {
        var e = TermEvidence()
        if let record {
            for (label, w) in p.orderedLabels {
                let c = record.confidence(of: label)
                if c >= threshold {
                    // 写明是"置信度"：这是 Vision 对画面内容的把握，不是搜索相关度
                    e.consider(.label, c * w, String(localized:
                        "\(dictionary.localizedName(for: label, in: displayLanguage)) · 置信度 \(Int((c * 100).rounded()))%"))
                }
            }
            var textFound = false
            if let needle = p.ocrNeedle, ocrContains(record, needle, digitBoundary: p.date != nil) {
                let s = p.date != nil ? Self.ocrDateScore
                    : (needle.isCJK && needle.text.count == 1 ? Self.ocrSingleCharScore : Self.ocrScore)
                e.consider(.text, s, String(localized: "图中文字含「\(needle.display)」"))
                textFound = s >= Self.ocrSynonymScore
            }
            if !textFound {
                for needle in p.synonymNeedles where ocrContains(record, needle) {
                    e.consider(.text, Self.ocrSynonymScore, String(localized: "图中文字含「\(needle.display)」"))
                    break
                }
            }
        }
        for (m, w) in p.metas where m.matches(id: id, record: record, meta: meta) {
            e.consider(.attribute, w, m.title)
        }
        if let d = p.date, let created = meta?.creationDate, d.contains(created, calendar: calendar) {
            e.consider(.date, 1.0, String(localized: "拍摄于\(p.term)"))
        }
        if let needle = p.ocrNeedle, let name = meta?.fileName?.lowercased(),
           name.contains(needle.text) || (needle.display != needle.text && name.contains(needle.display)) {
            e.consider(.text, Self.fileNameScore, String(localized: "文件名含「\(needle.display)」"))
        }
        return e
    }

    /// 中文按子串匹配；英文按单词边界匹配。digitBoundary：前后也不能紧挨数字（年份 2024 不匹配单号 20241231）
    private func ocrContains(_ record: ImageRecord, _ needle: Needle, digitBoundary: Bool = false) -> Bool {
        if needle.isCJK { return record.ocrCompact.contains(needle.text) }
        let hay = record.ocrLower
        guard !hay.isEmpty else { return false }
        func isBoundary(_ c: Character) -> Bool { !c.isLetter && !(digitBoundary && c.isNumber) }
        var range = hay.startIndex..<hay.endIndex
        while let r = hay.range(of: needle.text, range: range) {
            let beforeOK = r.lowerBound == hay.startIndex || isBoundary(hay[hay.index(before: r.lowerBound)])
            let afterOK = r.upperBound == hay.endIndex || isBoundary(hay[r.upperBound])
            if beforeOK && afterOK { return true }
            range = hay.index(after: r.lowerBound)..<hay.endIndex
        }
        return false
    }
}
