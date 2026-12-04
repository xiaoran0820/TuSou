import Foundation

struct WeightedLabel: Sendable, Hashable {
    let label: String
    let weight: Float
}

/// Vision 英文标签 ⇄ 中文词典（资源文件 LabelDictionary.txt）。
/// 负责：中文/英文关键词 → Vision 标签（带权重），以及标签的中文显示名。
final class LabelDictionary: Sendable {
    static let relatedWeight: Float = 0.75     // "~联想词" 的权重
    static let componentWeight: Float = 0.7    // 英文词命中复合标签的一部分，如 cake → birthday_cake

    let displayNames: [String: String]         // 标签 → 中文显示名
    /// 标签 → 日文名（LabelDictionary-ja.txt 里每行的第一个词）
    let japaneseNames: [String: String]
    let allLabels: Set<String>
    private let zhIndex: [String: [WeightedLabel]]
    private let enIndex: [String: [WeightedLabel]]
    private let jaIndex: [String: [WeightedLabel]]
    /// 标签的同义词（中文 ≥2 字、英文 ≥3 字母），用于跨语言匹配图中文字，如 收据 → 小票/发票/receipt
    private let textSynonyms: [String: [String]]
    /// 日文同义词（≥2 字；全是假名的要 ≥3 字，免得「バス」匹配上「バスケット」），日文查询匹配图中文字时用
    private let jaTextSynonyms: [String: [String]]
    let maxChineseKeyLength: Int
    let maxJapaneseKeyLength: Int

    var chineseKeys: Dictionary<String, [WeightedLabel]>.Keys { zhIndex.keys }
    var englishKeys: Dictionary<String, [WeightedLabel]>.Keys { enIndex.keys }
    var japaneseKeys: Dictionary<String, [WeightedLabel]>.Keys { jaIndex.keys }

    static let shared: LabelDictionary = {
        guard let url = Bundle.main.url(forResource: "LabelDictionary", withExtension: "txt"),
              let dict = try? LabelDictionary(contentsOf: url) else {
            assertionFailure("LabelDictionary.txt 缺失")
            return LabelDictionary(text: "")
        }
        return dict
    }()

    /// 同一个文件夹里的 LabelDictionary-ja.txt 是日文部分（没有时只有中英文）
    convenience init(contentsOf url: URL) throws {
        let jaURL = url.deletingLastPathComponent().appendingPathComponent("LabelDictionary-ja.txt")
        self.init(text: try String(contentsOf: url, encoding: .utf8),
                  japanese: (try? String(contentsOf: jaURL, encoding: .utf8)) ?? "")
    }

    /// japanese：日文部分，格式同中文部分（标签: 日文名|同义词|~联想词），只是词都是日文
    init(text: String, japanese: String = "") {
        var names: [String: String] = [:]
        var zh: [String: [String: Float]] = [:]
        var en: [String: [String: Float]] = [:]
        var labels = Set<String>()
        var synonyms: [String: [String]] = [:]
        // 字面上包含、但意思不同的复合标签（如 dog ≠ prairie_dog 土拨鼠）
        let misleadingComponents: Set<String> = ["dog|prairie_dog", "clothing|iron_clothing", "water|submarine_water",
                                                 "monitor|monitor_lizard", "sunflower|sunflower_seeds", "ice|ice_cream",
                                                 "wind|wind_turbine", "candy|candy_cane", "lantern|jack_o_lantern"]
        // 复合标签里没有检索意义的部分
        let ignoredComponents: Set<String> = ["other", "regular", "real", "single", "prepared", "processed",
                                              "natural", "drinking", "cooking", "veggie", "room", "sport",
                                              "music", "machine", "container", "hotair", "body", "item"]

        func add(_ index: inout [String: [String: Float]], _ key: String, _ label: String, _ weight: Float) {
            // 词典本身已是简体，这里只需小写化
            let k = key.lowercased().trimmingCharacters(in: .whitespaces)
            guard !k.isEmpty else { return }
            index[k, default: [:]][label] = max(index[k]?[label] ?? 0, weight)
        }

        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard !line.isEmpty, !line.hasPrefix("#"), let colon = line.firstIndex(of: ":") else { continue }
            let label = String(line[..<colon]).trimmingCharacters(in: .whitespaces)
            let terms = line[line.index(after: colon)...]
                .split(separator: "|")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
            labels.insert(label)

            // 英文：标签本身 + 复合标签的组成部分
            add(&en, label, label, 1.0)
            let parts = label.split(separator: "_").map(String.init)
            if parts.count > 1 {
                add(&en, parts.joined(separator: " "), label, 1.0)
                for p in parts where p.count >= 3 && !ignoredComponents.contains(p)
                    && !misleadingComponents.contains("\(p)|\(label)") {
                    add(&en, p, label, Self.componentWeight)
                }
            }

            var syn: [String] = []
            if !label.contains("_") && label.count >= 3 { syn.append(label) }
            for term in terms {
                let related = term.hasPrefix("~")
                let word = related ? String(term.dropFirst()) : term
                let weight: Float = related ? Self.relatedWeight : 1.0
                if !related {
                    let cjk = TextNormalizer.containsCJK(word)
                    if (cjk && word.count >= 2) || (!cjk && word.count >= 3 && word.allSatisfy(\.isLetter)) {
                        syn.append(word.lowercased())
                    }
                }
                if TextNormalizer.containsCJK(word) {
                    if names[label] == nil && !related { names[label] = word }
                    add(&zh, word, label, weight)
                } else {
                    add(&en, word.replacingOccurrences(of: "_", with: " "), label, weight)
                    add(&en, word, label, weight)
                }
            }
            if names[label] == nil { names[label] = label }
            synonyms[label] = syn
        }

        // 日文部分：词按日文查询的方式归一化（不做繁转简），只认中文部分里有的标签
        var ja: [String: [String: Float]] = [:]
        var jaNames: [String: String] = [:]
        var jaSynonyms: [String: [String]] = [:]
        for rawLine in japanese.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard !line.isEmpty, !line.hasPrefix("#"), let colon = line.firstIndex(of: ":") else { continue }
            let label = String(line[..<colon]).trimmingCharacters(in: .whitespaces)
            guard labels.contains(label) else { continue }
            for term in line[line.index(after: colon)...].split(separator: "|") {
                let t = term.trimmingCharacters(in: .whitespaces)
                let related = t.hasPrefix("~")
                let original = related ? String(t.dropFirst()) : t
                let word = TextNormalizer.normalizeJapanese(original)
                guard !word.isEmpty else { continue }
                if !related {
                    // 显示名保留原来的大小写（ATM、CD），查找用归一化过的
                    if jaNames[label] == nil { jaNames[label] = original }
                    let allKana = word.unicodeScalars.allSatisfy(JapaneseText.isKana)
                    if word.count >= (allKana ? 3 : 2) { jaSynonyms[label, default: []].append(word) }
                }
                ja[word, default: [:]][label] = max(ja[word]?[label] ?? 0, related ? Self.relatedWeight : 1.0)
            }
        }

        displayNames = names
        japaneseNames = jaNames
        allLabels = labels
        zhIndex = zh.mapValues { $0.map { WeightedLabel(label: $0.key, weight: $0.value) } }
        enIndex = en.mapValues { $0.map { WeightedLabel(label: $0.key, weight: $0.value) } }
        jaIndex = ja.mapValues { $0.map { WeightedLabel(label: $0.key, weight: $0.value) } }
        maxChineseKeyLength = zh.keys.map(\.count).max() ?? 1
        maxJapaneseKeyLength = ja.keys.map(\.count).max() ?? 1
        textSynonyms = synonyms
        jaTextSynonyms = jaSynonyms
    }

    func textSynonyms(for label: String) -> [String] { textSynonyms[label] ?? [] }
    func japaneseTextSynonyms(for label: String) -> [String] { jaTextSynonyms[label] ?? [] }

    /// 中文名（检索时比较「标签名是否就是检索词」用的也是它）
    func displayName(for label: String) -> String { displayNames[label] ?? label }

    /// 检索时和检索词比较用的名字：日文检索词比日文名，其余比中文名
    func name(for label: String, in language: QueryLanguage) -> String {
        language == .japanese ? (japaneseNames[label] ?? displayName(for: label)) : displayName(for: label)
    }

    /// 界面上显示的标签名：跟着界面语言（日文没有收录的标签显示英文）
    func localizedName(for label: String, in language: AppLanguage = .current) -> String {
        switch language {
        case .chinese: return displayName(for: label)
        case .english: return englishName(for: label)
        case .japanese: return japaneseNames[label] ?? englishName(for: label)
        }
    }

    /// 标签的英文写法（给 MobileCLIP 的描述用）：birthday_cake → birthday cake
    func englishName(for label: String) -> String { label.replacingOccurrences(of: "_", with: " ") }

    func knowsChinese(_ term: String) -> Bool { zhIndex[term] != nil }
    func knowsEnglish(_ term: String) -> Bool { enIndex[term] != nil }
    func knowsJapanese(_ term: String) -> Bool { jaIndex[term] != nil }

    func lookupChinese(_ term: String) -> [WeightedLabel] { zhIndex[term] ?? [] }
    func lookupJapanese(_ term: String) -> [WeightedLabel] { jaIndex[term] ?? [] }

    /// 英文查找，带简单的复数还原（cats → cat, boxes → box, berries → berry）
    func lookupEnglish(_ term: String) -> [WeightedLabel] {
        if let hit = enIndex[term] { return hit }
        for candidate in Self.singularForms(of: term) {
            if let hit = enIndex[candidate] { return hit }
        }
        return []
    }

    static func singularForms(of word: String) -> [String] {
        var out: [String] = []
        if word.hasSuffix("ies"), word.count > 4 { out.append(String(word.dropLast(3)) + "y") }
        if word.hasSuffix("es"), word.count > 3 { out.append(String(word.dropLast(2))) }
        if word.hasSuffix("s"), word.count > 3 { out.append(String(word.dropLast())) }
        return out
    }
}
