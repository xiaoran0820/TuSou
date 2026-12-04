import Foundation
import Testing
@testable import ImageSearch

/// 测试本身固定用中文界面跑（方案里的测试语言是 zh-Hans）；英文、日文直接读 App 包里对应的语言文件夹
@Suite("界面语言：中文、英文、日文")
struct LocalizationTests {
    private func bundle(_ language: String) throws -> Bundle {
        let path = try #require(Bundle.main.path(forResource: language, ofType: "lproj"), "缺少 \(language).lproj")
        return try #require(Bundle(path: path))
    }

    private func text(_ key: String, _ language: String, table: String? = nil) throws -> String {
        try bundle(language).localizedString(forKey: key, value: "（缺）", table: table)
    }

    @Test("App 包里有中文、英文、日文三种界面；中文手机仍然是中文界面（没有 zh-Hans.lproj 时系统会改选日文或英文）")
    func bundleHasThreeLanguages() {
        let languages = Set(Bundle.main.localizations)
        #expect(languages.isSuperset(of: ["zh-Hans", "en", "ja"]))
        #expect(Bundle.preferredLocalizations(from: Bundle.main.localizations, forPreferences: ["zh-Hans-JP", "ja-JP"]).first == "zh-Hans")
        #expect(Bundle.preferredLocalizations(from: Bundle.main.localizations, forPreferences: ["ja-JP", "zh-Hans-JP"]).first == "ja")
        #expect(Bundle.preferredLocalizations(from: Bundle.main.localizations, forPreferences: ["en-US"]).first == "en")
    }

    @Test("常用界面文字和 App 名：英文、日文都翻好了；App 名英文、日文都叫 TuSou")
    func commonStrings() throws {
        #expect(try text("搜索", "en") == "Search")
        #expect(try text("搜索", "ja") == "検索")
        #expect(try text("设置", "ja") == "設定")
        #expect(try text("图搜", "en") == "TuSou")
        #expect(try text("图搜", "ja") == "TuSou")
        #expect(try text("搜索", "zh-Hans") == "搜索")
        #expect(try text("CFBundleDisplayName", "en", table: "InfoPlist") == "TuSou")
        #expect(try text("CFBundleDisplayName", "ja", table: "InfoPlist") == "TuSou")
        #expect(try text("CFBundleDisplayName", "zh-Hans", table: "InfoPlist") == "图搜")
        #expect(try text("NSPhotoLibraryUsageDescription", "ja", table: "InfoPlist").contains("TuSou"))
    }

    @Test("每一条中文界面文字都有英文和日文（英文的单复数写在 stringsdict 里）")
    func everyStringIsTranslated() throws {
        func keys(_ language: String, _ file: String) throws -> Set<String> {
            guard let url = try bundle(language).url(forResource: "Localizable", withExtension: file),
                  let dict = NSDictionary(contentsOf: url) as? [String: Any] else { return [] }
            return Set(dict.keys)
        }
        let chinese = try keys("zh-Hans", "strings")
        #expect(chinese.count > 250)
        let english = try keys("en", "strings").union(keys("en", "stringsdict"))
        let japanese = try keys("ja", "strings")
        #expect(chinese.subtracting(english).isEmpty, "英文缺：\(chinese.subtracting(english).sorted())")
        #expect(chinese.subtracting(japanese).isEmpty, "日文缺：\(chinese.subtracting(japanese).sorted())")
    }

    @Test("英文的单复数：1 image / 2 images")
    func englishPlurals() throws {
        let en = try bundle("en"), ja = try bundle("ja")
        func indexed(_ n: Int, _ bundle: Bundle, _ locale: String) -> String {
            String(localized: "已索引 \(n) 张图片 · 全部在本机完成", bundle: bundle, locale: Locale(identifier: locale))
        }
        #expect(indexed(1, en, "en") == "1 image indexed · all on this device")
        #expect(indexed(2, en, "en") == "2 images indexed · all on this device")
        #expect(indexed(3, ja, "ja") == "3 枚をインデックス済み · すべてこの端末内で処理")
    }

    @Test("界面语言跟着 App 选用的本地化")
    func appLanguageMapping() {
        #expect(AppLanguage(localization: "ja") == .japanese)
        #expect(AppLanguage(localization: "en-GB") == .english)
        #expect(AppLanguage(localization: "zh-Hans") == .chinese)
        #expect(AppLanguage.current == .chinese)   // 测试用中文界面跑
        #expect(L10n.listSeparator == "、")
    }

    @Test("1303 个画面标签都有日文名；界面上的标签名跟着界面语言")
    func labelNames() {
        let dict = LabelDictionary.shared
        #expect(dict.allLabels.count == 1303)
        #expect(dict.allLabels.allSatisfy { dict.japaneseNames[$0] != nil })
        #expect(dict.localizedName(for: "dog", in: .chinese) == "狗")
        #expect(dict.localizedName(for: "dog", in: .japanese) == "犬")
        #expect(dict.localizedName(for: "dog", in: .english) == "dog")
        #expect(dict.localizedName(for: "birthday_cake", in: .english) == "birthday cake")
        #expect(dict.localizedName(for: "atm", in: .japanese) == "ATM")   // 日文名保留原来的大小写
        // 检索时比较用的名字不随界面变：中文检索词照旧比中文名
        #expect(dict.name(for: "dog", in: .chinese) == "狗")
        #expect(dict.name(for: "dog", in: .japanese) == "犬")
    }

    @Test("「试试搜」的示例词在英文、日文界面里都能直接搜到东西")
    func examplesAreSearchable() throws {
        let engine = SearchEngine(textEmbedder: FakeTextEmbedder())
        for key in ["海边", "猫", "生日蛋糕", "发票", "日落", "美食", "二维码", "截图"] {
            for language in ["en", "ja"] {
                let word = try text(key, language)
                let plans = engine.plan(for: word, now: Fixture.now, calendar: Fixture.calendar)
                #expect(!plans.isEmpty, "\(language) \(word)")
                #expect(plans.allSatisfy { !$0.labels.isEmpty || !$0.metas.isEmpty || $0.promptWord != nil },
                        "\(language) \(word) 没被理解")
            }
        }
    }
}
