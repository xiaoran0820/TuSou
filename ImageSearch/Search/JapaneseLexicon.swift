import Foundation

/// 日文检索词 → 给 MobileCLIP 的英文（作用同 PromptLexicon，那边是中文）。
/// 收的是日文标签词典（LabelDictionary-ja.txt）覆盖不到、但描述画面常用的词：颜色、时间天气、动作（含动词变形的词干）、
/// 人物、场景、食物和物品、猫狗品种、交通，以及日本的地名和景点。
/// 查不到的日文词交给系统翻译（日语 → 英语，需要用户在系统里下载好翻译语言）；翻译不可用时只匹配图中文字
enum JapaneseLexicon {
    static let english: [String: String] = {
        var m: [String: String] = [:]
        func put(_ en: String, _ words: [String]) {
            for w in words { m[TextNormalizer.normalizeJapanese(w)] = en }
        }
        // 颜色（形容词「赤い」和名词「赤」都收）
        put("red", ["赤", "赤い", "赤色", "レッド", "真っ赤"]); put("orange", ["オレンジ色", "橙色", "だいだい色"])
        put("yellow", ["黄色", "黄色い", "黄", "イエロー"]); put("green", ["緑", "緑色", "グリーン", "みどり"])
        put("blue", ["青", "青い", "青色", "ブルー", "真っ青"]); put("light blue", ["水色"])
        put("purple", ["紫", "紫色", "パープル"]); put("pink", ["ピンク", "ピンク色", "桃色"])
        put("black", ["黒", "黒い", "黒色", "ブラック", "真っ黒"]); put("white", ["白", "白い", "白色", "ホワイト", "真っ白"])
        put("gray", ["灰色", "グレー", "ねずみ色"]); put("brown", ["茶色", "茶色い", "ブラウン"])
        put("golden", ["金色", "ゴールド"]); put("silver", ["銀色", "シルバー"])
        put("colorful", ["カラフル", "色とりどり"]); put("black and white", ["白黒", "モノクロ"])
        // 时间、天气、季节
        put("at night", ["夜", "夜中", "深夜", "夜間", "晩"]); put("night view", ["夜景"])
        put("in the daytime", ["昼", "昼間", "日中"]); put("in the morning", ["朝", "早朝"])
        put("at dusk", ["夕方", "夕暮れ"]); put("in the rain", ["雨", "雨の日", "雨天", "大雨"])
        put("in the snow", ["雪の日", "大雪", "雪景色"]); put("in fog", ["霧", "濃霧"])
        put("cloudy", ["曇り", "曇り空"]); put("sunny", ["晴れ", "快晴", "晴天"])
        put("sunset", ["夕日", "夕焼け", "日没"]); put("sunrise", ["日の出", "朝日", "初日の出"])
        put("snowy mountain", ["雪山"]); put("starry sky", ["星空"]); put("rainbow", ["虹"])
        put("autumn leaves", ["紅葉", "もみじ"]); put("cherry blossoms", ["桜", "さくら", "サクラ", "花見", "お花見", "夜桜"])
        put("group photo of people", ["集合写真", "記念写真"])
        // 动作：日文动词会变形（乗る、乗って、乗った），分词后剩下的词干也收
        put("riding", ["乗る", "乗っ", "乗り", "乗って"]); put("running", ["走る", "走っ", "走り", "ランニング"])
        put("walking", ["歩く", "歩い", "歩き", "散歩"]); put("swimming", ["泳ぐ", "泳い", "泳ぎ", "水泳"])
        put("dancing", ["踊る", "踊っ", "踊り", "ダンス"]); put("playing", ["遊ぶ", "遊ん", "遊び"])
        put("eating", ["食べる", "食べ", "食事"]); put("drinking", ["飲む", "飲ん", "飲み"])
        put("sleeping", ["寝る", "寝", "眠る", "眠っ", "昼寝"]); put("sitting", ["座る", "座っ", "座り"])
        put("standing", ["立つ", "立っ"]); put("flying", ["飛ぶ", "飛ん", "飛び"])
        put("driving", ["運転"]); put("hugging", ["抱っこ", "抱き", "抱い", "ハグ"])
        put("smiling", ["笑う", "笑っ", "笑顔"]); put("jumping", ["跳ぶ", "跳ん", "ジャンプ"])
        put("reading", ["読む", "読ん", "読書"]); put("fishing", ["釣り"]); put("shopping", ["買い物"])
        put("cooking", ["料理中", "自炊"]); put("hiking", ["登山", "ハイキング"]); put("camping", ["キャンプ"])
        // 人物
        put("person", ["人"]); put("people", ["人々", "人たち", "大勢", "人混み", "群衆"])
        put("man", ["男性", "男", "男の人"]); put("woman", ["女性", "女", "女の人"])
        put("boy", ["男の子"]); put("girl", ["女の子"])
        put("children", ["子供", "子ども", "こども", "キッズ", "子供たち"]); put("baby", ["赤ちゃん", "赤ん坊", "ベビー"])
        put("elderly person", ["お年寄り", "老人", "高齢者"]); put("friends", ["友達", "友人"])
        put("family", ["家族"]); put("couple", ["カップル", "夫婦"])
        // 场景
        put("city", ["街", "都市", "都会", "街並み", "町並み"]); put("street", ["通り", "道", "道路", "路上"])
        put("park", ["公園"]); put("garden", ["庭", "庭園"]); put("sea", ["海", "海面"]); put("lake", ["湖", "湖畔"])
        put("river", ["川", "川辺", "河川"]); put("mountain", ["山", "山頂"]); put("forest", ["森", "森林", "林"])
        put("bridge", ["橋"]); put("kitchen", ["台所", "キッチン"]); put("office", ["オフィス", "事務所", "職場"])
        put("temple", ["寺", "お寺", "寺院"]); put("Shinto shrine", ["神社"]); put("torii gate", ["鳥居"])
        put("castle", ["城", "お城"]); put("classroom", ["教室"]); put("restaurant", ["レストラン", "飲食店"])
        put("izakaya", ["居酒屋"]); put("cafe", ["カフェ", "喫茶店"]); put("supermarket", ["スーパー", "スーパーマーケット"])
        put("convenience store", ["コンビニ"]); put("airport", ["空港"]); put("train station", ["駅"])
        put("school", ["学校"]); put("beach", ["海辺", "海岸", "浜辺", "ビーチ", "砂浜"]); put("hot spring", ["温泉", "露天風呂"])
        put("japanese inn", ["旅館"]); put("shopping street", ["商店街"]); put("rice paddy", ["田んぼ"])
        put("waterfall", ["滝"]); put("island", ["島"]); put("harbor", ["港"]); put("amusement park", ["遊園地"])
        put("aquarium", ["水族館"]); put("zoo", ["動物園"]); put("museum", ["美術館", "博物館"])
        put("festival", ["祭り", "お祭り", "夏祭り"]); put("bamboo forest", ["竹林"])
        // 食物、物品
        put("bowl", ["丼", "どんぶり", "茶碗"]); put("cup", ["コップ", "カップ"]); put("plate", ["皿", "お皿"])
        put("book", ["本", "書籍"]); put("phone", ["スマホ", "携帯", "スマートフォン", "携帯電話"])
        put("computer", ["パソコン", "PC"]); put("umbrella", ["傘"]); put("hat", ["帽子"]); put("glasses", ["眼鏡", "メガネ"])
        put("sunglasses", ["サングラス"]); put("noodles", ["麺", "麺類"]); put("ramen", ["ラーメン", "らーめん"])
        put("udon noodles", ["うどん"]); put("soba noodles", ["そば", "蕎麦"]); put("sushi", ["寿司", "すし", "お寿司", "鮨"])
        put("sashimi", ["刺身", "お刺身"]); put("tempura", ["天ぷら", "天婦羅"]); put("yakiniku grilled meat", ["焼肉"])
        put("yakitori", ["焼き鳥"]); put("okonomiyaki", ["お好み焼き"]); put("takoyaki", ["たこ焼き"])
        put("dumplings", ["餃子", "ギョーザ"]); put("curry", ["カレー", "カレーライス"]); put("rice", ["ご飯", "白米", "ライス"])
        put("rice ball", ["おにぎり", "おむすび"]); put("bento box", ["弁当", "お弁当"]); put("miso soup", ["味噌汁"])
        put("coffee", ["コーヒー", "珈琲"]); put("green tea", ["お茶", "緑茶"]); put("matcha", ["抹茶"])
        put("beer", ["ビール", "生ビール"]); put("sake", ["日本酒"]); put("cake", ["ケーキ"]); put("bread", ["パン"])
        put("fruit", ["果物", "フルーツ"]); put("balloons", ["風船"]); put("fireworks", ["花火"])
        put("menu", ["メニュー", "お品書き"]); put("signboard", ["看板"]); put("street sign", ["標識", "道路標識"])
        put("receipt", ["レシート", "領収書"]); put("ticket", ["切符", "チケット"]); put("kimono", ["着物"])
        put("yukata", ["浴衣"]); put("paper lantern", ["提灯"]); put("vending machine", ["自販機", "自動販売機"])
        put("maneki-neko lucky cat", ["招き猫"]); put("daruma doll", ["だるま", "達磨"])
        put("stop sign", ["止まれ", "一時停止"]); put("wine glass", ["ワイングラス"])
        // 猫狗品种：Vision 只认到「狗」「猫」，MobileCLIP 能分辨不少品种
        put("shiba inu", ["柴犬", "しばいぬ"]); put("akita dog", ["秋田犬"]); put("border collie", ["ボーダーコリー"])
        put("french bulldog", ["フレンチブルドッグ", "フレブル"]); put("chow chow", ["チャウチャウ"])
        put("husky", ["ハスキー", "シベリアンハスキー"]); put("golden retriever", ["ゴールデンレトリバー", "ゴールデン"])
        put("labrador", ["ラブラドール", "ラブラドールレトリバー"]); put("poodle", ["プードル", "トイプードル"])
        put("dachshund", ["ダックスフンド", "ダックス"]); put("chihuahua", ["チワワ"]); put("pomeranian", ["ポメラニアン"])
        put("corgi", ["コーギー"]); put("samoyed", ["サモエド"]); put("ragdoll cat", ["ラグドール"])
        put("scottish fold cat", ["スコティッシュフォールド"]); put("american shorthair cat", ["アメショ", "アメリカンショートヘア"])
        put("british shorthair cat", ["ブリティッシュショートヘア"]); put("orange tabby cat", ["茶トラ"])
        put("calico cat", ["三毛猫"]); put("black cat", ["黒猫"]); put("white cat", ["白猫"]); put("siamese cat", ["シャム猫"])
        // 交通
        put("car", ["車", "自動車", "クルマ", "くるま"]); put("bicycle", ["自転車", "チャリ"])
        put("motorcycle", ["バイク", "オートバイ"]); put("bus", ["バス"]); put("train", ["電車", "列車"])
        put("shinkansen bullet train", ["新幹線"]); put("subway", ["地下鉄"]); put("airplane", ["飛行機"])
        put("boat", ["船", "ボート"]); put("taxi", ["タクシー"]); put("hot air balloon", ["気球", "熱気球"])
        // 地名
        for (name, en) in placeNames { m[name] = en }
        return m
    }()

    /// 地名、景点：拆开逐词翻译会翻错，或者 MobileCLIP 需要英文名才认得的。查询里出现时先整个切出来（见 QueryParser.segmentJapanese）
    static let placeNames: [String: String] = {
        var m: [String: String] = [:]
        func put(_ en: String, _ names: [String]) { for n in names { m[TextNormalizer.normalizeJapanese(n)] = en } }
        put("Tokyo Tower", ["東京タワー"]); put("Tokyo Skytree", ["東京スカイツリー", "スカイツリー"])
        put("Mt. Fuji", ["富士山"]); put("Senso-ji temple", ["浅草寺"]); put("Kaminarimon gate", ["雷門"])
        put("Tokyo Station", ["東京駅"]); put("Imperial Palace in Tokyo", ["皇居"]); put("Meiji Shrine", ["明治神宮"])
        put("Shibuya crossing", ["渋谷スクランブル交差点", "スクランブル交差点"]); put("Rainbow Bridge", ["レインボーブリッジ"])
        put("Kiyomizu-dera temple", ["清水寺"]); put("Kinkaku-ji golden pavilion", ["金閣寺"]); put("Ginkaku-ji", ["銀閣寺"])
        put("Fushimi Inari shrine torii gates", ["伏見稲荷大社", "伏見稲荷", "千本鳥居"])
        put("Arashiyama bamboo forest", ["嵐山"]); put("Todai-ji temple", ["東大寺"]); put("Nara Park deer", ["奈良公園"])
        put("great Buddha statue", ["大仏"]); put("Osaka Castle", ["大阪城"]); put("Dotonbori", ["道頓堀"])
        put("Tsutenkaku tower", ["通天閣"]); put("Himeji Castle", ["姫路城"])
        put("Itsukushima shrine floating torii", ["厳島神社", "宮島"]); put("Atomic Bomb Dome", ["原爆ドーム"])
        put("Byodo-in temple", ["平等院", "平等院鳳凰堂"]); put("Shirakawa-go village", ["白川郷"])
        put("Shuri Castle", ["首里城"]); put("Tokyo Disneyland", ["東京ディズニーランド", "ディズニーランド"])
        put("Tokyo DisneySea", ["ディズニーシー", "東京ディズニーシー"]); put("Universal Studios Japan", ["ユニバーサルスタジオジャパン", "ユニバ"])
        put("Japanese castle keep", ["天守閣"]); put("Chinatown", ["中華街"])
        put("Tokyo", ["東京"]); put("Kyoto", ["京都"]); put("Osaka", ["大阪"]); put("Nara", ["奈良"]); put("Yokohama", ["横浜"])
        put("Kamakura", ["鎌倉"]); put("Hakone", ["箱根"]); put("Nikko", ["日光"]); put("Nagoya", ["名古屋"])
        put("Kobe", ["神戸"]); put("Hiroshima", ["広島"]); put("Fukuoka", ["福岡"]); put("Sapporo", ["札幌"])
        put("Otaru", ["小樽"]); put("Hakodate", ["函館"]); put("Hokkaido", ["北海道"]); put("Okinawa", ["沖縄"])
        put("Shibuya", ["渋谷"]); put("Shinjuku", ["新宿"]); put("Ginza", ["銀座"]); put("Akihabara", ["秋葉原"])
        put("Asakusa", ["浅草"]); put("Harajuku", ["原宿"]); put("Odaiba", ["お台場"]); put("Gion", ["祇園"])
        return m
    }()

    /// 长的在前：「東京駅」先于「東京」
    static let placeNamesLongestFirst: [String] = placeNames.keys.sorted {
        $0.count != $1.count ? $0.count > $1.count : $0 < $1
    }

    /// 助词、助动词、「写真」这类词：分词时当分隔符，不当检索词
    static let stopWords: Set<String> = Set([
        "の", "は", "が", "を", "に", "へ", "で", "と", "も", "や", "か", "な", "ね", "よ", "から", "まで", "より", "など",
        "って", "て", "た", "だ", "です", "でした", "ます", "ました", "いる", "いた", "ある", "あった", "する", "した",
        "して", "します", "しました", "ない", "なかっ", "れ", "られ", "せ", "させ", "そう", "よう", "みたい", "ん", "っ",
        "お", "ご", "たち", "達", "ら", "さん", "ちゃん", "くん",
        "写真", "画像", "写メ", "フォト", "ピクチャ", "撮っ", "撮る", "撮影", "撮り", "写っ", "写る", "映っ",
        "探す", "探し", "見せ", "見る", "見", "検索", "ください", "下さい", "欲しい",
        "私", "わたし", "僕", "ぼく", "俺", "自分", "うち", "この", "その", "あの", "これ", "それ", "あれ",
        "中", "上", "下", "横", "前", "後ろ", "近く", "そば", "隣", "辺り", "周り",
        "たくさん", "いっぱい", "沢山", "全部", "すべて", "全て", "いろいろ", "色々",
        "大きい", "小さい", "大きな", "小さな", "可愛い", "かわいい", "カワイイ", "綺麗", "きれい", "キレイ", "美しい",
        "いい", "良い", "すごい", "とても", "めっちゃ", "超",
    ].map(TextNormalizer.normalizeJapanese))

    private static let countingPhrase = try! NSRegularExpression(
        pattern: "^[0-9一二三四五六七八九十百何数]+[匹頭人台枚個本羽冊杯着つ組軒機隻名]?$")

    /// 「二匹」「三人」「一台」这类「数字 + 量词」
    static func isCountingPhrase(_ s: String) -> Bool {
        countingPhrase.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) != nil
    }
}
