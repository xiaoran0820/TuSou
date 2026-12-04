import Foundation
import Observation
import Photos
import UIKit

/// 全局状态：持有各个服务，处理权限与深链接。
/// 整个 App 不包含任何网络请求：识别、索引、检索全部在本机完成。
@Observable @MainActor
final class AppModel {
    enum Tab: Hashable { case search, imported, settings }

    /// MobileCLIP 的状态：加载中 / 可用 / 不可用（模型文件不在 App 里，或这台设备跑不了）
    enum SemanticStatus: Equatable { case loading, ready, unavailable }

    var tab: Tab = .search
    private(set) var photoStatus: PHAuthorizationStatus = PhotoLibraryService.authorizationStatus
    private(set) var semanticStatus: SemanticStatus = .loading

    let imports: ImportedImageStore
    let engine: IndexingEngine
    let search: SearchModel
    /// iOS 自带的翻译（本机完成）：中文查询整句译成英文，交给 MobileCLIP
    let translator: SystemTranslator
    /// 评测模式里的开发用工具：测 MobileCLIP 同时算几张图最快
    let clipBenchmark = ClipBenchmark()

    @ObservationIgnored private var started = false
    @ObservationIgnored private var clip: MobileCLIP?

    init() {
        imports = ImportedImageStore()
        engine = IndexingEngine(imports: imports)
        search = SearchModel(engine: engine)
        translator = SystemTranslator()
        search.translator = translator
        translator.onChange = { [weak search] in search?.translationChanged() }
    }

    var canReadPhotos: Bool { PhotoLibraryService.canRead(photoStatus) }

    /// 作为单元测试的宿主启动时为 true：此时不扫描相册、不建索引，测试只用自己构造的数据
    static let isHostingUnitTests = ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil

    /// 打开 App 到能搜各段的耗时（评测模式的设置页里显示）
    private(set) var startupTimes = StartupTimes()

    func start() async {
        guard !started, !Self.isHostingUnitTests else { return }
        started = true
        startupTimes.launchToStart = StartupTimes.sinceLaunch()
        // 近义词扩展的词向量、中英对照表（约 10 万条）提前在后台读好
        Task { [weak self] in
            let s = await Task.detached(priority: .utility) { () -> Double in
                let t = DispatchTime.now().uptimeNanoseconds
                SemanticExpander.shared.warmUp()
                return Double(DispatchTime.now().uptimeNanoseconds - t) / 1e9
            }.value
            self?.startupTimes.semanticExpander = s
        }
        Task { [weak self] in
            let s = await Task.detached(priority: .utility) { () -> Double in
                let t = DispatchTime.now().uptimeNanoseconds
                _ = Glossary.shared.count
                return Double(DispatchTime.now().uptimeNanoseconds - t) / 1e9
            }.value
            self?.startupTimes.glossary = s
        }
        // 查翻译语言装没装：和下面同时进行（原来要等它查完才开始读索引、加载模型）
        Task { [weak self] in
            guard let self else { return }
            let t = DispatchTime.now().uptimeNanoseconds
            await translator.refreshStatus()
            startupTimes.translatorStatus = Double(DispatchTime.now().uptimeNanoseconds - t) / 1e9
        }
        // 先不扫描，等知道有没有 MobileCLIP：有的话整个相册走快速通道（先只算画面语义）
        engine.holdScansUntilEmbedder()
        // MobileCLIP 和已有索引同时加载；模型好了以后，新分析的图片顺带算向量，已有的图片补算向量
        let clipLoad = Task.detached(priority: .userInitiated) { MobileCLIP.loadTimed() }
        let indexStart = DispatchTime.now().uptimeNanoseconds
        await engine.bootstrap()
        startupTimes.indexLoad = Double(DispatchTime.now().uptimeNanoseconds - indexStart) / 1e9
        startupTimes.indexRecords = engine.records.count
        startupTimes.indexReadyAt = StartupTimes.sinceLaunch()
        let (clip, loadTimes) = await clipLoad.value
        startupTimes.modelLoad = clip == nil ? nil : loadTimes
        self.clip = clip
        // 模型一好就开始建索引，不等下面的通用描述（那一步只有检索用得到）
        engine.setEmbedder(clip)
        startupTimes.scanAllowedAt = StartupTimes.sinceLaunch()
        guard let clip else {
            semanticStatus = .unavailable
            search.setTextEmbedder(nil, genericDirection: nil)
            return
        }
        // 描述向量里的通用成分（约 130 条通用描述，见 SearchEngine.genericCorrection）：每条描述的向量第一次算完存进缓存
        let genericStart = DispatchTime.now().uptimeNanoseconds
        let generic = await Task.detached(priority: .userInitiated) { PromptEmbeddingCache.genericDirection(for: clip) }.value
        startupTimes.genericDirection = Double(DispatchTime.now().uptimeNanoseconds - genericStart) / 1e9
        startupTimes.genericPrompts = generic.prompts
        startupTimes.genericFromCache = generic.fromCache
        semanticStatus = .ready
        search.setTextEmbedder(clip, genericDirection: generic.direction)
        startupTimes.semanticReadyAt = StartupTimes.sinceLaunch()
    }

    /// 用相册里最新的照片测 MobileCLIP 同时算几张最快（建索引进行中时不测，免得互相抢）
    func runClipBenchmark() async {
        guard let clip, !engine.isBusy else { return }
        let photoIDs = engine.orderedIDs.filter { ImageID.source(of: $0) == .photoLibrary }.map(ImageID.rawValue)
        await clipBenchmark.run(clip: clip, photoIDs: photoIDs)
    }

    /// 评测模式：端到端测建索引第 1 步（快速通道），用相册里最新的 count 张照片（建索引进行中时不测）
    func runQuickPassBenchmark(count: Int) async {
        guard let clip, !engine.isBusy else { return }
        await clipBenchmark.runQuickPass(clip: clip, count: count, lanes: engine.quickLanes, startup: startupTimes)
    }

    func requestPhotoAccess() async {
        photoStatus = await PhotoLibraryService.requestAuthorization()
        if canReadPhotos { engine.scheduleRescan() }
    }

    /// 回到前台时刷新权限（用户可能去系统设置里改过）；翻译语言也可能刚下载好或被删掉
    func refreshPhotoStatus() {
        let old = photoStatus
        photoStatus = PhotoLibraryService.authorizationStatus
        if old != photoStatus { engine.scheduleRescan() }
        if started { Task { await translator.refreshStatus() } }
    }

    func openSystemSettings() {
        if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
    }

    func presentLimitedLibraryPicker() {
        guard let scene = UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene }).first,
              var top = scene.keyWindow?.rootViewController else { return }
        while let presented = top.presentedViewController { top = presented }
        PHPhotoLibrary.shared().presentLimitedLibraryPicker(from: top)
    }

    /// 深链接：tusou://search?q=海边（可用于快捷指令、Spotlight 等，不联网）
    func handle(url: URL) {
        guard url.scheme == "tusou",
              let q = URLComponents(url: url, resolvingAgainstBaseURL: false)?
                .queryItems?.first(where: { $0.name == "q" })?.value else { return }
        tab = .search
        search.query = q
    }

    /// 详情页需要的图片列表（与当前所在页面一致，可左右翻页）
    func ids(for context: GridContext) -> [String] {
        switch context {
        case .results: return search.showsAllHits ? search.outcome.hits.map(\.id) : search.outcome.primaryHits.map(\.id)
        case .partialResults: return search.outcome.collapsedHits.map(\.id)
        case .all: return engine.orderedIDs
        case .imported: return importedItems.map(\.id)
        }
    }

    /// 「导入」页的顺序：平常按导入时间倒序；评测模式按文件名排（IMG_01、IMG_02 …），方便对照编号
    var importedItems: [ImportedImageStore.Item] {
        guard search.evalMode else { return imports.items }
        return imports.items.sorted { $0.originalName.localizedStandardCompare($1.originalName) == .orderedAscending }
    }

    /// 评测模式下缩略图左上角显示的编号：导入图片的文件名去掉扩展名；相册照片没有
    func evalNames() -> [String: String] {
        Dictionary(imports.items.map { ($0.id, ImportedImageStore.displayStem(of: $0.originalName)) },
                   uniquingKeysWith: { a, _ in a })
    }
}

/// results：搜索结果主列表；partialResults：展开后的「只符合部分条件」
enum GridContext: Hashable { case results, partialResults, all, imported }

struct DetailRoute: Hashable {
    let context: GridContext
    let id: String
}
