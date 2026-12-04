// 在 Mac 命令行里编译 App 的建索引代码时，代替只能在 iPhone 上用的两个类（PhotoKit 取图、界面缩略图缓存）。
// 基准工具只用「导入的图片」这条路（ImageIO 读文件），相册这条路在这里永远拿不到图。
import CoreGraphics
import Foundation
import ImageIO

final class PhotoLibraryService: PhotoSource, @unchecked Sendable {
    var onChange: (@Sendable () -> Void)?
    func startObserving() {}
    func fetchSnapshots() -> [AssetSnapshot] { [] }
    static func loadForAnalysis(localIdentifier: String, maxPixel: CGFloat) async -> LoadedPhoto? { nil }
    static func loadUprightImage(localIdentifier: String, maxPixel: CGFloat) async -> CGImage? { nil }
    static func loadThumbnail(localIdentifier: String, minShortSide: Int) async
        -> (image: CGImage, orientation: CGImagePropertyOrientation)? { nil }
}

final class ImageLoader: @unchecked Sendable {
    static let shared = ImageLoader()
    func invalidate(ids: [String]) {}
}
