import CoreGraphics
import CoreVideo
import Foundation
import ImageIO

/// 建索引的快速通道（第 1 步「画面语义」）要用的东西：只读够用的小图，自己把图做成模型的输入，预测时有期限。
///
/// 原来的做法先按 1280 像素读图，再交给 `MLFeatureValue(cgImage:)` 裁剪缩放（Mac 上一张一张算时每张 4.5 毫秒）。
/// MobileCLIP 的输入只有 256×256（中心裁成正方形再缩放），所以只读短边 256 像素的小图，
/// 自己按方向转正、中心裁剪、缩放，直接画进模型要的像素缓冲区（Mac 上每张约 0.2 毫秒）。
/// 尺寸和像素格式都从模型描述里读，换模型不用改这里。
///
/// 这些不放进 MobileCLIP.swift：评测程序（Evaluation/run.sh、COCO/run_coco.sh）单独编译 MobileCLIP.swift，用不到这里
enum QuickEmbedding {
    /// 读一张短边至少 minShortSide 像素的小图（按 EXIF 方向转正）。原图本来就更小时按原图大小读
    static func fileThumbnail(at url: URL, minShortSide: Int) -> CGImage? {
        let sourceOptions = [kCGImageSourceShouldCache: false] as CFDictionary
        guard let source = CGImageSourceCreateWithURL(url as CFURL, sourceOptions) else { return nil }
        var maxPixel = CGFloat(minShortSide)
        // 只读文件头里的尺寸（不解码像素），按长短边的比例算出要读多大，短边才够 minShortSide
        if let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
           let w = props[kCGImagePropertyPixelWidth] as? Int, let h = props[kCGImagePropertyPixelHeight] as? Int,
           w > 0, h > 0 {
            let long = max(w, h), short = min(w, h)
            maxPixel = CGFloat(min(long, Int((Double(minShortSide) * Double(long) / Double(short)).rounded(.up))))
        }
        let options = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixel,
        ] as CFDictionary
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options)
    }

    /// 按方向画成一张转正的图（不用 UIKit）；方向本来就正时原样返回
    static func upright(_ image: CGImage, orientation: CGImagePropertyOrientation) -> CGImage? {
        guard orientation != .up else { return image }
        let size = uprightSize(width: image.width, height: image.height, orientation: orientation)
        guard let srgb = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(data: nil, width: size.width, height: size.height, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: srgb, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        ctx.concatenate(orientationTransform(orientation, displayWidth: CGFloat(size.width), displayHeight: CGFloat(size.height)))
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        return ctx.makeImage()
    }

    /// 按方向转正以后的宽和高
    static func uprightSize(width: Int, height: Int, orientation: CGImagePropertyOrientation) -> (width: Int, height: Int) {
        switch orientation {
        case .left, .leftMirrored, .right, .rightMirrored: return (height, width)
        default: return (width, height)
        }
    }

    /// 把原样存着的像素（rawWidth × rawHeight）画成转正以后的样子（displayWidth × displayHeight）所用的变换，
    /// CoreGraphics 坐标（原点在左下）。画的时候把原图画在 (0, 0, rawWidth, rawHeight) 里
    static func orientationTransform(_ orientation: CGImagePropertyOrientation,
                                     displayWidth w: CGFloat, displayHeight h: CGFloat) -> CGAffineTransform {
        var t = CGAffineTransform.identity
        switch orientation {
        case .down, .downMirrored:
            t = t.translatedBy(x: w, y: h).rotated(by: .pi)
        case .left, .leftMirrored:
            t = t.translatedBy(x: w, y: 0).rotated(by: .pi / 2)
        case .right, .rightMirrored:
            t = t.translatedBy(x: 0, y: h).rotated(by: -.pi / 2)
        default:
            break
        }
        switch orientation {
        case .upMirrored, .downMirrored:
            t = t.translatedBy(x: w, y: 0).scaledBy(x: -1, y: 1)
        case .leftMirrored, .rightMirrored:
            t = t.translatedBy(x: h, y: 0).scaledBy(x: -1, y: 1)
        default:
            break
        }
        return t
    }
}

/// 把图做成模型的输入：转正、中心裁成正方形、缩放到模型的输入尺寸，画进一个可复用的像素缓冲区（多个线程同时用没问题）。
/// 支持 32 位 BGRA / ARGB 两种像素格式（MobileCLIP-S2 是 BGRA）；别的格式 init 返回 nil，调用方退回原来的做法
final class ModelInputRenderer: @unchecked Sendable {
    let width: Int
    let height: Int
    let pixelFormat: OSType
    private let bitmapInfo: UInt32
    private let pool: CVPixelBufferPool
    private let colorSpace: CGColorSpace

    init?(width: Int, height: Int, pixelFormat: OSType) {
        guard width > 0, height > 0 else { return nil }
        switch pixelFormat {
        case kCVPixelFormatType_32BGRA:
            bitmapInfo = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        case kCVPixelFormatType_32ARGB:
            bitmapInfo = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        default:
            return nil
        }
        let attributes: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: pixelFormat,
            kCVPixelBufferWidthKey: width,
            kCVPixelBufferHeightKey: height,
            // 用 IOSurface 做底：交给神经网络引擎时不用再拷一份
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
        ]
        var created: CVPixelBufferPool?
        guard CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &created) == kCVReturnSuccess,
              let created, let srgb = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        self.width = width
        self.height = height
        self.pixelFormat = pixelFormat
        pool = created
        colorSpace = srgb
    }

    /// 画一张：先按 orientation 转正，再中心裁成和输入同样的宽高比、缩放到输入尺寸。颜色转成 sRGB
    func render(_ image: CGImage, orientation: CGImagePropertyOrientation = .up) -> CVPixelBuffer? {
        var created: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &created) == kCVReturnSuccess, let buffer = created else { return nil }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let ctx = CGContext(data: CVPixelBufferGetBaseAddress(buffer), width: width, height: height,
                                  bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                                  space: colorSpace, bitmapInfo: bitmapInfo) else { return nil }
        ctx.interpolationQuality = .high
        // 缓冲区是从池里复用的：先涂黑，免得边上（缩放取整）留着上一张图的像素
        ctx.setFillColor(CGColor(gray: 0, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let upright = QuickEmbedding.uprightSize(width: image.width, height: image.height, orientation: orientation)
        let uw = CGFloat(upright.width), uh = CGFloat(upright.height)
        // 中心裁剪：按短边缩放，长边两头裁掉
        let scale = max(CGFloat(width) / uw, CGFloat(height) / uh)
        ctx.translateBy(x: (CGFloat(width) - uw * scale) / 2, y: (CGFloat(height) - uh * scale) / 2)
        ctx.scaleBy(x: scale, y: scale)
        ctx.concatenate(QuickEmbedding.orientationTransform(orientation, displayWidth: uw, displayHeight: uh))
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        return buffer
    }
}

/// 快速通道的编码器：把（可能带方向的）小图做成模型输入再预测，并分开记「预处理」和「模型」两段的耗时。
/// MobileCLIP 用自己画好的像素缓冲区（不经过 MLFeatureValue 的裁剪缩放，也不经过它的并发门）；
/// 模型的像素格式画不了、或者不是 MobileCLIP（测试里的假编码器）时，转正以后交给 embed(image:)
final class QuickEncoder: @unchecked Sendable {
    let embedder: any ImageEmbedder
    var modelID: String { embedder.modelID }
    /// 读小图时短边至少要多大：模型输入的短边（S2 是 256）
    let inputShortSide: Int
    private let clip: MobileCLIP?
    private let renderer: ModelInputRenderer?

    init(_ embedder: any ImageEmbedder) {
        self.embedder = embedder
        if let clip = embedder as? MobileCLIP {
            let spec = clip.imageInputSpec
            renderer = ModelInputRenderer(width: spec.width, height: spec.height, pixelFormat: spec.pixelFormat)
            self.clip = renderer == nil ? nil : clip
            inputShortSide = max(1, min(spec.width, spec.height))
        } else {
            clip = nil
            renderer = nil
            inputShortSide = 256
        }
    }

    /// 自己做输入（true），还是退回 MLFeatureValue（false）
    var rendersInput: Bool { renderer != nil }

    func embed(_ image: CGImage, orientation: CGImagePropertyOrientation, timer: IndexTimer?) -> [Float]? {
        let start = DispatchTime.now().uptimeNanoseconds
        if let clip, let renderer {
            guard let buffer = renderer.render(image, orientation: orientation) else { return nil }
            let rendered = DispatchTime.now().uptimeNanoseconds
            timer?.add(.preprocess, seconds: Double(rendered - start) / 1e9)
            let vector = clip.embed(pixelBuffer: buffer)
            timer?.add(.embedding, seconds: Double(DispatchTime.now().uptimeNanoseconds - rendered) / 1e9)
            return vector
        }
        guard let upright = QuickEmbedding.upright(image, orientation: orientation) else { return nil }
        let rendered = DispatchTime.now().uptimeNanoseconds
        timer?.add(.preprocess, seconds: Double(rendered - start) / 1e9)
        let vector = embedder.embed(image: upright)
        timer?.add(.embedding, seconds: Double(DispatchTime.now().uptimeNanoseconds - rendered) / 1e9)
        return vector
    }
}

/// 快速通道里同步的那一段（读小图、预处理、模型预测）放到单独的线程上做，并且有个期限：
/// 超过期限还没做完，就当它卡住了——这一张这次不算向量（下次扫描再补），建索引改成一次只算一张接着做。
/// 2026-11-20 iPhone 17 Pro 上第一步停在第 4 张不动，原因没查明（当时同时开着 4 路 MobileCLIP 和文字识别的流水线），
/// 所以快速通道不能指望每次预测都会返回
final class QuickPassWatch: @unchecked Sendable {
    let timeout: TimeInterval
    private let lock = NSLock()
    private var stallCount = 0

    init(timeout: TimeInterval) { self.timeout = timeout }

    /// 到现在为止卡住了几张
    var stalls: Int { lock.lock(); defer { lock.unlock() }; return stallCount }

    /// 在后台线程上做 work，最多等 timeout 秒。超时返回 nil，并记一次卡住（work 还在后台继续，做完的结果丢掉）。
    /// 超时时先记下卡住、再返回：调用方一拿到 nil，stalls 就已经算上了这一张
    func run<T: Sendable>(_ work: @escaping @Sendable () -> T) async -> T? {
        let state = OnceResult<T>()
        let timeout = self.timeout
        return await withCheckedContinuation { (continuation: CheckedContinuation<T?, Never>) in
            state.begin(continuation)
            DispatchQueue.global(qos: .userInitiated).async {
                let value = autoreleasepool { work() }
                state.claim()?.resume(returning: value)
            }
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + timeout) { [self] in
                guard let c = state.claim() else { return }
                lock.lock(); stallCount += 1; lock.unlock()
                c.resume(returning: nil)
            }
        }
    }

    /// 一次等待只结束一次：先到的（做完或超时）拿走 continuation
    private final class OnceResult<T: Sendable>: @unchecked Sendable {
        private let lock = NSLock()
        private var continuation: CheckedContinuation<T?, Never>?

        func begin(_ c: CheckedContinuation<T?, Never>) {
            lock.lock(); continuation = c; lock.unlock()
        }

        func claim() -> CheckedContinuation<T?, Never>? {
            lock.lock(); defer { lock.unlock() }
            let c = continuation
            continuation = nil
            return c
        }
    }
}
