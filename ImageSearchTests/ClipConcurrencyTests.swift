import CoreGraphics
import Foundation
import Testing
@testable import ImageSearch

@Suite("MobileCLIP 同时算几张", .serialized)
struct ClipConcurrencyTests {
    @Test("默认同时算 4 张；设置里的值在 1～8 之间照用，超过 8 按 8，没设过或不合法按默认")
    func defaultConcurrency() {
        let key = MobileCLIP.imageConcurrencyKey
        let saved = UserDefaults.standard.object(forKey: key)
        defer { UserDefaults.standard.set(saved, forKey: key) }
        UserDefaults.standard.removeObject(forKey: key)
        #expect(MobileCLIP.defaultImageConcurrency == 4)
        UserDefaults.standard.set(2, forKey: key)
        #expect(MobileCLIP.defaultImageConcurrency == 2)
        UserDefaults.standard.set(99, forKey: key)
        #expect(MobileCLIP.defaultImageConcurrency == MobileCLIP.maxImageConcurrency)
        UserDefaults.standard.set(0, forKey: key)
        #expect(MobileCLIP.defaultImageConcurrency == 4)
    }

    /// 几张颜色、图案各不相同的小图
    private func images(_ n: Int) -> [CGImage] {
        (0..<n).map { k in
            let ctx = CGContext(data: nil, width: 320, height: 240, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            ctx.setFillColor(CGColor(red: CGFloat(k % 3) / 2, green: CGFloat(k % 5) / 4, blue: CGFloat(k % 7) / 6, alpha: 1))
            ctx.fill(CGRect(x: 0, y: 0, width: 320, height: 240))
            ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
            ctx.fillEllipse(in: CGRect(x: 20 * k, y: 10 * k, width: 120, height: 90))
            return ctx.makeImage()!
        }
    }

    @Test("同时算好几张，和一张一张算得到的向量一样，一张都不少", .enabled(if: MobileCLIP.load() != nil))
    func concurrentMatchesSequential() throws {
        let clip = try #require(MobileCLIP.load())
        let imgs = images(8)
        let one = clip.benchmark(images: imgs, lanes: 1).vectors
        #expect(one.allSatisfy { $0?.count == 512 })
        for lanes in [2, 4, 8] {
            let many = clip.benchmark(images: imgs, lanes: lanes).vectors
            #expect(many.count == imgs.count)
            for (a, b) in zip(one, many) {
                let x = try #require(a)
                let y = try #require(b)
                #expect(1 - MobileCLIP.similarity(x, y) < 0.001, "同时 \(lanes) 张")
            }
            // 和平常建索引时用的 embed(image:) 结果也一样
            let single = try #require(clip.embed(image: imgs[3]))
            let fromMany = try #require(many[3])
            #expect(1 - MobileCLIP.similarity(single, fromMany) < 0.001)
        }
    }

    @Test("测速结论：最快是几路、几路就到最快的 95%、结果是否一致")
    func benchmarkSummary() {
        let rows = [ClipBenchmark.Row(lanes: 1, imagesPerSecond: 50, speedup: 1, maxDifference: 0, failures: 0),
                    ClipBenchmark.Row(lanes: 2, imagesPerSecond: 96, speedup: 1.92, maxDifference: 0, failures: 0),
                    ClipBenchmark.Row(lanes: 4, imagesPerSecond: 150, speedup: 3, maxDifference: 0, failures: 0),
                    ClipBenchmark.Row(lanes: 6, imagesPerSecond: 152, speedup: 3.04, maxDifference: 0, failures: 0)]
        let s = ClipBenchmark.summary(rows, imageCount: 60)
        #expect(s.contains("最快是同时算 6 张，每秒 152 张，比一张一张算快 3.0 倍"))
        #expect(s.contains("同时算 4 张就到了最快的 95%"))
        #expect(s.contains("都和一张一张算的一致"))
        var bad = rows
        bad[3] = ClipBenchmark.Row(lanes: 6, imagesPerSecond: 152, speedup: 3.04, maxDifference: 0, failures: 2)
        #expect(ClipBenchmark.summary(bad, imageCount: 60).contains("有的路数结果不一致或没算出来"))
    }
}
