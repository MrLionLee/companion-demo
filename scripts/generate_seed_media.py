"""Generate cozy aesthetic sample photos (JPEG) and smooth H.264 MP4 short videos into assets/seed_media/."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

OUT_DIR = Path(__file__).resolve().parents[1] / "assets" / "seed_media"


def _vertical_gradient(w: int, h: int, top_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        t = y / max(1, h - 1)
        r = int(top_rgb[0] * (1 - t) + bot_rgb[0] * t)
        g = int(top_rgb[1] * (1 - t) + bot_rgb[1] * t)
        b = int(top_rgb[2] * (1 - t) + bot_rgb[2] * t)
        for x in range(w):
            px[x, y] = (r, g, b)
    return img


def make_dinner_photo(path: Path) -> None:
    w, h = 720, 540
    img = _vertical_gradient(w, h, (88, 56, 38), (168, 114, 78))
    draw = ImageDraw.Draw(img, "RGBA")
    # Warm table wood grain & ambient glow
    draw.ellipse((140, 90, 580, 470), fill=(255, 224, 185, 45))
    # Ceramic bowl shadow & rim
    draw.ellipse((195, 135, 535, 445), fill=(52, 30, 20, 110))
    draw.ellipse((185, 120, 525, 430), fill=(248, 242, 232, 255), outline=(222, 208, 190, 255), width=8)
    # Rich tomato broth
    draw.ellipse((212, 146, 498, 404), fill=(216, 78, 52, 255))
    # Fluffy scrambled eggs & beef chunks & greens
    draw.ellipse((245, 185, 365, 285), fill=(252, 212, 92, 245))
    draw.ellipse((330, 210, 445, 310), fill=(248, 198, 76, 240))
    for bx, by in ((375, 185), (415, 255), (295, 305), (355, 325)):
        draw.rounded_rectangle((bx, by, bx + 48, by + 38), radius=10, fill=(118, 56, 36, 255))
    for gx, gy in ((245, 280), (275, 320), (420, 190)):
        draw.ellipse((gx, gy, gx + 42, gy + 26), fill=(86, 158, 76, 245))
    # Wooden chopsticks
    draw.line((460, 85, 635, 320), fill=(138, 86, 48, 255), width=9)
    draw.line((482, 78, 655, 305), fill=(152, 96, 54, 255), width=9)
    # Lemon water cup
    draw.ellipse((555, 115, 655, 215), fill=(255, 250, 225, 165), outline=(255, 255, 255, 210), width=4)
    draw.ellipse((578, 138, 630, 190), fill=(250, 220, 82, 220))
    soft = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    soft.save(path, "JPEG", quality=90)


def make_cat_photo(path: Path) -> None:
    w, h = 720, 540
    img = _vertical_gradient(w, h, (246, 224, 196), (218, 182, 144))
    draw = ImageDraw.Draw(img, "RGBA")
    # Sunlight window beam
    draw.polygon([(80, 0), (420, 0), (650, 540), (220, 540)], fill=(255, 246, 220, 95))
    # Cozy knit blanket
    draw.ellipse((130, 230, 590, 480), fill=(238, 228, 214, 255), outline=(215, 200, 182, 255), width=5)
    # Sleeping ginger-white cat "Nuomi"
    draw.ellipse((230, 235, 495, 415), fill=(236, 156, 84, 255))
    draw.ellipse((265, 285, 455, 410), fill=(252, 246, 238, 255))
    # Cat head & ears
    draw.ellipse((195, 220, 325, 340), fill=(240, 164, 92, 255))
    draw.polygon([(208, 242), (226, 188), (258, 226)], fill=(232, 145, 74, 255))
    draw.polygon([(275, 226), (308, 186), (318, 244)], fill=(232, 145, 74, 255))
    # Closed happy eyes & pink nose
    draw.arc((220, 272, 250, 292), start=15, end=165, fill=(92, 54, 32, 255), width=3)
    draw.arc((268, 272, 298, 292), start=15, end=165, fill=(92, 54, 32, 255), width=3)
    draw.polygon([(255, 294), (265, 294), (260, 302)], fill=(238, 142, 148, 255))
    # Curled tail
    draw.arc((415, 280, 535, 405), start=270, end=130, fill=(228, 142, 70, 255), width=26)
    img.filter(ImageFilter.GaussianBlur(radius=0.5)).save(path, "JPEG", quality=90)


def make_desk_photo(path: Path) -> None:
    w, h = 720, 540
    img = _vertical_gradient(w, h, (72, 58, 68), (156, 114, 92))
    draw = ImageDraw.Draw(img, "RGBA")
    # Desk surface
    draw.rectangle((0, 210, w, h), fill=(132, 92, 64, 255))
    # Sketchbook / tablet canvas
    draw.rounded_rectangle((115, 245, 465, 485), radius=16, fill=(250, 245, 236, 255), outline=(80, 62, 52, 255), width=6)
    # Little sunset watercolor sketch inside tablet
    draw.rounded_rectangle((145, 272, 435, 455), radius=8, fill=(252, 218, 192, 255))
    draw.ellipse((255, 305, 325, 375), fill=(244, 134, 98, 230))
    draw.polygon([(145, 455), (235, 385), (335, 425), (435, 375), (435, 455)], fill=(116, 94, 112, 220))
    # Stylus pen
    draw.line((430, 260, 505, 445), fill=(52, 48, 48, 255), width=8)
    # Hot latte mug with heart latte art
    draw.ellipse((515, 265, 645, 395), fill=(246, 240, 232, 255), outline=(218, 206, 194, 255), width=6)
    draw.ellipse((532, 282, 628, 378), fill=(168, 116, 76, 255))
    draw.ellipse((558, 308, 584, 336), fill=(248, 242, 232, 235))
    draw.ellipse((576, 308, 602, 336), fill=(248, 242, 232, 235))
    draw.polygon([(556, 324), (604, 324), (580, 356)], fill=(248, 242, 232, 235))
    img.filter(ImageFilter.GaussianBlur(radius=0.5)).save(path, "JPEG", quality=90)


def make_selfie_photo(path: Path) -> None:
    w, h = 540, 680
    img = _vertical_gradient(w, h, (238, 216, 198), (196, 164, 142))
    draw = ImageDraw.Draw(img, "RGBA")
    # Warm arched mirror frame
    draw.rounded_rectangle((75, 55, 465, 625), radius=180, fill=(248, 236, 224, 255), outline=(182, 142, 108, 255), width=12)
    # Soft warm lamp glow
    draw.ellipse((110, 90, 290, 260), fill=(255, 242, 210, 140))
    # Minimalist aesthetic silhouette in cozy cream cardigan holding phone
    draw.ellipse((215, 195, 325, 315), fill=(72, 52, 46, 245))  # hair
    draw.ellipse((232, 218, 308, 298), fill=(250, 228, 212, 255))  # face
    draw.rounded_rectangle((175, 312, 365, 585), radius=68, fill=(242, 232, 218, 255), outline=(218, 202, 184, 255), width=4)
    # Scarf / collar detail & phone
    draw.polygon([(238, 312), (302, 312), (270, 385)], fill=(224, 196, 176, 255))
    draw.rounded_rectangle((282, 265, 324, 342), radius=10, fill=(64, 62, 68, 255))
    img.filter(ImageFilter.GaussianBlur(radius=0.6)).save(path, "JPEG", quality=90)


SWIFT_MP4_SCRIPT = """
import AVFoundation
import CoreGraphics
import AppKit

let args = CommandLine.arguments
let outPath = args[1]
let frameDir = args[2]
let frameCount = Int(args[3])!
let width = Int(args[4])!
let height = Int(args[5])!

let outURL = URL(fileURLWithPath: outPath)
try? FileManager.default.removeItem(at: outURL)

let writer = try! AVAssetWriter(outputURL: outURL, fileType: .mp4)
let settings: [String: Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height
]
let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
input.expectsMediaDataInRealTime = false
let attrs: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32ARGB),
    kCVPixelBufferWidthKey as String: width,
    kCVPixelBufferHeightKey as String: height
]
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attrs)
writer.add(input)
writer.startWriting()
writer.startSession(atSourceTime: .zero)

for i in 0..<frameCount {
    while !input.isReadyForMoreMediaData {
        Thread.sleep(forTimeInterval: 0.005)
    }
    let imgPath = String(format: "%@/frame_%03d.png", frameDir, i)
    let nsImg = NSImage(contentsOfFile: imgPath)!
    var rect = NSRect(x: 0, y: 0, width: width, height: height)
    let cgImg = nsImg.cgImage(forProposedRect: &rect, context: nil, hints: nil)!

    var pxBuf: CVPixelBuffer?
    CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32ARGB, attrs as CFDictionary, &pxBuf)
    let buf = pxBuf!
    CVPixelBufferLockBaseAddress(buf, [])
    let ctx = CGContext(
        data: CVPixelBufferGetBaseAddress(buf),
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: CVPixelBufferGetBytesPerRow(buf),
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
    )!
    ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: width, height: height))
    CVPixelBufferUnlockBaseAddress(buf, [])

    let time = CMTime(value: Int64(i), timescale: 24)
    adaptor.append(buf, withPresentationTime: time)
}

input.markAsFinished()
let sem = DispatchSemaphore(value: 0)
writer.finishWriting { sem.signal() }
sem.wait()
"""


def _encode_frames_to_mp4(frames: list[Image.Image], out_path: Path) -> None:
    w, h = frames[0].size
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, frame in enumerate(frames):
            frame.save(tmp_dir / f"frame_{idx:03d}.png", "PNG")
        swift_file = tmp_dir / "encode.swift"
        swift_file.write_text(SWIFT_MP4_SCRIPT, encoding="utf-8")
        subprocess.run(
            ["swift", str(swift_file), str(out_path), str(tmp_dir), str(len(frames)), str(w), str(h)],
            check=True,
        )


def make_evening_walk_video(path: Path) -> None:
    w, h = 480, 360
    frames: list[Image.Image] = []
    total = 60  # 2.5s @ 24fps
    for i in range(total):
        t = i / total
        base = _vertical_gradient(w, h, (38, 44, 78), (186, 118, 92))
        draw = ImageDraw.Draw(base, "RGBA")
        # Warm glowing streetlamp with gentle sway/bokeh
        sway = math.sin(t * math.tau) * 8
        glow_r = 72 + int(math.sin(t * math.tau * 2) * 6)
        cx, cy = int(340 + sway * 0.4), 118
        draw.ellipse((cx - glow_r, cy - glow_r, cx + glow_r, cy + glow_r), fill=(255, 214, 142, 75))
        draw.ellipse((cx - 22, cy - 22, cx + 22, cy + 22), fill=(255, 242, 198, 245))
        draw.rectangle((cx + 18, cy, cx + 26, h), fill=(42, 38, 46, 255))
        # Floating warm bokeh lights moving past as if walking
        for b_idx in range(6):
            bx = int((90 * b_idx + i * 3.5) % (w + 60)) - 30
            by = 175 + (b_idx % 3) * 34 + int(math.sin(t * math.tau + b_idx) * 5)
            br = 12 + (b_idx % 3) * 6
            draw.ellipse((bx - br, by - br, bx + br, by + br), fill=(255, 206, 138, 95))
        # Gently swaying tree leaves silhouette in foreground
        for leaf in range(7):
            lx = 30 + leaf * 48 + int(sway * (0.6 + 0.1 * leaf))
            ly = 25 + (leaf % 2) * 22
            draw.ellipse((lx - 34, ly - 18, lx + 34, ly + 24), fill=(28, 30, 48, 210))
        frames.append(base)
    _encode_frames_to_mp4(frames, path)


def make_kitchen_simmer_video(path: Path) -> None:
    w, h = 480, 360
    frames: list[Image.Image] = []
    total = 60
    for i in range(total):
        t = i / total
        base = _vertical_gradient(w, h, (92, 64, 48), (158, 114, 84))
        draw = ImageDraw.Draw(base, "RGBA")
        # Ceramic pot
        draw.ellipse((110, 140, 370, 310), fill=(246, 240, 232, 255), outline=(216, 204, 190, 255), width=6)
        draw.ellipse((132, 156, 348, 286), fill=(238, 186, 96, 255))
        # Corn & carrot pieces bobbing gently
        bob = int(math.sin(t * math.tau * 2) * 3)
        draw.ellipse((175, 192 + bob, 225, 236 + bob), fill=(252, 218, 78, 255))
        draw.ellipse((255, 205 - bob, 298, 242 - bob), fill=(236, 108, 56, 255))
        # Bubbling simmer ripples
        for b in range(5):
            phase = (t * 3 + b * 0.21) % 1.0
            bx = 168 + b * 36
            by = 188 + (b % 2) * 28
            r = int(4 + phase * 10)
            alpha = int(210 * (1 - phase))
            draw.ellipse((bx - r, by - r, bx + r, by + r), outline=(255, 248, 224, alpha), width=2)
        # Rising warm steam wisps
        for s in range(3):
            prog = (t + s / 3.0) % 1.0
            sx = 185 + s * 55 + int(math.sin((prog + s) * math.tau) * 10)
            sy = int(165 - prog * 115)
            alpha = int(115 * math.sin(prog * math.pi))
            draw.ellipse((sx - 22, sy - 30, sx + 22, sy + 30), fill=(255, 250, 244, alpha))
        frames.append(base.filter(ImageFilter.GaussianBlur(radius=0.4)))
    _encode_frames_to_mp4(frames, path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_dinner_photo(OUT_DIR / "dinner_tomato_beef.jpg")
    make_cat_photo(OUT_DIR / "cat_nuomi_sun.jpg")
    make_desk_photo(OUT_DIR / "desk_sketch_latte.jpg")
    make_selfie_photo(OUT_DIR / "cozy_cardigan_mirror.jpg")
    make_evening_walk_video(OUT_DIR / "evening_breeze_walk.mp4")
    make_kitchen_simmer_video(OUT_DIR / "kitchen_soup_simmer.mp4")
    print("Generated seed media:", [p.name for p in sorted(OUT_DIR.iterdir())])


if __name__ == "__main__":
    main()
