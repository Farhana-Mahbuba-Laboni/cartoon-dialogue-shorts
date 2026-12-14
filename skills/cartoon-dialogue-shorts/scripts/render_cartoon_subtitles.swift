import Cocoa
import CoreText
import Foundation

// Dedicated 2D cartoon word-by-word karaoke subtitle renderer (isolated from workspace UX pipeline)
let args = CommandLine.arguments
guard args.count >= 6 else {
    fputs("Usage: render_cartoon_subtitles <subs_json> <out_dir> <total_frames> <fps> <bottom_y> [karaoke|plan3]\n", stderr)
    exit(1)
}

let jsonPath = args[1]
let outDir = args[2]
let totalFrames = Int(args[3]) ?? 572
let fps = Double(args[4]) ?? 30.0
let anchorBottomY = CGFloat(Double(args[5]) ?? 435.0)
let subStyle = (args.count >= 7 ? args[6] : "karaoke").lowercased()
let isPlan3Style = (subStyle == "plan3")

struct WordToken: Decodable {
    let text: String
    let start: Double?
    let end: Double?
    let hl: Bool?
}

struct SubCard: Decodable {
    let start: Double
    let end: Double
    let speaker: String?
    let lines: [[WordToken]]
}

let jsonData = try Data(contentsOf: URL(fileURLWithPath: jsonPath))
let cards = try JSONDecoder().decode([SubCard].self, from: jsonData)

try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)

let W = 1080
let H = 1920
let cs = CGColorSpaceCreateDeviceRGB()

let baseFontSize: CGFloat = 62.0
let ctFont = CTFontCreateWithName("AvenirNext-Heavy" as CFString, baseFontSize, nil)
// Speaker palettes (Character A warm cream/coral; Character B soft sky blue; Character C soft sage-olive)
let charABaseColor = NSColor(calibratedRed: 248.0/255.0, green: 247.0/255.0, blue: 244.0/255.0, alpha: 1.0)
let charAActiveColor = NSColor(calibratedRed: 222.0/255.0, green: 146.0/255.0, blue: 112.0/255.0, alpha: 1.0)
let charBBaseColor = NSColor(calibratedRed: 194.0/255.0, green: 229.0/255.0, blue: 255.0/255.0, alpha: 1.0)
let charBActiveColor = NSColor(calibratedRed: 96.0/255.0, green: 186.0/255.0, blue: 255.0/255.0, alpha: 1.0)
let charCBaseColor = NSColor(calibratedRed: 214.0/255.0, green: 238.0/255.0, blue: 186.0/255.0, alpha: 1.0)
let charCActiveColor = NSColor(calibratedRed: 152.0/255.0, green: 216.0/255.0, blue: 92.0/255.0, alpha: 1.0)
let blackColor = NSColor.black

func speakerPalette(_ spk: String?) -> (NSColor, NSColor) {
    if isPlan3Style {
        let crispWhite = NSColor(calibratedRed: 252.0/255.0, green: 252.0/255.0, blue: 252.0/255.0, alpha: 1.0)
        return (crispWhite, crispWhite)
    }
    switch (spk ?? "").lowercased() {
    case "char_b", "speaker_b", "b", "2": return (charBBaseColor, charBActiveColor)
    case "char_c", "speaker_c", "c", "3": return (charCBaseColor, charCActiveColor)
    default: return (charABaseColor, charAActiveColor)
    }
}

func drawCardImage(card: SubCard?, activeCoords: (Int, Int)?) -> CGImage {
    let ctx = CGContext(
        data: nil, width: W, height: H, bitsPerComponent: 8, bytesPerRow: 0,
        space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    ctx.clear(CGRect(x: 0, y: 0, width: W, height: H))

    guard let card = card else {
        return ctx.makeImage()!
    }

    let (baseCol, activeCol) = speakerPalette(card.speaker)
    let lineHeight: CGFloat = 76.0
    let numLines = card.lines.count
    let maxAllowedW: CGFloat = 820.0

    var scale: CGFloat = 1.0
    for tokens in card.lines {
        let plain = tokens.map { $0.text }.joined(separator: " ")
        let attr = NSAttributedString(string: plain, attributes: [.font: ctFont])
        let lineW = CTLineGetTypographicBounds(CTLineCreateWithAttributedString(attr), nil, nil, nil)
        if CGFloat(lineW) > maxAllowedW {
            scale = min(scale, maxAllowedW / CGFloat(lineW))
        }
    }

    let effSize = baseFontSize * scale
    let effFont = CTFontCreateWithName("AvenirNext-Heavy" as CFString, effSize, nil)
    let effLineH = lineHeight * scale

    for (lineIdx, tokens) in card.lines.enumerated() {
        let fullAttr = NSMutableAttributedString()
        for (tokIdx, tok) in tokens.enumerated() {
            let isActive = (activeCoords?.0 == lineIdx && activeCoords?.1 == tokIdx) || (tok.hl ?? false)
            let color = isActive ? activeCol : baseCol
            let textStr = (tokIdx + 1 < tokens.count) ? (tok.text + " ") : tok.text
            let part = NSAttributedString(
                string: textStr,
                attributes: [.font: effFont, .foregroundColor: color]
            )
            fullAttr.append(part)
        }

        let strokeAttr = NSMutableAttributedString(attributedString: fullAttr)
        let fullRange = NSRange(location: 0, length: strokeAttr.length)
        strokeAttr.addAttribute(.strokeWidth, value: isPlan3Style ? 22.0 : 19.0, range: fullRange)
        strokeAttr.addAttribute(.strokeColor, value: blackColor, range: fullRange)

        let ctFillLine = CTLineCreateWithAttributedString(fullAttr)
        let ctStrokeLine = CTLineCreateWithAttributedString(strokeAttr)
        let bounds = CTLineGetTypographicBounds(ctFillLine, nil, nil, nil)
        let x = (CGFloat(W) - CGFloat(bounds)) * 0.5
        let y = anchorBottomY + CGFloat(numLines - 1 - lineIdx) * effLineH

        ctx.saveGState()
        ctx.setLineJoin(.round)
        ctx.setLineCap(.round)
        ctx.textMatrix = .identity

        ctx.setShadow(offset: CGSize(width: 0, height: -4), blur: 7.0, color: NSColor(calibratedWhite: 0.0, alpha: 0.55).cgColor)
        ctx.textPosition = CGPoint(x: x, y: y)
        CTLineDraw(ctStrokeLine, ctx)

        ctx.setShadow(offset: .zero, blur: 0, color: nil)
        ctx.textPosition = CGPoint(x: x, y: y)
        CTLineDraw(ctFillLine, ctx)
        ctx.restoreGState()
    }

    return ctx.makeImage()!
}

var cache: [String: CGImage] = [:]
let blankImg = drawCardImage(card: nil, activeCoords: nil)

for f in 0..<totalFrames {
    let t = Double(f) / fps
    var chosenImg = blankImg

    for (cIdx, card) in cards.enumerated() {
        if t >= card.start && t < card.end {
            var active: (Int, Int)? = nil
            if !isPlan3Style {
                outer: for (lIdx, tokens) in card.lines.enumerated() {
                    for (tIdx, tok) in tokens.enumerated() {
                        if let ws = tok.start, let we = tok.end, t >= ws && t < we {
                            active = (lIdx, tIdx)
                            break outer
                        }
                    }
                }
            }
            let key = "\(cIdx)_\(active?.0 ?? -1)_\(active?.1 ?? -1)"
            if let cached = cache[key] {
                chosenImg = cached
            } else {
                let img = drawCardImage(card: card, activeCoords: active)
                cache[key] = img
                chosenImg = img
            }
            break
        }
    }

    let outPath = String(format: "%@/frame_%04d.png", outDir, f)
    let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: outPath) as CFURL, "public.png" as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, chosenImg, nil)
    CGImageDestinationFinalize(dest)
}
