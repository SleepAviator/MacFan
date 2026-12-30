// Render the same vector used in the menu bar into the ten macOS icon sizes.
// Only the assembled .icns is needed at runtime for Finder and the Dock.
import AppKit

guard CommandLine.arguments.count == 3 else {
    throw CocoaError(.fileReadInvalidFileName, userInfo: [NSLocalizedDescriptionKey: "Expected a rotor SVG and output iconset directory."])
}
let source = URL(fileURLWithPath: CommandLine.arguments[1])
let iconset = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
guard let rotor = NSImage(contentsOf: source), rotor.isValid else {
    throw CocoaError(.fileReadCorruptFile, userInfo: [NSFilePathErrorKey: source.path])
}

func render(_ pixels: Int) throws -> Data {
    guard let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0),
          let context = NSGraphicsContext(bitmapImageRep: bitmap) else { throw CocoaError(.coderInvalidValue) }
    NSGraphicsContext.saveGraphicsState()
    defer { NSGraphicsContext.restoreGraphicsState() }
    NSGraphicsContext.current = context
    let scale = CGFloat(pixels) / 1024
    context.cgContext.scaleBy(x: scale, y: scale)
    let tile = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 186, yRadius: 186)
    NSGraphicsContext.saveGraphicsState()
    context.cgContext.setShadow(offset: CGSize(width: 0, height: -12 * scale), blur: 23 * scale,
                                color: NSColor.black.withAlphaComponent(0.28).cgColor)
    NSColor.white.setFill()
    tile.fill()
    NSGraphicsContext.restoreGraphicsState()
    let silver = NSColor(srgbRed: 0.90, green: 0.94, blue: 1, alpha: 1)
    guard let background = NSGradient(starting: .white, ending: silver) else { throw CocoaError(.coderInvalidValue) }
    background.draw(in: tile, angle: -90)
    NSColor.white.withAlphaComponent(0.88).setStroke()
    tile.lineWidth = 5
    tile.stroke()
    NSGraphicsContext.saveGraphicsState()
    context.cgContext.setShadow(offset: CGSize(width: 0, height: -8 * scale), blur: 13 * scale,
                                color: NSColor(srgbRed: 0.03, green: 0.26, blue: 0.60, alpha: 0.25).cgColor)
    let inset: CGFloat = pixels <= 32 ? 155 : 176
    let square = NSRect(x: 0, y: 0, width: 1024, height: 1024)
    rotor.draw(in: square.insetBy(dx: inset, dy: inset))
    NSGraphicsContext.restoreGraphicsState()
    guard let data = bitmap.representation(using: .png, properties: [:]) else { throw CocoaError(.fileWriteUnknown) }
    return data
}

try FileManager.default.createDirectory(at: iconset, withIntermediateDirectories: true)
for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let suffix = scale == 2 ? "@2x" : ""
        try render(size * scale).write(to: iconset.appendingPathComponent("icon_\(size)x\(size)\(suffix).png"))
    }
}
