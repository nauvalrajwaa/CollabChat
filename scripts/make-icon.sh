#!/usr/bin/env bash
# Renders electron/assets/icon.svg to the macOS icon file. Run it after changing the SVG.
set -euo pipefail

ASSETS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../electron/assets" && pwd)"
WORK="$(mktemp -d)" # macOS clears its temporary folder by itself
ICONSET="$WORK/icon.iconset"
mkdir "$ICONSET"

cat >"$WORK/render.swift" <<'SWIFT'
import AppKit
let args = CommandLine.arguments
guard let image = NSImage(contentsOfFile: args[1]) else { fatalError("Cannot read \(args[1])") }
for size in [16, 32, 64, 128, 256, 512, 1024] {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: size, pixelsHigh: size, bitsPerSample: 8, samplesPerPixel: 4,
        hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    NSGraphicsContext.current?.imageInterpolation = .high
    image.draw(in: NSRect(x: 0, y: 0, width: size, height: size))
    try rep.representation(using: .png, properties: [:])!
        .write(to: URL(fileURLWithPath: "\(args[2])/\(size).png"))
}
SWIFT
swift "$WORK/render.swift" "$ASSETS/icon.svg" "$WORK"

for size in 16 32 128 256 512; do
  cp "$WORK/$size.png" "$ICONSET/icon_${size}x${size}.png"
  cp "$WORK/$((size * 2)).png" "$ICONSET/icon_${size}x${size}@2x.png"
done
iconutil --convert icns --output "$ASSETS/icon.icns" "$ICONSET"
echo "Wrote $ASSETS/icon.icns"
