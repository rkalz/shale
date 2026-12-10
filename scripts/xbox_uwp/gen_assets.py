#!/usr/bin/env python3
"""Generate minimal PNG tile/splash assets for Shale Xbox UWP."""

import os
import struct
import zlib


def write_png(path: str, w: int, h: int, bg_rgb=(14, 17, 23), fg_rgb=(63, 185, 80)) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    cx, cy = w // 2, h // 2
    box_w, box_h = max(8, w // 3), max(8, h // 3)
    for y in range(h):
        raw.append(0)  # filter type 0
        in_y = abs(y - cy) < box_h // 2
        for x in range(w):
            in_x = abs(x - cx) < box_w // 2
            border = (x < 2 or x >= w - 2 or y < 2 or y >= h - 2)
            r, g, b = fg_rgb if ((in_x and in_y) or border) else bg_rgb
            raw.extend((r, g, b, 255))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets = os.path.join(root, "src", "ui", "xbox_uwp", "Assets")
    write_png(os.path.join(assets, "Logo.png"), 150, 150)
    write_png(os.path.join(assets, "SmallLogo.png"), 44, 44)
    write_png(os.path.join(assets, "StoreLogo.png"), 50, 50)
    write_png(os.path.join(assets, "WideLogo.png"), 310, 150)
    write_png(os.path.join(assets, "SplashScreen.png"), 620, 300)
    print(f"[ASSETS] Generated PNG assets in {assets}")


if __name__ == "__main__":
    main()
