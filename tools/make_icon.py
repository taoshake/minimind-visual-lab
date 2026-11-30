# 使用纯 Python 标准库生成 MiniMind 可视化实验室的多尺寸高清图标 (app.ico: 32x32, 48x48, 256x256 PNG-in-ICO)
import math
import struct
import zlib
from pathlib import Path


def render_png(size: int) -> bytes:
    bg = (16, 27, 35, 255)      # #101b23
    mint = (100, 227, 192, 255) # #64e3c0
    blue = (140, 185, 241, 255) # #8cb9f1
    fill_top = (28, 66, 62, 255)

    rows = []
    radius = size * 0.22
    cx = cy = (size - 1) / 2.0

    def dist_to_seg(px, py, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 and dy == 0:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    def blend(dst, src, alpha):
        alpha = max(0.0, min(1.0, alpha))
        inv = 1.0 - alpha
        return (
            int(dst[0] * inv + src[0] * alpha + 0.5),
            int(dst[1] * inv + src[1] * alpha + 0.5),
            int(dst[2] * inv + src[2] * alpha + 0.5),
            int(min(255, dst[3] + src[3] * alpha)),
        )

    # 三层菱形（对应 index.html 里的 MiniMind 图标）
    s = size / 40.0
    stroke_w = max(1.1, 2.2 * s)

    # Top diamond vertices: (20,6), (34,14), (20,22), (6,14)
    top_poly = [(20 * s, 6 * s), (34 * s, 14 * s), (20 * s, 22 * s), (6 * s, 14 * s)]
    top_segs = [
        (top_poly[0][0], top_poly[0][1], top_poly[1][0], top_poly[1][1]),
        (top_poly[1][0], top_poly[1][1], top_poly[2][0], top_poly[2][1]),
        (top_poly[2][0], top_poly[2][1], top_poly[3][0], top_poly[3][1]),
        (top_poly[3][0], top_poly[3][1], top_poly[0][0], top_poly[0][1]),
    ]
    mid_segs = [
        (6 * s, 20 * s, 20 * s, 28 * s),
        (20 * s, 28 * s, 34 * s, 20 * s),
    ]
    bot_segs = [
        (6 * s, 26 * s, 20 * s, 34 * s),
        (20 * s, 34 * s, 34 * s, 26 * s),
    ]

    def in_diamond(px, py):
        # |x - 20s| / 14s + |y - 14s| / 8s <= 1
        return abs(px - 20 * s) / (14 * s) + abs(py - 14 * s) / (8 * s) <= 1.0

    for y in range(size):
        row = bytearray([0])  # PNG filter type 0
        for x in range(size):
            # Rounded rect SDF
            qx = abs(x - cx) - (size / 2.0 - radius)
            qy = abs(y - cy) - (size / 2.0 - radius)
            sdf = math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - radius
            if sdf > 0.7:
                row.extend((0, 0, 0, 0))
                continue
            bg_alpha = max(0.0, min(1.0, 0.7 - sdf))
            px_col = (bg[0], bg[1], bg[2], int(255 * bg_alpha))

            if in_diamond(x, y):
                px_col = blend(px_col, fill_top, 0.85)

            d_top = min(dist_to_seg(x, y, *seg) for seg in top_segs)
            if d_top < stroke_w + 0.8:
                a = max(0.0, min(1.0, stroke_w + 0.5 - d_top))
                px_col = blend(px_col, mint, a)

            d_mid = min(dist_to_seg(x, y, *seg) for seg in mid_segs)
            if d_mid < stroke_w + 0.8:
                a = max(0.0, min(1.0, stroke_w + 0.5 - d_mid))
                px_col = blend(px_col, blue, a * 0.95)

            d_bot = min(dist_to_seg(x, y, *seg) for seg in bot_segs)
            if d_bot < stroke_w + 0.8:
                a = max(0.0, min(1.0, stroke_w + 0.5 - d_bot))
                px_col = blend(px_col, mint, a * 0.8)

            row.extend(px_col)
        rows.append(bytes(row))

    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def write_ico(path: Path, sizes=(32, 48, 256)) -> None:
    pngs = [(sz, render_png(sz)) for sz in sizes]
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries = []
    for sz, data in pngs:
        dim = 0 if sz >= 256 else sz
        entries.append(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset))
        offset += len(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b"".join(entries) + b"".join(d for _, d in pngs))


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "desktop" / "app.ico"
    write_ico(out)
    print(f"Generated {out} ({out.stat().st_size} bytes)")
