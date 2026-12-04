"""Generate a 4-column FLAME vs. GNM signed render diff & reconstruction abs diff heatmap."""
import argparse
import struct
import zlib
from pathlib import Path


def read_png_rgb(path):
    data = path.read_bytes()
    pos, idat, w, h = 8, bytearray(), 0, 0
    while pos < len(data):
        ln = struct.unpack('>I', data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b'IHDR':
            w, h = struct.unpack('>II', chunk[:8])
        elif typ == b'IDAT':
            idat.extend(chunk)
    raw = zlib.decompress(bytes(idat))
    stride = w * 3
    rows, prev = [], bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        row = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        if f == 1:
            for i in range(3, stride):
                row[i] = (row[i] + row[i - 3]) & 0xFF
        elif f == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif f == 3:
            for i in range(stride):
                a = row[i - 3] if i >= 3 else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif f == 4:
            for i in range(stride):
                a = row[i - 3] if i >= 3 else 0
                b = prev[i]
                c = prev[i - 3] if i >= 3 else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        rows.append(row)
        prev = row
    return w, h, rows


def write_png_rgb(path, w, h, rows):
    def chunk(typ, data):
        return (struct.pack('>I', len(data)) + typ + data
                + struct.pack('>I', zlib.crc32(typ + data) & 0xFFFFFFFF))
    raw = bytearray()
    for row in rows:
        raw.append(0)
        raw.extend(row)
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    out = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr)
           + chunk(b'IDAT', zlib.compress(bytes(raw), 6)) + chunk(b'IEND', b''))
    path.write_bytes(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True, help='Directory containing sample subfolders')
    p.add_argument('--gain', type=float, default=6.0, help='Error amplification factor')
    p.add_argument('--out', type=Path, default=None, help='Output PNG path (default: <run-dir>/diff_heatmap.png)')
    args = p.parse_args()

    samples = sorted([d for d in args.run_dir.iterdir()
                      if d.is_dir() and (d / 'flame_render.png').is_file() and (d / 'gnm_render.png').is_file()])
    if not samples:
        raise SystemExit(f'No sample folders with flame_render.png & gnm_render.png found in {args.run_dir}')

    pad = 4
    W = 224 * 4 + pad * 3
    H = 224 * len(samples) + pad * (len(samples) - 1)
    canvas = [bytearray([255] * (W * 3)) for _ in range(H)]

    for r_idx, d in enumerate(samples):
        _, _, fr = read_png_rgb(d / 'flame_render.png')
        _, _, gr = read_png_rgb(d / 'gnm_render.png')
        _, _, frec = read_png_rgb(d / 'flame_reconstruction.png')
        _, _, grec = read_png_rgb(d / 'gnm_reconstruction.png')
        y0 = r_idx * (224 + pad)
        for y in range(224):
            dst = canvas[y0 + y]
            for x in range(224):
                i = 3 * x
                dst[i:i + 3] = fr[y][i:i + 3]
                o1 = 3 * (224 + pad + x)
                dst[o1:o1 + 3] = gr[y][i:i + 3]
                fv = (fr[y][i] + fr[y][i + 1] + fr[y][i + 2]) / 3.0
                gv = (gr[y][i] + gr[y][i + 1] + gr[y][i + 2]) / 3.0
                o2 = 3 * (2 * (224 + pad) + x)
                if fv == 0 and gv == 0:
                    dst[o2:o2 + 3] = bytes((20, 20, 24))
                else:
                    diff = (gv - fv) * args.gain
                    if diff >= 0:
                        v = min(255, int(diff))
                        dst[o2:o2 + 3] = bytes((255, 255 - v, 255 - v))
                    else:
                        v = min(255, int(-diff))
                        dst[o2:o2 + 3] = bytes((255 - v, 255 - v, 255))
                dr = abs(grec[y][i] - frec[y][i])
                dg = abs(grec[y][i + 1] - frec[y][i + 1])
                db = abs(grec[y][i + 2] - frec[y][i + 2])
                mag = min(255, int(((dr + dg + db) / 3.0) * args.gain))
                o3 = 3 * (3 * (224 + pad) + x)
                dst[o3:o3 + 3] = bytes((min(255, int(mag * 1.4)), min(255, int(mag * 0.75)), min(255, int(mag * 0.2))))

    out_path = args.out or (args.run_dir / 'diff_heatmap.png')
    write_png_rgb(out_path, W, H, canvas)
    print('Saved:', out_path)


if __name__ == '__main__':
    main()
