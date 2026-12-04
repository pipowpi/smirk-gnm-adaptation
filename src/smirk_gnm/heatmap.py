"""Pure-stdlib RGB PNG I/O and FLAME vs. GNM error-heatmap composition."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
RGB_CHANNELS = 3
TILE_SIZE = 224
TILE_PADDING = 4
HEATMAP_COLUMNS = 4
BACKGROUND_DIFF_RGB = (20, 20, 24)


def paeth_predictor(left: int, up: int, up_left: int) -> int:
    """Compute the PNG Paeth filter predictor from neighboring byte values."""
    estimate = left + up - up_left
    dist_left = abs(estimate - left)
    dist_up = abs(estimate - up)
    dist_up_left = abs(estimate - up_left)
    if dist_left <= dist_up and dist_left <= dist_up_left:
        return left
    if dist_up <= dist_up_left:
        return up
    return up_left


def unfilter_scanline(
    filter_type: int,
    row: bytearray,
    previous_row: bytearray,
    bytes_per_pixel: int = RGB_CHANNELS,
) -> bytearray:
    """Invert one PNG scanline filter in place and return the unfiltered row."""
    stride = len(row)
    if filter_type == 0:
        return row
    if filter_type == 1:
        for idx in range(bytes_per_pixel, stride):
            row[idx] = (row[idx] + row[idx - bytes_per_pixel]) & 0xFF
        return row
    if filter_type == 2:
        for idx in range(stride):
            row[idx] = (row[idx] + previous_row[idx]) & 0xFF
        return row
    if filter_type == 3:
        for idx in range(stride):
            left = row[idx - bytes_per_pixel] if idx >= bytes_per_pixel else 0
            row[idx] = (row[idx] + ((left + previous_row[idx]) >> 1)) & 0xFF
        return row
    if filter_type == 4:
        for idx in range(stride):
            left = row[idx - bytes_per_pixel] if idx >= bytes_per_pixel else 0
            up = previous_row[idx]
            up_left = previous_row[idx - bytes_per_pixel] if idx >= bytes_per_pixel else 0
            row[idx] = (row[idx] + paeth_predictor(left, up, up_left)) & 0xFF
        return row
    raise ValueError(f'Unsupported PNG filter type: {filter_type}')


def read_png_rgb(path: Path) -> Tuple[int, int, List[bytearray]]:
    """Read an 8-bit RGB PNG file into ``(width, height, rows)`` without Pillow."""
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f'Not a valid PNG file: {path}')

    pos = len(PNG_SIGNATURE)
    idat_payload = bytearray()
    width = 0
    height = 0
    while pos < len(data):
        chunk_len = struct.unpack('>I', data[pos:pos + 4])[0]
        chunk_type = data[pos + 4:pos + 8]
        chunk_body = data[pos + 8:pos + 8 + chunk_len]
        pos += 12 + chunk_len
        if chunk_type == b'IHDR':
            width, height, bit_depth, color_type = struct.unpack('>IIBB', chunk_body[:10])
            if bit_depth != 8 or color_type != 2:
                raise ValueError(f'Expected 8-bit RGB PNG, got depth={bit_depth} color_type={color_type}')
        elif chunk_type == b'IDAT':
            idat_payload.extend(chunk_body)

    raw = zlib.decompress(bytes(idat_payload))
    stride = width * RGB_CHANNELS
    rows: List[bytearray] = []
    previous_row = bytearray(stride)
    for row_idx in range(height):
        offset = row_idx * (stride + 1)
        filter_type = raw[offset]
        row = bytearray(raw[offset + 1:offset + 1 + stride])
        unfilter_scanline(filter_type, row, previous_row, bytes_per_pixel=RGB_CHANNELS)
        rows.append(row)
        previous_row = row
    return width, height, rows


def _pack_png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    """Serialize one PNG chunk with big-endian length prefix and CRC-32 trailer."""
    crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
    return struct.pack('>I', len(payload)) + chunk_type + payload + struct.pack('>I', crc)


def write_png_rgb(path: Path, width: int, height: int, rows: Sequence[bytearray]) -> None:
    """Write ``(width, height, rows)`` as an 8-bit RGB PNG file."""
    raw = bytearray()
    for row in rows:
        raw.append(0)
        raw.extend(row)
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    encoded = (
        PNG_SIGNATURE
        + _pack_png_chunk(b'IHDR', ihdr)
        + _pack_png_chunk(b'IDAT', zlib.compress(bytes(raw), 6))
        + _pack_png_chunk(b'IEND', b'')
    )
    path.write_bytes(encoded)


def signed_render_diff_rgb(
    flame_rgb: Tuple[int, int, int],
    gnm_rgb: Tuple[int, int, int],
    gain: float,
) -> Tuple[int, int, int]:
    """Map signed grayscale render difference ``(gnm - flame) * gain`` to blue/white/red."""
    flame_gray = sum(flame_rgb) / 3.0
    gnm_gray = sum(gnm_rgb) / 3.0
    # Distinguish shared empty background from zero-error foreground (white).
    if flame_gray == 0.0 and gnm_gray == 0.0:
        return BACKGROUND_DIFF_RGB

    delta = (gnm_gray - flame_gray) * gain
    magnitude = min(255, int(abs(delta)))
    if delta >= 0.0:
        return (255, 255 - magnitude, 255 - magnitude)
    return (255 - magnitude, 255 - magnitude, 255)


def abs_reconstruction_diff_rgb(
    flame_rgb: Tuple[int, int, int],
    gnm_rgb: Tuple[int, int, int],
    gain: float,
) -> Tuple[int, int, int]:
    """Map mean absolute RGB reconstruction difference to a warm amber heat scale."""
    mean_abs = (
        abs(gnm_rgb[0] - flame_rgb[0])
        + abs(gnm_rgb[1] - flame_rgb[1])
        + abs(gnm_rgb[2] - flame_rgb[2])
    ) / 3.0
    magnitude = min(255, int(mean_abs * gain))
    return (
        min(255, int(magnitude * 1.4)),
        min(255, int(magnitude * 0.75)),
        min(255, int(magnitude * 0.2)),
    )


def compose_sample_row(
    canvas: List[bytearray],
    row_offset_y: int,
    flame_render: Sequence[bytearray],
    gnm_render: Sequence[bytearray],
    flame_recon: Sequence[bytearray],
    gnm_recon: Sequence[bytearray],
    gain: float,
    tile_size: int = TILE_SIZE,
    padding: int = TILE_PADDING,
) -> None:
    """Paint one 4-column sample strip onto ``canvas`` starting at ``row_offset_y``."""
    col_step = tile_size + padding
    for y in range(tile_size):
        dst = canvas[row_offset_y + y]
        for x in range(tile_size):
            px = RGB_CHANNELS * x
            flame_r = (flame_render[y][px], flame_render[y][px + 1], flame_render[y][px + 2])
            gnm_r = (gnm_render[y][px], gnm_render[y][px + 1], gnm_render[y][px + 2])
            flame_c = (flame_recon[y][px], flame_recon[y][px + 1], flame_recon[y][px + 2])
            gnm_c = (gnm_recon[y][px], gnm_recon[y][px + 1], gnm_recon[y][px + 2])

            dst[px:px + 3] = bytes(flame_r)
            col1 = RGB_CHANNELS * (col_step + x)
            dst[col1:col1 + 3] = bytes(gnm_r)
            col2 = RGB_CHANNELS * (2 * col_step + x)
            dst[col2:col2 + 3] = bytes(signed_render_diff_rgb(flame_r, gnm_r, gain))
            col3 = RGB_CHANNELS * (3 * col_step + x)
            dst[col3:col3 + 3] = bytes(abs_reconstruction_diff_rgb(flame_c, gnm_c, gain))


def discover_sample_dirs(run_dir: Path) -> List[Path]:
    """Return sorted sample subdirectories containing both FLAME and GNM renders."""
    return sorted(
        entry
        for entry in run_dir.iterdir()
        if entry.is_dir()
        and (entry / 'flame_render.png').is_file()
        and (entry / 'gnm_render.png').is_file()
    )


def build_diff_heatmap(
    run_dir: Path,
    gain: float = 6.0,
    output_path: Optional[Path] = None,
) -> Path:
    """Compose and write the 4-column FLAME vs. GNM diff heatmap for ``run_dir``."""
    samples = discover_sample_dirs(run_dir)
    if not samples:
        raise ValueError(f'No sample folders with flame_render.png and gnm_render.png found in {run_dir}')

    width = TILE_SIZE * HEATMAP_COLUMNS + TILE_PADDING * (HEATMAP_COLUMNS - 1)
    height = TILE_SIZE * len(samples) + TILE_PADDING * (len(samples) - 1)
    canvas = [bytearray([255] * (width * RGB_CHANNELS)) for _ in range(height)]

    for sample_idx, sample_dir in enumerate(samples):
        _, _, flame_render = read_png_rgb(sample_dir / 'flame_render.png')
        _, _, gnm_render = read_png_rgb(sample_dir / 'gnm_render.png')
        _, _, flame_recon = read_png_rgb(sample_dir / 'flame_reconstruction.png')
        _, _, gnm_recon = read_png_rgb(sample_dir / 'gnm_reconstruction.png')
        compose_sample_row(
            canvas,
            row_offset_y=sample_idx * (TILE_SIZE + TILE_PADDING),
            flame_render=flame_render,
            gnm_render=gnm_render,
            flame_recon=flame_recon,
            gnm_recon=gnm_recon,
            gain=gain,
        )

    out_path = output_path or (run_dir / 'diff_heatmap.png')
    write_png_rgb(out_path, width, height, canvas)
    return out_path
