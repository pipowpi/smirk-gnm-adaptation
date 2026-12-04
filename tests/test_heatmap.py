"""Unit tests for pure-stdlib PNG I/O and FLAME vs. GNM error heatmap helpers."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from smirk_gnm.heatmap import (
    BACKGROUND_DIFF_RGB,
    HEATMAP_COLUMNS,
    TILE_PADDING,
    TILE_SIZE,
    abs_reconstruction_diff_rgb,
    build_diff_heatmap,
    paeth_predictor,
    read_png_rgb,
    signed_render_diff_rgb,
    unfilter_scanline,
    write_png_rgb,
)


class TestHeatmapHelpers(unittest.TestCase):
    def test_png_round_trip_preserves_pixels(self) -> None:
        rows = [
            bytearray([10, 20, 30, 40, 50, 60]),
            bytearray([70, 80, 90, 250, 128, 0]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.png'
            write_png_rgb(path, width=2, height=2, rows=rows)
            width, height, loaded = read_png_rgb(path)
            self.assertEqual((width, height), (2, 2))
            self.assertEqual(loaded, rows)

    def test_unfilter_scanline_inverts_all_png_filters(self) -> None:
        previous = bytearray([10, 20, 30, 40, 50, 60])
        target = bytearray([15, 25, 35, 55, 75, 95])

        # Filter 0: None
        self.assertEqual(unfilter_scanline(0, bytearray(target), previous), target)
        # Filter 1: Sub
        sub = bytearray([15, 25, 35, (55 - 15) & 0xFF, (75 - 25) & 0xFF, (95 - 35) & 0xFF])
        self.assertEqual(unfilter_scanline(1, sub, previous), target)
        # Filter 2: Up
        up = bytearray((target[i] - previous[i]) & 0xFF for i in range(6))
        self.assertEqual(unfilter_scanline(2, up, previous), target)
        # Filter 3: Average
        avg = bytearray([
            (15 - (10 >> 1)) & 0xFF,
            (25 - (20 >> 1)) & 0xFF,
            (35 - (30 >> 1)) & 0xFF,
            (55 - ((15 + 40) >> 1)) & 0xFF,
            (75 - ((25 + 50) >> 1)) & 0xFF,
            (95 - ((35 + 60) >> 1)) & 0xFF,
        ])
        self.assertEqual(unfilter_scanline(3, avg, previous), target)
        # Filter 4: Paeth
        paeth = bytearray()
        for idx in range(6):
            left = target[idx - 3] if idx >= 3 else 0
            up_val = previous[idx]
            up_left = previous[idx - 3] if idx >= 3 else 0
            paeth.append((target[idx] - paeth_predictor(left, up_val, up_left)) & 0xFF)
        self.assertEqual(unfilter_scanline(4, paeth, previous), target)

    def test_diff_color_mappings(self) -> None:
        self.assertEqual(signed_render_diff_rgb((0, 0, 0), (0, 0, 0), gain=6.0), BACKGROUND_DIFF_RGB)
        # Positive delta (GNM brighter) -> red tint
        self.assertEqual(signed_render_diff_rgb((100, 100, 100), (110, 110, 110), gain=6.0), (255, 195, 195))
        # Negative delta (FLAME brighter) -> blue tint
        self.assertEqual(signed_render_diff_rgb((110, 110, 110), (100, 100, 100), gain=6.0), (195, 195, 255))
        # Zero diff -> white
        self.assertEqual(signed_render_diff_rgb((100, 100, 100), (100, 100, 100), gain=6.0), (255, 255, 255))
        # Reconstruction abs diff
        self.assertEqual(abs_reconstruction_diff_rgb((100, 100, 100), (100, 100, 100), gain=6.0), (0, 0, 0))
        self.assertEqual(abs_reconstruction_diff_rgb((100, 100, 100), (110, 110, 110), gain=6.0), (84, 45, 12))

    def test_build_diff_heatmap_composes_expected_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            sample_dir = run_dir / '01_sample'
            sample_dir.mkdir()
            solid_row = bytearray([120, 120, 120] * TILE_SIZE)
            tile = [bytearray(solid_row) for _ in range(TILE_SIZE)]
            for filename in (
                'flame_render.png',
                'gnm_render.png',
                'flame_reconstruction.png',
                'gnm_reconstruction.png',
            ):
                write_png_rgb(sample_dir / filename, TILE_SIZE, TILE_SIZE, tile)

            out_path = build_diff_heatmap(run_dir, gain=6.0)
            self.assertTrue(out_path.is_file())
            width, height, _ = read_png_rgb(out_path)
            expected_width = TILE_SIZE * HEATMAP_COLUMNS + TILE_PADDING * (HEATMAP_COLUMNS - 1)
            self.assertEqual((width, height), (expected_width, TILE_SIZE))


if __name__ == '__main__':
    unittest.main()
