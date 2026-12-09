"""Stdlib unit tests for FEED video filtering, uniform frame sampling, and URL manifest parsing."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(REPO_ROOT / 'scripts')
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import extract_feed_frames as feed_extract


class TestExtractFeedFrames(unittest.TestCase):
    """Verify video filtering, uniform sampling, and manifest parsing without cv2 or network."""

    def test_should_include_video_filters_views_and_tongue(self) -> None:
        self.assertTrue(feed_extract.should_include_video(Path('MAU_strong_C.mp4'), ['C', 'L', 'R'], include_tongue=False))
        self.assertTrue(feed_extract.should_include_video(Path('blinks_L.mp4'), ['C', 'L', 'R'], include_tongue=False))
        self.assertFalse(feed_extract.should_include_video(Path('blinks_L.mp4'), ['C'], include_tongue=False))
        self.assertFalse(feed_extract.should_include_video(Path('tongue_em_C.mp4'), ['C', 'L', 'R'], include_tongue=False))
        self.assertTrue(feed_extract.should_include_video(Path('tongue_em_C.mp4'), ['C', 'L', 'R'], include_tongue=True))
        self.assertFalse(feed_extract.should_include_video(Path('notes.txt'), ['C', 'L', 'R'], include_tongue=True))

    def test_uniform_frame_indices(self) -> None:
        self.assertEqual(feed_extract.uniform_frame_indices(100, 5), [0, 25, 50, 74, 99])
        self.assertEqual(feed_extract.uniform_frame_indices(3, 10), [0, 1, 2])
        self.assertEqual(feed_extract.uniform_frame_indices(0, 5), [])

    def test_parse_gdrive_urls_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            urls_file = Path(tmp) / 'feed_urls.txt'
            urls_file.write_text(
                '# subject URL list\n\n'
                'ID_1 https://example.invalid/folders/id1\n'
                'ID_2 https://example.invalid/folders/id2\n'
            )
            entries = feed_extract.parse_gdrive_urls_file(urls_file)
            self.assertEqual(
                entries,
                [
                    ('ID_1', 'https://example.invalid/folders/id1'),
                    ('ID_2', 'https://example.invalid/folders/id2'),
                ],
            )


if __name__ == '__main__':
    unittest.main()
