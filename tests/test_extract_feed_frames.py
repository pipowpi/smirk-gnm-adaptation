"""Stdlib unit tests for FEED video filtering, uniform frame sampling, and archive/URL helpers."""
from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(REPO_ROOT / 'scripts')
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import extract_feed_frames as feed_extract


class TestExtractFeedFrames(unittest.TestCase):
    """Verify video filtering, uniform sampling, URL classification, and selective zip unpacking."""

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

    def test_parse_gdrive_url_classifies_files_and_folders(self) -> None:
        self.assertEqual(
            feed_extract.parse_gdrive_url('https://example.invalid/file/d/AbC_123-xyz/view?usp=drive_link'),
            ('file', 'AbC_123-xyz'),
        )
        self.assertEqual(
            feed_extract.parse_gdrive_url('https://example.invalid/uc?id=FileId99&export=download'),
            ('file', 'FileId99'),
        )
        self.assertEqual(
            feed_extract.parse_gdrive_url('https://example.invalid/drive/folders/FolderId123'),
            ('folder', 'https://example.invalid/drive/folders/FolderId123'),
        )
        self.assertEqual(feed_extract.parse_gdrive_url('BareFileId42'), ('file', 'BareFileId42'))

    def test_unpack_matching_archives_skips_tongue_and_deletes_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            archive = stage / 'ID_1.zip'
            with zipfile.ZipFile(archive, 'w') as zf:
                zf.writestr('ID_1/MAU_strong_C.mp4', b'fake-mp4')
                zf.writestr('ID_1/tongue_em_C.mp4', b'skip-me')
                zf.writestr('__MACOSX/ID_1/._MAU_strong_C.mp4', b'meta')

            unpacked = feed_extract.unpack_matching_archives(stage, ['C', 'L', 'R'], include_tongue=False)
            self.assertEqual(unpacked, 1)
            self.assertFalse(archive.exists())
            self.assertTrue((stage / 'MAU_strong_C.mp4').is_file())
            self.assertFalse((stage / 'tongue_em_C.mp4').exists())

    def test_parse_gdrive_urls_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            urls_file = Path(tmp) / 'feed_urls.txt'
            urls_file.write_text(
                '# subject URL list\n\n'
                'ID_1 https://example.invalid/file/d/id1/view\n'
                'ID_2 https://example.invalid/file/d/id2/view\n'
            )
            entries = feed_extract.parse_gdrive_urls_file(urls_file)
            self.assertEqual(
                entries,
                [
                    ('ID_1', 'https://example.invalid/file/d/id1/view'),
                    ('ID_2', 'https://example.invalid/file/d/id2/view'),
                ],
            )


if __name__ == '__main__':
    unittest.main()
