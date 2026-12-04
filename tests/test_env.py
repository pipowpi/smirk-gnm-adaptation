"""Unit tests for environment path resolution and Git provenance helpers."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from smirk_gnm.env import git_metadata, load_env_file, resolve_project_paths


class TestEnvHelpers(unittest.TestCase):
    def test_load_env_file_parses_quotes_and_expands_vars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / '.env'
            env_file.write_text(
                '# comment\n'
                'NFS_ROOT="/nfs/bigiris/add_disk0/user"\n'
                'SMIRK_REPO="$NFS_ROOT/smirk"\n'
                'GNM_MODEL=\'$NFS_ROOT/gnm_head.npz\'\n'
            )
            parsed = load_env_file(env_file)
            self.assertEqual(parsed['NFS_ROOT'], '/nfs/bigiris/add_disk0/user')
            self.assertEqual(parsed['SMIRK_REPO'], '/nfs/bigiris/add_disk0/user/smirk')
            self.assertEqual(parsed['GNM_MODEL'], '/nfs/bigiris/add_disk0/user/gnm_head.npz')

    def test_resolve_project_paths_respects_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / '.env'
            env_file.write_text('SMIRK_REPO="/from/file/smirk"\nGNM_REPO="/from/file/gnm"\n')
            prev = os.environ.get('SMIRK_REPO')
            try:
                os.environ['SMIRK_REPO'] = '/from/os/smirk'
                paths = resolve_project_paths(env_file)
                self.assertEqual(paths['smirk_repo'], Path('/from/os/smirk'))
                self.assertEqual(paths['gnm_repo'], Path('/from/file/gnm'))
            finally:
                if prev is None:
                    os.environ.pop('SMIRK_REPO', None)
                else:
                    os.environ['SMIRK_REPO'] = prev

    def test_git_metadata_returns_commit_and_branch(self) -> None:
        meta = git_metadata()
        self.assertIsInstance(meta['commit'], str)
        self.assertGreaterEqual(len(meta['commit']), 40)
        self.assertIsInstance(meta['branch'], str)
        self.assertIsInstance(meta['dirty'], bool)


if __name__ == '__main__':
    unittest.main()
