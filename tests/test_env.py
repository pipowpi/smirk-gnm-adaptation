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
                'PROJECT_ROOT="/data/project"\n'
                'SMIRK_REPO="$PROJECT_ROOT/smirk"\n'
                'GNM_MODEL=\'$PROJECT_ROOT/gnm_head.npz\'\n'
            )
            parsed = load_env_file(env_file)
            self.assertEqual(parsed['PROJECT_ROOT'], '/data/project')
            self.assertEqual(parsed['SMIRK_REPO'], '/data/project/smirk')
            self.assertEqual(parsed['GNM_MODEL'], '/data/project/gnm_head.npz')

    def test_resolve_project_paths_respects_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / '.env'
            env_file.write_text('SMIRK_REPO="/from/file/smirk"\nGNM_REPO="/from/file/gnm"\n')
            prev_smirk = os.environ.get('SMIRK_REPO')
            prev_gnm = os.environ.get('GNM_REPO')
            try:
                os.environ['SMIRK_REPO'] = '/from/os/smirk'
                os.environ.pop('GNM_REPO', None)
                paths = resolve_project_paths(env_file)
                self.assertEqual(paths['smirk_repo'], Path('/from/os/smirk'))
                self.assertEqual(paths['gnm_repo'], Path('/from/file/gnm'))
            finally:
                if prev_smirk is None:
                    os.environ.pop('SMIRK_REPO', None)
                else:
                    os.environ['SMIRK_REPO'] = prev_smirk
                if prev_gnm is None:
                    os.environ.pop('GNM_REPO', None)
                else:
                    os.environ['GNM_REPO'] = prev_gnm

    def test_git_metadata_returns_commit_and_branch(self) -> None:
        meta = git_metadata()
        self.assertIsInstance(meta['commit'], str)
        self.assertGreaterEqual(len(meta['commit']), 40)
        self.assertIsInstance(meta['branch'], str)
        self.assertIsInstance(meta['dirty'], bool)


if __name__ == '__main__':
    unittest.main()
