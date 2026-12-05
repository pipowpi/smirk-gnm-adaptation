"""Environment path resolution and Git provenance helpers."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_EXTERNAL_DIR = REPO_ROOT.parent


def load_env_file(env_path: Optional[Path] = None) -> Dict[str, str]:
    """Parse a simple ``KEY=VALUE`` ``.env`` file without overriding live env vars.

    Supports ``$HOME`` and ``~`` expansion plus single/double-quoted values.
    Missing files return an empty dict.
    """
    path = env_path or (REPO_ROOT / '.env')
    if not path.is_file():
        return {}

    parsed: Dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        # Expand previously parsed keys as well as OS environment variables.
        for prev_k, prev_v in parsed.items():
            value = value.replace(f'${prev_k}', prev_v)
        value = os.path.expanduser(os.path.expandvars(value))
        parsed[key] = value
    return parsed


def _default_smirk_checkpoint(smirk_repo: Path) -> Path:
    """Prefer baseline SMIRK's trained_models/SMIRK_em1.pt, falling back to pretrained_models/."""
    baseline = smirk_repo / 'trained_models/SMIRK_em1.pt'
    if baseline.is_file():
        return baseline
    fallback = smirk_repo / 'pretrained_models/SMIRK_em1.pt'
    return fallback if fallback.is_file() else baseline


def resolve_project_paths(env_path: Optional[Path] = None) -> Dict[str, Path]:
    """Resolve external SMIRK, GNM, and model asset paths from env or ``.env``.

    Precedence: active OS environment variables > ``.env`` file > local defaults.
    """
    file_env = load_env_file(env_path)

    def get_path(key: str, default: Path) -> Path:
        raw = os.environ.get(key) or file_env.get(key)
        return Path(os.path.expanduser(raw)) if raw else default

    smirk_repo = get_path('SMIRK_REPO', _DEFAULT_EXTERNAL_DIR / 'smirk')
    gnm_repo = get_path('GNM_REPO', _DEFAULT_EXTERNAL_DIR / 'gnm')
    gnm_model = get_path('GNM_MODEL', Path.home() / '.cache/gnm/models/v3_0/gnm_head.npz')
    smirk_ckpt = get_path('SMIRK_CHECKPOINT', _default_smirk_checkpoint(smirk_repo))
    flame_model = get_path('FLAME_MODEL', smirk_repo / 'assets/FLAME2020/generic_model.pkl')
    data_root = get_path('DATA_ROOT', REPO_ROOT / 'data')
    output_root = get_path('OUTPUT_ROOT', REPO_ROOT / 'outputs')
    return {
        'smirk_repo': smirk_repo,
        'gnm_repo': gnm_repo,
        'gnm_model': gnm_model,
        'smirk_checkpoint': smirk_ckpt,
        'flame_model': flame_model,
        'data_root': data_root,
        'output_root': output_root,
    }


def git_metadata(repo_dir: Optional[Path] = None) -> Dict[str, object]:
    """Return current Git commit hash, branch, and dirty flag for run provenance."""
    cwd = str(repo_dir or REPO_ROOT)
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        branch = subprocess.check_output(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip())
        return {'commit': commit, 'branch': branch, 'dirty': dirty}
    except (subprocess.SubprocessError, OSError):
        return {'commit': None, 'branch': None, 'dirty': None}
