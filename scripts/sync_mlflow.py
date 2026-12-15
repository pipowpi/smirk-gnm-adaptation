"""Backfill historical SMIRK-GNM experiments and sync future runs into local MLflow.

Requires the ``MLFLOW_HOME`` environment variable to point to an existing directory.
Stores SQLite metadata in ``$MLFLOW_HOME/mlflow.db`` and artifacts in ``$MLFLOW_HOME/mlruns``.

Usage (on laptop or server):
    export MLFLOW_HOME="$HOME/mlflow_store"
    python scripts/sync_mlflow.py --backfill --extra-artifacts-dir "/path/to/external_pngs"
    python scripts/sync_mlflow.py --ledger /path/to/outputs/experiment_runs.jsonl --eval-json /path/to/eval_feed.json
    mlflow ui --backend-store-uri "sqlite:///$MLFLOW_HOME/mlflow.db" --default-artifact-root "$MLFLOW_HOME/mlruns"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

LABEL_ALIASES: Dict[str, str] = {
    'SMIRK-FLAME (baseline)': 'SMIRK-FLAME',
    'S1-Robust': 'stage1_teacher_robust_aug',
    'S2-RobustSem': 'stage2_from_s1robust_semantic',
    'S2-ContactLap': 'stage2_contact_w100_lap150_10ep',
    'stage2_contact_w100_10ep': 'stage2_contact_w100',
}

# Verified CLI-override historical runs (reconstructed from docs/engineering_log.json & docs/EXPERIMENT_LOG.md)
# that inherited a base JSON config and overrode specific hyperparameters on the CLI.
HISTORICAL_CLI_RUNS: Dict[str, Dict[str, Any]] = {
    'stage2_selfsup_brow_only': {
        '_base': 'stage2_selfsup_feed',
        'brow_detail_weight': 4.0,
        'cycle_weight': 0.0,
    },
    'stage2_from_s1exp_brow_only': {
        '_base': 'stage2_selfsup_feed',
        'resume_rel': 'stage1_teacher_expressive/best.pt',
        'replay_max_samples': 8000,
        'brow_detail_weight': 4.0,
        'cycle_weight': 0.0,
    },
    'stage2_from_s1exp_smirk_cycle': {
        '_base': 'stage2_selfsup_smirk_cycle',
        'resume_rel': 'stage1_teacher_expressive/best.pt',
    },
    'stage2_from_s1exp_smirk_cycle_frozen_expr': {
        '_base': 'stage2_selfsup_smirk_cycle',
        'resume_rel': 'stage1_teacher_expressive/best.pt',
        'freeze_expression_backbone': True,
    },
    'stage2_zero_flame_scratch': {
        '_base': 'stage2_from_s1robust_semantic',
        'resume_rel': None,
        'allow_scratch_selfsup': True,
        'stage1_anchor_weight': 0.0,
        'freeze_shape': False,
        'epochs': 5,
    },
    'stage2_unfrozen_gen': {
        '_base': 'stage2_from_s1robust_semantic',
        'unfreeze_generator': True,
        'generator_lr': 1e-5,
        'epochs': 5,
    },
    'stage2_smooth_prior': {
        '_base': 'stage2_from_s1robust_semantic',
        'expr_prior_weight': 5e-3,
        'epochs': 5,
    },
    'stage2_laplacian_w500': {
        '_base': 'stage2_from_s1robust_semantic',
        'laplacian_weight': 500.0,
        'epochs': 5,
    },
    'stage2_laplacian_w2000_huber': {
        '_base': 'stage2_from_s1robust_semantic',
        'laplacian_weight': 2000.0,
        'detail_huber_beta': 0.02,
        'epochs': 5,
    },
    'stage2_contact_w100': {
        '_base': 'stage2_from_s1robust_semantic',
        'contact_weight': 100.0,
        'laplacian_weight': 0.0,
        'epochs': 10,
    },
    'opt2_trackA_clay_adapter_10ep': {
        '_base': 'stage2_contact_w100_lap150_10ep',
        'clay_adapter_channels': 32,
        'sapiens2_weight': 0.0,
        'gan_weight': 0.0,
        'epochs': 10,
    },
    'opt2_trackB_unfrozen_gen_gan_10ep': {
        '_base': 'stage2_contact_w100_lap150_10ep',
        'unfreeze_generator': True,
        'sapiens2_weight': 0.0,
        'gan_weight': 0.02,
        'epochs': 10,
    },
    'opt2_trackC_clay_sapiens2_resumed_9ep': {
        '_base': 'stage2_contact_w100_lap150_10ep',
        'clay_adapter_channels': 32,
        'sapiens2_weight': 0.15,
        'gan_weight': 0.0,
        'epochs': 9,
    },
    'opt2_trackC_plus_frozen_enc_gan_4ep': {
        '_base': 'stage2_contact_w100_lap150_10ep',
        'resume_rel': 'opt2_trackC_clay_sapiens2_resumed_9ep/best.pt',
        'freeze_encoder': True,
        'unfreeze_generator': True,
        'clay_adapter_channels': 32,
        'gan_weight': 0.02,
        'epochs': 4,
    },
    'stage2_native_mp68_spectral_sap2_5ep': {
        '_base': 'stage2_contact_w100_lap150_10ep',
        'clay_adapter_channels': 32,
        'spectral_prior_power': 0.75,
        'native_mediapipe_68': True,
        'sapiens2_weight': 0.12,
        'epochs': 5,
    },
}

# External diagnostic PNGs stored outside Git (synced via --extra-artifacts-dir).
EXTERNAL_ARTIFACT_RULES: Dict[str, List[str]] = {
    'oracle_ood_fit_comparison.png': ['stage2_contact_w100_lap150_10ep'],
    'mediapipe_ceiling_audit.png': ['stage2_contact_w100_lap150_10ep', 'SMIRK-FLAME'],
    'dyn_gradbal_genadapt_clay_compare.png': [
        'stage2_dyn_gradbal_10ep',
        'stage2_gnm_gen_adapted_10ep',
        'stage2_contact_w100_lap150_10ep',
    ],
    'fig1_pareto_2d_vs_3d.png': ['stage2_contact_w100_lap150_10ep'],
    'fig2_region_nme_and_paired_ci.png': ['stage2_contact_w100_lap150_10ep', 'SMIRK-FLAME'],
    'fig3_latency_and_shape_invariance.png': ['stage2_contact_w100_lap150_10ep', 'SMIRK-FLAME'],
    'opt2_ABC_clay_recon_gallery.png': [
        'opt2_trackA_clay_adapter_10ep',
        'opt2_trackB_unfrozen_gen_gan_10ep',
        'opt2_trackC_clay_sapiens2_resumed_9ep',
    ],
    'trackC_plus_gan_gallery.png': [
        'opt2_trackC_clay_sapiens2_resumed_9ep',
        'opt2_trackC_plus_frozen_enc_gan_4ep',
    ],
    'gnm_mediapipe_68_verify.png': ['stage2_native_mp68_spectral_sap2_5ep'],
    'native_mp68_ep1_check.png': ['stage2_native_mp68_spectral_sap2_5ep'],
    'native_mp68_ep5_check.png': ['stage2_native_mp68_spectral_sap2_5ep'],
    'native_mp68_gan_gallery.png': [
        'opt2_native_mp68_frozen_enc_gan_4ep',
        'opt2_trackC_plus_frozen_enc_gan_4ep',
    ],
    'native_mp68_gan_sharp_gallery.png': [
        'opt2_native_mp68_frozen_enc_gan_sharp_4ep',
        'opt2_trackC_plus_frozen_enc_gan_4ep',
    ],
}

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg'}


def resolve_mlflow_home() -> Path:
    """Validate and return the ``MLFLOW_HOME`` directory; raise if unset or invalid."""
    raw = os.environ.get('MLFLOW_HOME', '').strip()
    if not raw:
        raise RuntimeError(
            'MLFLOW_HOME environment variable is not set. '
            'Create a directory (e.g., mkdir -p ~/mlflow_store) and export MLFLOW_HOME before running.'
        )
    path = Path(os.path.expandvars(raw)).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f'MLFLOW_HOME points to a non-existent directory: {path}. Create it first (mkdir -p).'
        )
    if not path.is_dir():
        raise NotADirectoryError(f'MLFLOW_HOME must be a directory, got file: {path}')
    return path


def _canonical_name(label: str) -> str:
    return LABEL_ALIASES.get(label, label)


def _flatten_numeric(prefix: str, obj: Any, out: Dict[str, float]) -> None:
    """Flatten nested numeric dicts into MLflow-safe metric keys."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out[prefix] = float(obj)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in {'includes_zero', 'n'}:
                continue
            key = f'{prefix}.{k}' if prefix else str(k)
            _flatten_numeric(key, v, out)


def _load_configs(configs_dir: Path) -> Dict[str, Dict[str, Any]]:
    configs: Dict[str, Dict[str, Any]] = {}
    for p in sorted(configs_dir.glob('*.json')):
        cfg = json.loads(p.read_text())
        name = cfg.get('run_name', p.stem)
        configs[name] = cfg
    return configs


def _dataset_summary_for_rel(rel_path: Optional[str], datasets_meta: Dict[str, Any]) -> str:
    """Map a processed dataset_rel path to its source/split summary from configs/datasets.json."""
    if not rel_path:
        return 'none'
    ds = datasets_meta.get('datasets', {})
    if 'feed' in rel_path:
        info = ds.get('feed', {})
        return f"FEED ({info.get('split_strategy', 'by_folder')}, 9 subj: 7 train / 2 unseen val)"
    if 'celeba_ffhq_20k' in rel_path:
        info = ds.get('celeba_ffhq_20k', {})
        ids = '+'.join(info.get('dataset_ids', ['celeba', 'ffhq']))
        return f"CelebA+FFHQ 20k ({ids}, {info.get('split_strategy', 'random')}, val={info.get('val_ratio', 0.1)})"
    if 'celeba_5k' in rel_path:
        info = ds.get('celeba_5k', {})
        return f"CelebA 5k ({info.get('dataset_id', 'flwrlabs/celeba')}, {info.get('split_strategy', 'random')}, val={info.get('val_ratio', 0.1)})"
    return str(rel_path)


def _build_model_and_target_params(
    run_name: str,
    cfg: Dict[str, Any],
    datasets_meta: Dict[str, Any],
) -> Dict[str, str]:
    """Build rich model architecture, parameter class, dataset config, and target metadata."""
    if run_name == 'SMIRK-FLAME':
        return {
            'model.architecture': 'SmirkEncoder (3x MobileNetV3-Large) + Frozen SmirkGenerator',
            'model.3dmm': 'FLAME (5,023 verts, non-commercial license)',
            'model.active_dims': '300 shape + 50 expr + 3 jaw + 3 pose + 3 cam',
            'model.zero_flame_at_train': 'False',
            'model.zero_flame_at_inference': 'False',
            'dataset.primary': 'Upstream pretrained SMIRK (CVPR 2024)',
            'dataset.eval_splits': 'feed_v1 val (N=300), celeba_ffhq_20k_v1 val (N=300), dafoe.mp4 (99f)',
            'target.train_supervision': 'Upstream SMIRK self-supervised + cycle + GAN',
            'target.eval_table2': 'real RGB input photo (fresh 5-ep UNet, seed=42)',
            'target.eval_nme': 'MediaPipe 2D landmarks',
        }

    stage = str(cfg.get('stage', 'unknown'))
    full_dims = bool(cfg.get('full_dims', False))
    freeze_shape = bool(cfg.get('freeze_shape', False))
    freeze_expr_bb = bool(cfg.get('freeze_expression_backbone', False))
    unfreeze_gen = bool(cfg.get('unfreeze_generator', False))

    trainable: List[str] = []
    frozen: List[str] = ['GNM (17,821 verts)']
    if freeze_shape:
        frozen.append('shape_encoder')
    else:
        trainable.append('shape_encoder')
    if freeze_expr_bb:
        trainable.append('expression_head')
        frozen.append('expression_backbone')
    else:
        trainable.append('expression_encoder')
    trainable.append('pose_encoder')
    if unfreeze_gen:
        trainable.append('SmirkGenerator')
    else:
        frozen.append('SmirkGenerator')

    primary_rel = cfg.get('dataset_rel')
    replay_rel = cfg.get('replay_dataset_rel')
    supervision = (
        'frozen SMIRK-FLAME clay render + FLAME 68 landmarks + frozen-generator RGB'
        if stage == 'teacher'
        else 'zero-FLAME real RGB photo (L1/Grad/VGG16/DINOv2) + MediaPipe 2D LM + S1 anchor + 3D contact/Laplacian'
    )
    return {
        'model.architecture': 'GNMEncoder (3x MobileNetV3-Large) + GNMRenderer (hockey_mask) + SmirkGenerator',
        'model.3dmm': 'Apache-2.0 Google GNM (17,821 verts, hockey_mask 8,870 tris)',
        'model.active_dims': (
            '253 id + 383 expr + 6 pose/cam'
            if full_dims
            else '170 facial id + 350 regional expr + 6 pose/cam (33 tongue/pupil zeroed)'
        ),
        'model.trainable_modules': ', '.join(trainable),
        'model.frozen_modules': ', '.join(frozen),
        'model.zero_flame_at_train': str(stage == 'selfsup'),
        'model.zero_flame_at_inference': 'True',
        'dataset.primary_rel': str(primary_rel or 'n/a'),
        'dataset.primary_summary': _dataset_summary_for_rel(primary_rel, datasets_meta),
        'dataset.replay_rel': str(replay_rel or 'none'),
        'dataset.replay_summary': _dataset_summary_for_rel(replay_rel, datasets_meta),
        'dataset.eval_splits': 'feed_v1 val (N=300), celeba_ffhq_20k_v1 val (N=300)',
        'target.train_supervision': supervision,
        'target.eval_table2': 'real RGB input photo (fresh 5-ep UNet, seed=42)',
        'target.eval_nme': 'MediaPipe 2D landmarks',
        'target.eval_mesh3d': 'Procrustes FLAME parity (mm) + intrinsic canonical 3D contact/Laplacian',
    }


def _collect_historical_runs(repo_root: Path) -> Dict[str, Dict[str, Any]]:
    """Aggregate hyperparameters, dataset configs, model info, metrics, and figures."""
    runs: Dict[str, Dict[str, Any]] = {}
    datasets_meta_path = repo_root / 'configs' / 'datasets.json'
    datasets_meta = json.loads(datasets_meta_path.read_text()) if datasets_meta_path.is_file() else {}
    configs_dir = repo_root / 'configs' / 'experiments'
    committed_cfgs = _load_configs(configs_dir)

    # Expand CLI-override historical runs on top of their base committed JSON configs.
    all_cfgs: Dict[str, Dict[str, Any]] = dict(committed_cfgs)
    for cli_name, overrides in HISTORICAL_CLI_RUNS.items():
        if cli_name in all_cfgs:
            continue
        base_name = overrides.get('_base')
        merged = dict(committed_cfgs.get(base_name, {}))
        for k, v in overrides.items():
            if k != '_base':
                merged[k] = v
        merged['run_name'] = cli_name
        all_cfgs[cli_name] = merged

    def _ensure(name: str) -> Dict[str, Any]:
        if name not in runs:
            runs[name] = {
                'params': {},
                'metrics': {},
                'tags': {'source': 'historical_backfill'},
                'artifacts': [],
                'step_metrics': {},
            }
        return runs[name]

    # 1. Populate all known configs (committed + reconstructed CLI runs) + baseline SMIRK-FLAME.
    for name, cfg in all_cfgs.items():
        rec = _ensure(name)
        for k, v in cfg.items():
            rec['params'][k] = str(v)
        rec['params'].update(_build_model_and_target_params(name, cfg, datasets_meta))
        rec['tags']['stage'] = str(cfg.get('stage', 'unknown'))
        cfg_file = configs_dir / f'{name}.json'
        if cfg_file.is_file():
            rec['tags']['config_file'] = f'configs/experiments/{name}.json'
            rec['artifacts'].append(cfg_file)
        else:
            rec['tags']['config_file'] = f"cli_override_from:{HISTORICAL_CLI_RUNS.get(name, {}).get('_base', 'unknown')}"
        if datasets_meta_path.is_file():
            rec['artifacts'].append(datasets_meta_path)

    flame_rec = _ensure('SMIRK-FLAME')
    flame_rec['params'].update(_build_model_and_target_params('SMIRK-FLAME', {}, datasets_meta))
    flame_rec['tags']['stage'] = 'baseline'

    # 2. Local eval_encoder JSONs (ablation ladder, causal, smooth, laplacian, contact, mesh3d).
    results_root = repo_root / 'docs' / 'results'
    for jp in sorted(results_root.rglob('eval_*.json')):
        if jp.name == 'eval_smirk_table2_unet.json':
            continue
        _ingest_eval_json(jp, runs, all_cfgs, datasets_meta)

    # 3. SMIRK Table 2 fresh 5-epoch UNet benchmark JSON.
    t2_path = results_root / 'smirk_benchmark' / 'eval_smirk_table2_unet.json'
    if t2_path.is_file():
        _ingest_eval_json(t2_path, runs, all_cfgs, datasets_meta)

    # 4. Temporal video jitter JSON (dafoe.mp4).
    jitter_path = results_root / 'research_exp' / 'dafoe_final_jitter.json'
    if jitter_path.is_file():
        jdata = json.loads(jitter_path.read_text())
        for row in jdata.get('results', []):
            name = _canonical_name(str(row.get('label', 'unknown')))
            rec = _ensure(name)
            if isinstance(row.get('render_temporal_l1'), (int, float)):
                rec['metrics']['dafoe.render_temporal_l1'] = float(row['render_temporal_l1'])
            if isinstance(row.get('gpu_latency_ms'), (int, float)):
                rec['metrics']['dafoe.gpu_latency_ms'] = float(row['gpu_latency_ms'])
            if isinstance(row.get('jitter_accel_iod'), dict):
                _flatten_numeric('dafoe.jitter', row['jitter_accel_iod'], rec['metrics'])

    # 5. Attach all curated PNG artifacts in docs/results/ to matching runs.
    artifact_map: Dict[str, List[Path]] = {
        'SMIRK-FLAME': [
            results_root / 'cv_upgrade' / 'smirk_flame_demo' / 'test_image1.png',
            results_root / 'cv_upgrade' / 'smirk_flame_demo' / 'test_image2.png',
            results_root / 'phase1_hockey_mask' / 'comparison.png',
            results_root / 'phase1_hockey_mask' / 'diff_heatmap.png',
            results_root / 'research_exp' / 'michael_basis_ceiling.png',
            results_root / 'cv_upgrade' / 'final_comparison_gallery.png',
        ],
        'stage1_teacher_celeba_5k_v2': [
            results_root / 'stage1_teacher_celeba_5k_v2' / 'val_epoch_0015.png',
            results_root / 'stage1_teacher_celeba_5k_v2' / 'demo_test_image1.png',
        ],
        'stage1_teacher_celeba_ffhq_20k': [
            results_root / 'stage1_teacher_celeba_ffhq_20k' / 'val_epoch_0015.png',
            results_root / 'stage1_teacher_celeba_ffhq_20k' / 'demo_test_image1.png',
            results_root / 'stage1_teacher_celeba_ffhq_20k' / 'demo_test_image2.png',
        ],
        'stage1_teacher_expressive': [
            results_root / 'stage1_teacher_expressive' / 'val_epoch_0015.png',
            results_root / 'stage1_teacher_expressive' / 'test_image1.png',
            results_root / 'stage1_teacher_expressive' / 'test_image2.png',
        ],
        'stage1_teacher_robust_aug': [
            results_root / 'cv_upgrade' / 'stage1_teacher_robust_aug' / 'test_image1.png',
            results_root / 'cv_upgrade' / 'stage1_teacher_robust_aug' / 'test_image2.png',
            results_root / 'cv_upgrade' / 'ablation_progression_clay_boxes.png',
            results_root / 'cv_upgrade' / 'ablation_progression_clay_clean.png',
        ],
        'stage2_selfsup_feed': [
            results_root / 'stage2_selfsup_feed' / 'val_epoch_0010.png',
            results_root / 'stage2_selfsup_feed' / 'test_image1.png',
            results_root / 'stage2_selfsup_feed' / 'test_image2.png',
        ],
        'stage2_selfsup_brow_only': [
            results_root / 'ablation_compare' / 'stage2_selfsup_brow_only' / 'test_image1.png',
            results_root / 'ablation_compare' / 'stage2_selfsup_brow_only' / 'test_image2.png',
        ],
        'stage2_from_s1exp_brow_only': [
            results_root / 'ablation_compare' / 'stage2_from_s1exp_brow_only' / 'test_image1.png',
            results_root / 'ablation_compare' / 'stage2_from_s1exp_brow_only' / 'test_image2.png',
        ],
        'stage2_from_s1exp_smirk_cycle': [
            results_root / 'ablation_compare' / 'stage2_from_s1exp_smirk_cycle' / 'test_image1.png',
            results_root / 'ablation_compare' / 'stage2_from_s1exp_smirk_cycle' / 'test_image2.png',
        ],
        'stage2_from_s1exp_smirk_cycle_frozen_expr': [
            results_root / 'ablation_compare' / 'stage2_from_s1exp_smirk_cycle_frozen_expr' / 'test_image1.png',
            results_root / 'ablation_compare' / 'stage2_from_s1exp_smirk_cycle_frozen_expr' / 'test_image2.png',
        ],
        'stage2_from_s1exp_semantic': [
            results_root / 'cv_upgrade' / 'stage2_from_s1exp_semantic' / 'test_image1.png',
            results_root / 'cv_upgrade' / 'stage2_from_s1exp_semantic' / 'test_image2.png',
            results_root / 'cv_upgrade' / 'final_comparison_gallery.png',
        ],
        'stage2_from_s1robust_semantic': [
            results_root / 'cv_upgrade' / 'ablation_progression_clay_boxes.png',
            results_root / 'cv_upgrade' / 'ablation_progression_clay_clean.png',
            results_root / 'cv_upgrade' / 'final_comparison_gallery.png',
            results_root / 'research_exp' / 'contact_stage2_clay_compare.png',
            results_root / 'research_exp' / 'smooth_stage2_clay_compare.png',
            results_root / 'research_exp' / 'laplacian_stage2_clay_compare.png',
            results_root / 'research_exp' / 'dafoe_clay_compare_keyframes.png',
            results_root / 'research_exp' / 'transfer_grid_4x4_clay.png',
            results_root / 'research_exp' / 'transfer_grid_4x4_recon.png',
        ],
        'stage2_zero_flame_scratch': [
            results_root / 'research_exp' / 'val_zero_flame_scratch_ep5.png',
        ],
        'stage2_unfrozen_gen': [
            results_root / 'research_exp' / 'val_unfrozen_gen_ep3.png',
            results_root / 'research_exp' / 'transfer_unfrozen_recon.png',
        ],
        'stage2_smooth_prior': [
            results_root / 'research_exp' / 'val_smooth_prior_ep5.png',
            results_root / 'research_exp' / 'smooth_stage2_clay_compare.png',
        ],
        'stage2_laplacian_w500': [
            results_root / 'research_exp' / 'val_laplacian_w500_ep5.png',
            results_root / 'research_exp' / 'laplacian_stage2_clay_compare.png',
        ],
        'stage2_laplacian_w2000_huber': [
            results_root / 'research_exp' / 'val_laplacian_w2000_huber_ep5.png',
            results_root / 'research_exp' / 'laplacian_stage2_clay_compare.png',
            results_root / 'research_exp' / 'dafoe_clay_compare_keyframes.png',
        ],
        'stage2_contact_w100': [
            results_root / 'research_exp' / 'val_contact_w100_ep10.png',
            results_root / 'research_exp' / 'contact_stage2_clay_compare.png',
        ],
        'stage2_contact_w100_lap150_10ep': [
            results_root / 'research_exp' / 'val_contact_w100_lap150_ep10.png',
            results_root / 'research_exp' / 'contact_stage2_clay_compare.png',
            results_root / 'research_exp' / 'contact_stage2_full_appendix.png',
            results_root / 'research_exp' / 'contact_stage2_clay_preview.png',
            results_root / 'research_exp' / 'dafoe_final_compare_keyframes.png',
            results_root / 'research_exp' / 'transfer_final_4x4_clay.png',
            results_root / 'research_exp' / 'transfer_final_4x4_recon.png',
            results_root / 'research_exp' / 'michael_basis_ceiling.png',
            results_root / 'cv_upgrade' / 'ablation_progression_clay_boxes.png',
            results_root / 'cv_upgrade' / 'ablation_progression_full_appendix.png',
            results_root / 'cv_upgrade' / 'ablation_progression_preview.png',
            results_root / 'cv_upgrade' / 'ablation_progression_clay_clean.png',
            results_root / 'cv_upgrade' / 'final_comparison_gallery.png',
        ],
        'opt2_trackC_plus_frozen_enc_gan_4ep': [
            results_root / 'option2_gan' / 'option2_gan_showcase.png',
        ],
        'stage2_native_mp68_spectral_sap2_5ep': [
            results_root / 'option2_gan' / 'gnm_mediapipe_68_verify.png',
            results_root / 'option2_gan' / 'option2_gan_showcase.png',
        ],
    }
    for name, paths in artifact_map.items():
        if name in runs:
            runs[name]['artifacts'].extend([p for p in paths if p.is_file()])

    return runs


def _ingest_eval_json(
    jp: Path,
    runs: Dict[str, Dict[str, Any]],
    all_cfgs: Dict[str, Dict[str, Any]],
    datasets_meta: Dict[str, Any],
    attach_artifact: bool = False,
) -> List[str]:
    """Ingest an eval_encoder.py or eval_smirk_table2_unet.py JSON into ``runs``."""
    data = json.loads(jp.read_text())
    touched: List[str] = []

    def _ensure(name: str) -> Dict[str, Any]:
        if name not in runs:
            runs[name] = {
                'params': {},
                'metrics': {},
                'tags': {'source': 'eval_json'},
                'artifacts': [],
                'step_metrics': {},
            }
        return runs[name]

    if 'eval_results' in data and isinstance(data['eval_results'], dict):
        for split_name, payload in (data.get('eval_results') or {}).items():
            split_tag = 'feed' if 'feed' in split_name.lower() else 'celeba'
            for row in payload.get('rows', []):
                name = _canonical_name(str(row.get('label', 'unknown')))
                rec = _ensure(name)
                for mk in ('face_l1', 'vgg_loss', 'mouth_l1', 'alexnet_dist', 'psnr_db', 'ssim'):
                    if isinstance(row.get(mk), (int, float)):
                        rec['metrics'][f'table2.{split_tag}.{mk}'] = float(row[mk])
                if attach_artifact:
                    rec['artifacts'].append(jp)
                touched.append(name)
        for label, hist in (data.get('train_histories') or {}).items():
            name = _canonical_name(label)
            rec = _ensure(name)
            for ep_rec in hist:
                step = int(ep_rec['epoch'])
                rec['step_metrics'].setdefault(step, {})['table2.unet_train_total'] = float(ep_rec['train_total'])
                rec['step_metrics'][step]['table2.unet_train_l1'] = float(ep_rec['train_l1'])
                rec['step_metrics'][step]['table2.unet_train_vgg'] = float(ep_rec['train_vgg'])
        return sorted(set(touched))

    data_dir_str = str(data.get('data_dir', '')).lower()
    split_tag = 'feed' if 'feed' in data_dir_str or 'feed' in jp.stem.lower() else 'celeba'
    for row in data.get('results', []):
        name = _canonical_name(str(row.get('label', 'unknown')))
        rec = _ensure(name)
        if name not in all_cfgs and name != 'SMIRK-FLAME' and not rec['params']:
            rec['params'].update(
                _build_model_and_target_params(name, {'stage': row.get('stage', 'unknown')}, datasets_meta)
            )
        if row.get('stage'):
            rec['tags']['stage'] = str(row['stage'])
        if row.get('epoch') is not None:
            rec['params'].setdefault('eval_epoch', str(row['epoch']))
        for metric_key in (
            'silhouette_iou', 'render_l1', 'render_grad_l1', 'inner_nme_mp',
            'recon_face_l1', 'recon_mouth_l1', 'psnr_db', 'ssim',
            'alexnet_dist', 'dinov2_sim', 'gpu_latency_ms',
        ):
            if isinstance(row.get(metric_key), (int, float)):
                rec['metrics'][f'{split_tag}.{metric_key}'] = float(row[metric_key])
        if isinstance(row.get('region_nme_mp'), dict):
            _flatten_numeric(f'{split_tag}.nme', row['region_nme_mp'], rec['metrics'])
        if isinstance(row.get('mesh_3d'), dict):
            _flatten_numeric(f'{split_tag}.mesh3d', row['mesh_3d'], rec['metrics'])
        if attach_artifact:
            rec['artifacts'].append(jp)
        touched.append(name)
    return sorted(set(touched))


def _discover_extra_artifacts(
    extra_dirs: Sequence[Path],
    known_run_names: Iterable[str],
) -> Dict[str, List[Path]]:
    """Discover external PNG/JPG/JSON artifacts in ``extra_dirs`` and map them to runs."""
    known = sorted(set(known_run_names))
    found: Dict[str, List[Path]] = {}

    def _add(run_name: str, path: Path) -> None:
        bucket = found.setdefault(run_name, [])
        if path not in bucket:
            bucket.append(path)

    for raw_dir in extra_dirs:
        base = raw_dir.expanduser().resolve()
        if not base.is_dir():
            continue
        # 1. Explicit diagnostic filename rules (top-level and vision_lead_checks/).
        search_roots = [base]
        vlc = base / 'vision_lead_checks'
        if vlc.is_dir():
            search_roots.append(vlc)
        for sroot in search_roots:
            for fname, targets in EXTERNAL_ARTIFACT_RULES.items():
                cand = sroot / fname
                if cand.is_file():
                    for run_name in targets:
                        _add(run_name, cand)
        # 2. Convention matching: <extra_dir>/<run_name>/* and <extra_dir>/<run_name>*.png.
        for run_name in known:
            sub = base / run_name
            if sub.is_dir():
                for child in sorted(sub.iterdir()):
                    if child.is_file() and child.suffix.lower() in (IMAGE_EXTENSIONS | {'.json'}):
                        _add(run_name, child)
            for child in sorted(base.glob(f'{run_name}*')):
                if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS:
                    _add(run_name, child)
    return found


def _short_digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]


def _build_run_description(run_name: str, params: Dict[str, str], tags: Dict[str, str]) -> str:
    """Build concise Markdown shown in MLflow's native Description panel (mlflow.note.content)."""
    stage = tags.get('stage') or params.get('stage', 'unknown')
    lines = [
        f"**Run**: `{run_name}` (`stage={stage}`)",
        f"- **Architecture**: {params.get('model.architecture', 'n/a')}",
        f"- **3DMM**: {params.get('model.3dmm', 'n/a')}",
        f"- **Active dims**: {params.get('model.active_dims', 'n/a')}",
    ]
    if params.get('model.trainable_modules'):
        lines.append(
            f"- **Trainable / Frozen**: `{params['model.trainable_modules']}` / "
            f"`{params.get('model.frozen_modules', 'n/a')}`"
        )
    primary = params.get('dataset.primary_summary') or params.get('dataset.primary', 'n/a')
    replay = params.get('dataset.replay_summary')
    ds_line = f"- **Datasets**: primary = {primary}"
    if replay and replay != 'none':
        ds_line += f"; replay = {replay}"
    lines.append(ds_line)
    if params.get('target.train_supervision'):
        lines.append(f"- **Supervision**: {params['target.train_supervision']}")
    weight_keys = (
        'contact_weight', 'laplacian_weight', 'selfsup_lip_weight', 'scrunch_weight',
        'brow_detail_weight', 'selfsup_lm_weight', 'roi_perceptual_weight', 'roi_semantic_weight',
        'perceptual_weight', 'semantic_weight', 'stage1_anchor_weight', 'cycle_weight',
    )
    active_weights = [f'{k}={params[k]}' for k in weight_keys if k in params]
    if active_weights:
        lines.append(f"- **Loss weights**: {', '.join(active_weights)}")
    ckpt = (
        'upstream SMIRK pretrained (CVPR 2024)'
        if run_name == 'SMIRK-FLAME'
        else f'$OUTPUT_ROOT/{run_name}/best.pt'
    )
    lines.append(f"- **Checkpoint (external)**: `{ckpt}`")
    return '\n'.join(lines)


def _dataset_source_spec(rel_path: str) -> Tuple[str, str]:
    """Return canonical (dataset_name, portable_source_ref) with zero private paths."""
    low = rel_path.lower()
    if 'feed' in low:
        return ('feed_v1', 'configs/datasets.json#feed')
    if 'celeba_ffhq_20k' in low:
        return ('celeba_ffhq_20k_v1', 'configs/datasets.json#celeba_ffhq_20k')
    if 'celeba_5k' in low:
        return ('celeba_5k_v1', 'configs/datasets.json#celeba_5k')
    clean = Path(rel_path).name or rel_path
    return (clean, f'configs/datasets.json#{clean}')


def _build_dataset_specs(
    run_name: str,
    params: Dict[str, str],
    metrics: Dict[str, float],
) -> List[Dict[str, str]]:
    """Build metadata-only dataset specs for MLflow's native Datasets panel."""
    specs: List[Dict[str, str]] = []
    manifest_hash = params.get('dataset.manifest_sha256', '')[:8]

    if run_name == 'SMIRK-FLAME':
        specs.append({
            'name': 'smirk_upstream_cvpr2024',
            'source_ref': 'configs/datasets.json#smirk_upstream',
            'digest': _short_digest('smirk_upstream_cvpr2024'),
            'context': 'training',
        })
    else:
        primary_rel = params.get('dataset.primary_rel') or params.get('dataset_rel') or params.get('dataset.primary')
        if primary_rel and primary_rel not in {'n/a', 'none'}:
            ds_name, ds_ref = _dataset_source_spec(primary_rel)
            summary = params.get('dataset.primary_summary', primary_rel)
            specs.append({
                'name': ds_name,
                'source_ref': ds_ref,
                'digest': manifest_hash or _short_digest(f'{ds_name}|{summary}'),
                'context': 'training',
            })
        replay_rel = params.get('dataset.replay_rel') or params.get('replay_dataset_rel') or params.get('dataset.replay')
        if replay_rel and replay_rel not in {'n/a', 'none', 'None'}:
            ds_name, ds_ref = _dataset_source_spec(replay_rel)
            summary = params.get('dataset.replay_summary', replay_rel)
            specs.append({
                'name': ds_name,
                'source_ref': ds_ref,
                'digest': _short_digest(f'{ds_name}|{summary}|max={params.get("replay_max_samples", "all")}'),
                'context': 'replay',
            })

    if any(k.startswith(('feed.', 'table2.feed.')) for k in metrics):
        specs.append({
            'name': 'feed_v1_val_300',
            'source_ref': 'configs/datasets.json#feed_val_300',
            'digest': _short_digest('feed_v1_val_300'),
            'context': 'evaluation',
        })
    if any(k.startswith(('celeba.', 'table2.celeba.')) for k in metrics):
        specs.append({
            'name': 'celeba_ffhq_20k_v1_val_300',
            'source_ref': 'configs/datasets.json#celeba_ffhq_20k_val_300',
            'digest': _short_digest('celeba_ffhq_20k_v1_val_300'),
            'context': 'evaluation',
        })
    if any(k.startswith('dafoe.') for k in metrics):
        specs.append({
            'name': 'dafoe_mp4_99f',
            'source_ref': 'samples/dafoe.mp4',
            'digest': _short_digest('dafoe_mp4_99f'),
            'context': 'evaluation',
        })
    return specs


def _log_native_datasets(
    mlflow: Any,
    existing_inputs: Iterable[Any],
    specs: List[Dict[str, str]],
) -> None:
    """Log metadata-only MetaDataset entries to MLflow's native Datasets widget (idempotent)."""
    if not specs or not hasattr(mlflow, 'log_input'):
        return
    try:
        from mlflow.data.http_dataset_source import HTTPDatasetSource
        from mlflow.data.meta_dataset import MetaDataset
    except ImportError:
        return

    logged_keys = set()
    for di in existing_inputs:
        ds_name = getattr(getattr(di, 'dataset', None), 'name', None)
        ctx = None
        for tag in getattr(di, 'tags', []) or []:
            if getattr(tag, 'key', '') == 'mlflow.data.context':
                ctx = getattr(tag, 'value', None)
        if ds_name:
            logged_keys.add((ds_name, ctx))

    for spec in specs:
        key = (spec['name'], spec['context'])
        if key in logged_keys:
            continue
        source = HTTPDatasetSource(url=spec['source_ref'])
        ds = MetaDataset(source=source, name=spec['name'], digest=spec['digest'])
        mlflow.log_input(ds, context=spec['context'])
        logged_keys.add(key)


def _ensure_external_logged_model(
    mlflow: Any,
    experiment_id: str,
    run_id: str,
    run_name: str,
    params: Dict[str, str],
    tags: Dict[str, str],
) -> None:
    """Create a lightweight MLflow 3 External LoggedModel linked to the run (idempotent)."""
    if not hasattr(mlflow, 'create_external_model'):
        return
    try:
        if hasattr(mlflow, 'search_logged_models'):
            found = mlflow.search_logged_models(
                experiment_ids=[experiment_id],
                filter_string=f"name = '{run_name}'",
                max_results=1,
            )
            if len(found) > 0:
                return
        model_params = {
            k: str(v)[:250]
            for k, v in params.items()
            if k.startswith('model.') or k in {
                'stage', 'epochs', 'resume_rel', 'contact_weight', 'laplacian_weight',
                'zero_hint_midface', 'roi_perceptual_weight', 'roi_semantic_weight',
            }
        }
        model_tags = {
            'smirk_gnm_run_key': run_name,
            'stage': str(tags.get('stage', 'unknown')),
            'checkpoint_location': (
                'upstream:smirk_cvpr2024'
                if run_name == 'SMIRK-FLAME'
                else f'$OUTPUT_ROOT/{run_name}/best.pt'
            ),
        }
        mlflow.create_external_model(
            name=run_name,
            source_run_id=run_id,
            model_type='SMIRK-FLAME' if run_name == 'SMIRK-FLAME' else 'GNMEncoder',
            params=model_params,
            tags=model_tags,
            experiment_id=experiment_id,
        )
    except Exception:
        return


def _upsert_mlflow_run(
    mlflow: Any,
    experiment_id: str,
    run_name: str,
    params: Dict[str, str],
    metrics: Dict[str, float],
    tags: Dict[str, str],
    step_metrics: Optional[Dict[int, Dict[str, float]]] = None,
    artifacts: Optional[Iterable[Path]] = None,
) -> str:
    """Create or update an MLflow run keyed by ``tags.smirk_gnm_run_key`` (idempotent)."""
    existing = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.smirk_gnm_run_key = '{run_name}'",
        max_results=1,
    )
    run_id = existing.iloc[0]['run_id'] if len(existing) > 0 else None
    existing_run = mlflow.get_run(run_id) if run_id is not None else None
    existing_param_keys = set(existing_run.data.params.keys()) if existing_run is not None else set()
    existing_inputs = (
        getattr(getattr(existing_run, 'inputs', None), 'dataset_inputs', None) or []
        if existing_run is not None
        else []
    )
    dataset_specs = _build_dataset_specs(run_name, params, metrics)
    description = _build_run_description(run_name, params, tags)

    with mlflow.start_run(run_id=run_id, experiment_id=experiment_id, run_name=run_name) as run:
        mlflow.set_tag('smirk_gnm_run_key', run_name)
        mlflow.set_tag('mlflow.note.content', description)
        for tk, tv in tags.items():
            mlflow.set_tag(tk, str(tv))
        for pk, pv in params.items():
            if pk not in existing_param_keys:
                mlflow.log_param(pk, str(pv)[:250])
        for mk, mv in metrics.items():
            mlflow.log_metric(mk, float(mv))
        if step_metrics:
            for step, smap in sorted(step_metrics.items()):
                for mk, mv in smap.items():
                    mlflow.log_metric(mk, float(mv), step=int(step))
        _log_native_datasets(mlflow, existing_inputs, dataset_specs)
        if artifacts:
            seen: set[Path] = set()
            for ap in artifacts:
                if ap.is_file() and ap not in seen:
                    seen.add(ap)
                    sub = 'configs' if ap.suffix == '.json' else 'figures'
                    mlflow.log_artifact(str(ap), artifact_path=sub)
        _ensure_external_logged_model(mlflow, experiment_id, run.info.run_id, run_name, params, tags)
        return run.info.run_id


def sync_ledger(
    mlflow: Any,
    experiment_id: str,
    ledger_path: Path,
    extra_artifacts_dirs: Sequence[Path] = (),
) -> int:
    """Ingest future runs from ``experiment_runs.jsonl`` (plus per-epoch ``metrics.jsonl`` and PNGs)."""
    records: List[Dict[str, Any]] = []
    for line in ledger_path.read_text().splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    run_names = [str(r.get('run_name', 'unnamed')) for r in records]
    extra_map = _discover_extra_artifacts(extra_artifacts_dirs, run_names) if extra_artifacts_dirs else {}

    count = 0
    for rec in records:
        run_name = str(rec.get('run_name', 'unnamed'))
        params: Dict[str, str] = {str(k): str(v) for k, v in (rec.get('hyperparameters') or {}).items()}
        for k, v in (rec.get('parameter_class') or {}).items():
            params[f'model.{k}'] = str(v)
        for k, v in (rec.get('dataset') or {}).items():
            params[f'dataset.{k}'] = str(v)
        if rec.get('targets'):
            params['target.train_supervision'] = '; '.join(str(t) for t in rec['targets'])
        if rec.get('manifest_sha256'):
            params['dataset.manifest_sha256'] = str(rec['manifest_sha256'])

        metrics: Dict[str, float] = {}
        _flatten_numeric('val', rec.get('best_val_metrics') or {}, metrics)
        _flatten_numeric('replay', rec.get('best_replay_metrics') or {}, metrics)
        tags = {
            'source': 'experiment_runs_jsonl',
            'stage': str(rec.get('stage', 'unknown')),
            'status': str(rec.get('status', 'unknown')),
            'git_commit': str((rec.get('git') or {}).get('commit', ''))[:12],
        }
        step_metrics: Dict[int, Dict[str, float]] = {}
        run_dir = ledger_path.parent / run_name
        metrics_jsonl = run_dir / 'metrics.jsonl'
        if metrics_jsonl.is_file():
            for mline in metrics_jsonl.read_text().splitlines():
                if not mline.strip():
                    continue
                ep = json.loads(mline)
                s = int(ep['epoch'])
                step_metrics[s] = {}
                _flatten_numeric('train', ep.get('train') or {}, step_metrics[s])
                _flatten_numeric('val', ep.get('val') or {}, step_metrics[s])
        artifacts: List[Path] = []
        if run_dir.is_dir():
            for child in sorted(run_dir.iterdir()):
                if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS:
                    artifacts.append(child)
            for fname in ('run_manifest.json', 'config.json'):
                fp = run_dir / fname
                if fp.is_file():
                    artifacts.append(fp)
        artifacts.extend(extra_map.get(run_name, []))
        _upsert_mlflow_run(mlflow, experiment_id, run_name, params, metrics, tags, step_metrics, artifacts)
        count += 1
    return count


def main() -> None:
    """Backfill historical runs and/or sync experiment_runs.jsonl, eval JSONs, and external PNGs."""
    mlflow_home = resolve_mlflow_home()
    default_db = mlflow_home / 'mlflow.db'
    default_artifacts = mlflow_home / 'mlruns'
    default_artifacts.mkdir(parents=True, exist_ok=True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracking-uri', type=str, default=f'sqlite:///{default_db}')
    parser.add_argument('--artifact-root', type=Path, default=default_artifacts)
    parser.add_argument('--experiment', type=str, default='smirk-gnm')
    parser.add_argument('--backfill', action='store_true', help='Restore all historical runs from repo configs & docs/results/')
    parser.add_argument('--ledger', type=Path, default=None, help='Path to experiment_runs.jsonl to sync')
    parser.add_argument(
        '--extra-artifacts-dir',
        type=Path,
        action='append',
        default=[],
        help='Repeatable directory of external PNG/JPG/JSON artifacts outside Git to attach to matching runs',
    )
    parser.add_argument(
        '--eval-json',
        type=Path,
        action='append',
        default=[],
        help='Repeatable path to external eval_encoder.py or eval_smirk_table2_unet.py JSON to ingest',
    )
    args = parser.parse_args()

    try:
        import mlflow
    except ImportError as exc:
        raise SystemExit('mlflow is not installed. Run: pip install mlflow') from exc

    mlflow.set_tracking_uri(args.tracking_uri)
    exp = mlflow.get_experiment_by_name(args.experiment)
    exp_id = exp.experiment_id if exp is not None else mlflow.create_experiment(
        args.experiment, artifact_location=args.artifact_root.resolve().as_uri()
    )

    did_work = False
    if args.backfill:
        hist = _collect_historical_runs(REPO_ROOT)
        if args.extra_artifacts_dir:
            extra_map = _discover_extra_artifacts(args.extra_artifacts_dir, hist.keys())
            for name, paths in extra_map.items():
                if name in hist:
                    hist[name]['artifacts'].extend(paths)
        for name, data in sorted(hist.items()):
            _upsert_mlflow_run(
                mlflow,
                exp_id,
                name,
                data['params'],
                data['metrics'],
                data['tags'],
                step_metrics=data['step_metrics'],
                artifacts=data['artifacts'],
            )
        total_figs = sum(
            len({p for p in d['artifacts'] if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS})
            for d in hist.values()
        )
        print(
            f'Backfilled {len(hist)} historical runs ({total_figs} image attachments) '
            f'into MLflow experiment "{args.experiment}".'
        )
        did_work = True

    if args.ledger is not None:
        n = sync_ledger(mlflow, exp_id, args.ledger.resolve(), extra_artifacts_dirs=args.extra_artifacts_dir)
        print(f'Synced {n} ledger runs from {args.ledger} into MLflow experiment "{args.experiment}".')
        did_work = True

    if args.eval_json:
        datasets_meta_path = REPO_ROOT / 'configs' / 'datasets.json'
        datasets_meta = json.loads(datasets_meta_path.read_text()) if datasets_meta_path.is_file() else {}
        all_cfgs = _load_configs(REPO_ROOT / 'configs' / 'experiments')
        eval_runs: Dict[str, Dict[str, Any]] = {}
        for jp in args.eval_json:
            resolved = jp.expanduser().resolve()
            if not resolved.is_file():
                raise FileNotFoundError(f'--eval-json file not found: {resolved}')
            _ingest_eval_json(resolved, eval_runs, all_cfgs, datasets_meta, attach_artifact=True)
        if args.extra_artifacts_dir:
            extra_map = _discover_extra_artifacts(args.extra_artifacts_dir, eval_runs.keys())
            for name, paths in extra_map.items():
                if name in eval_runs:
                    eval_runs[name]['artifacts'].extend(paths)
        for name, data in sorted(eval_runs.items()):
            _upsert_mlflow_run(
                mlflow,
                exp_id,
                name,
                data['params'],
                data['metrics'],
                data['tags'],
                step_metrics=data['step_metrics'],
                artifacts=data['artifacts'],
            )
        print(f'Synced {len(eval_runs)} runs from {len(args.eval_json)} eval JSON(s) into "{args.experiment}".')
        did_work = True

    if args.extra_artifacts_dir and not did_work:
        all_cfgs = _load_configs(REPO_ROOT / 'configs' / 'experiments')
        known_names = set(all_cfgs.keys()) | set(HISTORICAL_CLI_RUNS.keys()) | {'SMIRK-FLAME'}
        extra_map = _discover_extra_artifacts(args.extra_artifacts_dir, known_names)
        for name, paths in sorted(extra_map.items()):
            _upsert_mlflow_run(mlflow, exp_id, name, {}, {}, {'source': 'extra_artifacts'}, artifacts=paths)
        print(f'Attached external artifacts to {len(extra_map)} runs in "{args.experiment}".')
        did_work = True

    if not did_work:
        parser.print_help()


if __name__ == '__main__':
    main()
