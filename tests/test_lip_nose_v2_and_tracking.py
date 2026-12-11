"""Unit tests for zero-hint midface masking, zoomed midface ROI crops, and experiment tracking."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from smirk_gnm.tracking import append_experiment_run, build_run_manifest, write_run_manifest

try:
    import torch
    from smirk_gnm.dataset import build_gnm_masked_input
    from smirk_gnm.losses import build_midface_roi_mask_batch, crop_and_resize_midface_roi

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class _DummyMaskingModule:
    """Minimal stand-in returning the sparse point canvas directly for deterministic assertions."""

    @staticmethod
    def masking(images, hull_mask, point_canvas, k, rendered_mask=None):
        return point_canvas


class TestExperimentTracking(unittest.TestCase):
    """Verify portable JSON manifest + append-only JSONL tracking and table rendering."""

    def test_manifest_sanitizes_paths_and_renders_table(self) -> None:
        import render_experiment_table as ret

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / 'outputs' / 'stage2_lip_nose_v2_10ep'
            data_root = root / 'data'
            known = {'DATA_ROOT': data_root, 'OUTPUT_ROOT': root / 'outputs'}

            manifest = build_run_manifest(
                run_name='stage2_lip_nose_v2_10ep',
                stage='selfsup',
                git_info={'commit': 'abcdef1234567', 'dirty': False},
                manifest_sha256='deadbeef',
                hyperparameters={
                    'contact_weight': 100.0,
                    'laplacian_weight': 40.0,
                    'zero_hint_midface': True,
                    'roi_perceptual_weight': 0.08,
                    'roi_semantic_weight': 0.12,
                },
                parameter_class={'active_dims': '170 id + 350 expr + 6 pose/cam'},
                targets=['real_RGB_input_photo'],
                dataset_info={'primary': data_root / 'processed' / 'feed_v1'},
                status='completed',
                best_epoch=9,
                best_val_metrics={'total': 0.08812, 'recon_l1': 0.04410, 'lm_mse': 0.00135},
                known_roots=known,
            )
            mpath = write_run_manifest(out_dir, manifest)
            self.assertTrue(mpath.is_file())
            self.assertEqual(manifest['dataset']['primary'], '$DATA_ROOT/processed/feed_v1')

            ledger = append_experiment_run(root / 'outputs', manifest)
            runs = ret.load_runs(ledger)
            self.assertEqual(len(runs), 1)
            md = ret.format_markdown_table(runs)
            self.assertIn('stage2_lip_nose_v2_10ep', md)
            self.assertIn('100 / 40', md)
            self.assertIn('yes (0.08/0.12)', md)

            csv_path = root / 'summary.csv'
            ret.write_csv(runs, csv_path)
            self.assertTrue(csv_path.is_file())
            self.assertIn('stage2_lip_nose_v2_10ep', csv_path.read_text())

    def test_resolve_mlflow_home_requires_valid_existing_directory(self) -> None:
        import os
        import sync_mlflow as sm

        prev = os.environ.pop('MLFLOW_HOME', None)
        try:
            with self.assertRaises(RuntimeError):
                sm.resolve_mlflow_home()

            with tempfile.TemporaryDirectory() as tmp:
                missing = Path(tmp) / 'does_not_exist'
                os.environ['MLFLOW_HOME'] = str(missing)
                with self.assertRaises(FileNotFoundError):
                    sm.resolve_mlflow_home()

                file_path = Path(tmp) / 'not_a_dir.txt'
                file_path.write_text('x')
                os.environ['MLFLOW_HOME'] = str(file_path)
                with self.assertRaises(NotADirectoryError):
                    sm.resolve_mlflow_home()

                valid_dir = Path(tmp) / 'mlflow_store'
                valid_dir.mkdir()
                os.environ['MLFLOW_HOME'] = str(valid_dir)
                self.assertEqual(sm.resolve_mlflow_home(), valid_dir.resolve())
        finally:
            if prev is None:
                os.environ.pop('MLFLOW_HOME', None)
            else:
                os.environ['MLFLOW_HOME'] = prev

    def test_mlflow_native_description_and_dataset_specs(self) -> None:
        import sync_mlflow as sm

        runs = sm._collect_historical_runs(REPO_ROOT)
        hero = runs['stage2_contact_w100_lap150_10ep']
        desc = sm._build_run_description('stage2_contact_w100_lap150_10ep', hero['params'], hero['tags'])
        self.assertIn('Apache-2.0 Google GNM', desc)
        self.assertIn('contact_weight=100.0', desc)
        self.assertIn('$OUTPUT_ROOT/stage2_contact_w100_lap150_10ep/best.pt', desc)
        self.assertNotIn('/nfs/', desc)

        sample_metrics = {
            'feed.psnr_db': 27.19,
            'celeba.psnr_db': 25.25,
            'dafoe.render_temporal_l1': 0.01,
        }
        specs = sm._build_dataset_specs('stage2_contact_w100_lap150_10ep', hero['params'], sample_metrics)
        contexts = {(s['name'], s['context']) for s in specs}
        self.assertIn(('feed_v1', 'training'), contexts)
        self.assertIn(('celeba_ffhq_20k_v1', 'replay'), contexts)
        self.assertIn(('feed_v1_val_300', 'evaluation'), contexts)
        self.assertIn(('celeba_ffhq_20k_v1_val_300', 'evaluation'), contexts)
        self.assertIn(('dafoe_mp4_99f', 'evaluation'), contexts)

    def test_mlflow_historical_covers_all_docs_results_pngs_and_extra_artifacts(self) -> None:
        import sync_mlflow as sm

        runs = sm._collect_historical_runs(REPO_ROOT)
        attached_pngs = {
            p.resolve()
            for r in runs.values()
            for p in r['artifacts']
            if p.suffix.lower() == '.png'
        }
        expected_pngs = {p.resolve() for p in (REPO_ROOT / 'docs' / 'results').rglob('*.png')}
        self.assertEqual(expected_pngs - attached_pngs, set())

        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp).resolve()
            (ext / 'oracle_ood_fit_comparison.png').write_bytes(b'png')
            vlc = ext / 'vision_lead_checks'
            vlc.mkdir()
            (vlc / 'mediapipe_ceiling_audit.png').write_bytes(b'png')
            (ext / 'stage2_hero_seed2_10ep_compare.png').write_bytes(b'png')
            sub = ext / 'stage2_dyn_gradbal_10ep'
            sub.mkdir()
            (sub / 'val_epoch_0010.png').write_bytes(b'png')

            found = sm._discover_extra_artifacts([ext], runs.keys())
            self.assertIn(ext / 'oracle_ood_fit_comparison.png', found['stage2_contact_w100_lap150_10ep'])
            self.assertIn(vlc / 'mediapipe_ceiling_audit.png', found['SMIRK-FLAME'])
            self.assertIn(ext / 'stage2_hero_seed2_10ep_compare.png', found['stage2_hero_seed2_10ep'])
            self.assertIn(sub / 'val_epoch_0010.png', found['stage2_dyn_gradbal_10ep'])

            eval_path = ext / 'eval_new_feed.json'
            eval_path.write_text(
                json.dumps({
                    'data_dir': '/tmp/feed_v1',
                    'results': [{'label': 'stage2_dyn_gradbal_10ep', 'stage': 'selfsup', 'psnr_db': 27.09}],
                })
            )
            eval_runs: dict = {}
            touched = sm._ingest_eval_json(eval_path, eval_runs, {}, {}, attach_artifact=True)
            self.assertEqual(touched, ['stage2_dyn_gradbal_10ep'])
            self.assertAlmostEqual(eval_runs['stage2_dyn_gradbal_10ep']['metrics']['feed.psnr_db'], 27.09)
            self.assertIn(eval_path, eval_runs['stage2_dyn_gradbal_10ep']['artifacts'])

    def test_plot_report_figures_loads_feed_jsons_and_defaults(self) -> None:
        import plot_report_figures as prf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = root / 'docs' / 'results'
            (res / 'cv_upgrade').mkdir(parents=True)
            (res / 'smirk_benchmark').mkdir(parents=True)

            (res / 'cv_upgrade' / 'eval_ablation_ladder_feed.json').write_text(json.dumps({
                'data_dir': '/data/feed_v1',
                'results': [
                    {'label': 'SMIRK-FLAME', 'inner_nme_mp': 0.075, 'psnr_db': 26.8},
                    {'label': 'stage2_contact_w100', 'inner_nme_mp': 0.062, 'render_l1': 0.041},
                    {'label': 'stage2_contact_w100_lap150_10ep', 'inner_nme_mp': 0.061, 'render_l1': 0.040},
                ],
            }))
            (res / 'smirk_benchmark' / 'eval_mesh3d_feed.json').write_text(json.dumps({
                'data_dir': '/data/feed_v1',
                'results': [
                    {
                        'label': 'stage2_contact_w100_lap150_10ep',
                        'mesh_3d': {'lip_z_shear_e3': 0.63, 'mesh_laplacian_e6': 2.54},
                        'region_nme_mp': {'brows': 0.08, 'nose': 0.04, 'eyes': 0.05, 'outer_lips': 0.05, 'inner_lips': 0.05},
                        'paired_delta_vs_flame': {'psnr_db': {'mean_diff': 0.097, 'ci95_half': 0.046}},
                    },
                ],
            }))

            records = prf.load_feed_eval_records(root)
            self.assertIn('SMIRK-FLAME (baseline)', records)
            self.assertIn('stage2_contact_w100_10ep', records)
            hero = records['stage2_contact_w100_lap150_10ep']
            self.assertEqual(hero['inner_nme_mp'], 0.061)
            self.assertIn('mesh_3d', hero)
            self.assertIn('region_nme_mp', hero)
            self.assertIn('paired_delta_vs_flame', hero)

        vl = prf.load_vision_lead_metrics(None)
        self.assertAlmostEqual(vl['latency_ms']['batch_1']['SMIRK-GNM']['total'], 31.64)
        self.assertIn('ID_10 (N=138)', vl['shape_invariance'])


@unittest.skipUnless(HAS_TORCH, 'torch not installed in stdlib test environment')
class TestLipNoseV2Helpers(unittest.TestCase):
    """Verify zero-hint midface masking and differentiable zoomed midface ROI cropping."""

    def test_exclude_hint_mask_suppresses_sparse_hints_in_roi_only(self) -> None:
        images = torch.ones((2, 3, 64, 64))
        rendered = torch.ones((2, 3, 64, 64))
        landmarks_px = torch.zeros((2, 68, 2))
        exclude = torch.zeros((2, 1, 64, 64))
        exclude[:, :, 20:44, 20:44] = 1.0

        def _full_mask(lm, hw):
            return torch.ones(hw).numpy()

        out = build_gnm_masked_input(
            images,
            landmarks_px,
            rendered,
            _full_mask,
            _DummyMaskingModule,
            sparse_point_ratio=0.5,
            deterministic_seed=42,
            exclude_hint_mask=exclude,
        )
        self.assertEqual(float(out[:, :, 20:44, 20:44].abs().sum().item()), 0.0)
        self.assertGreater(float(out[:, :, :15, :15].abs().sum().item()), 0.0)

    def test_crop_and_resize_midface_roi_shape_and_grad(self) -> None:
        pred = torch.rand((2, 3, 224, 224), requires_grad=True)
        target = torch.rand((2, 3, 224, 224))
        ndc = torch.zeros((2, 68, 2))
        ndc[:, 27:36, :] = 0.0
        ndc[:, 48:68, 1] = 0.25

        p_roi, t_roi = crop_and_resize_midface_roi(pred, target, ndc, out_size=112)
        self.assertEqual(tuple(p_roi.shape), (2, 3, 112, 112))
        self.assertEqual(tuple(t_roi.shape), (2, 3, 112, 112))
        loss = (p_roi - t_roi).abs().mean()
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertGreater(float(pred.grad.abs().sum().item()), 0.0)

    def test_crop_and_resize_midface_roi_degenerate_box_fallback(self) -> None:
        pred = torch.rand((1, 3, 224, 224))
        target = torch.rand((1, 3, 224, 224))
        # All landmarks outside image bounds -> triggers safe center fallback.
        ndc = torch.full((1, 68, 2), 5.0)
        p_roi, t_roi = crop_and_resize_midface_roi(pred, target, ndc, out_size=112)
        self.assertEqual(tuple(p_roi.shape), (1, 3, 112, 112))
        self.assertEqual(tuple(t_roi.shape), (1, 3, 112, 112))

    def test_dynamic_grad_balancer_boosts_weak_group_and_damps_strong_group(self) -> None:
        from smirk_gnm.losses import DynamicGradBalancer

        x = torch.nn.Parameter(torch.ones(4))
        balancer = DynamicGradBalancer({'photo': 0.5, 'lm': 0.25, 'geom': 0.25}, update_interval=1, ema=0.0)
        group_losses = {
            'photo': 0.1 * (x ** 2).sum(),
            'lm': 1.0 * (x ** 2).sum(),
            'geom': 10.0 * (x ** 2).sum(),
        }
        updated = balancer.maybe_update(group_losses, [x])
        self.assertTrue(updated)
        self.assertGreater(balancer.multipliers['photo'], balancer.multipliers['lm'])
        self.assertGreater(balancer.multipliers['lm'], balancer.multipliers['geom'])
        combined = balancer.combine(group_losses)
        combined.backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == '__main__':
    unittest.main()
