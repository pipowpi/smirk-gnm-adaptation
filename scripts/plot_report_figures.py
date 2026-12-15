"""Generate publication-grade CVPR-style plots for the SMIRK-GNM report, slides, and MLflow.

Reads directly from committed ``docs/results/**/*.json`` files plus optional extra
``eval_encoder.py`` JSONs (e.g., Tier 2 / GenAdapt runs) and optional
``run_vision_lead_checks.py`` JSON output.

Outputs 300-DPI PNG and vector PDF figures:
  1. ``fig1_pareto_2d_vs_3d.{png,pdf}``
     - Left:  2D Expressiveness (FEED Inner NME) vs. 3D Lip Contact Cleanliness (|dZ|/s)
              annotated with Mesh Laplacian (all runs with ``mesh_3d`` metrics).
     - Right: 2D Expressiveness (FEED Inner NME) vs. Clay Render L1 across Stage 1 & Stage 2 ablations.
  2. ``fig2_region_nme_and_paired_ci.{png,pdf}``
     - Left:  Per-region MediaPipe 2D NME (Brows, Nose, Eyes, Outer Lips, Inner Lips).
     - Right: Paired delta vs. SMIRK-FLAME with 95% confidence intervals (N=300 FEED val).
  3. ``fig3_latency_and_shape_invariance.{png,pdf}``
     - Left:  End-to-end GPU latency breakdown (Encoder + 3DMM/Render + Generator, batch 1 & 8).
     - Right: Per-subject shape expression-invariance (Rel-L2 dispersion, FLAME vs. GNM).

Usage:
    python scripts/plot_report_figures.py --out-dir /path/to/figures
    python scripts/plot_report_figures.py \\
        --out-dir /nfs/.../outputs/report_figures \\
        --extra-eval-json /nfs/.../outputs/vision_lead_checks/eval_tier2_feed.json \\
        --vision-lead-json /nfs/.../outputs/vision_lead_checks/summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

# Okabe-Ito colorblind-safe palette.
PALETTE = {
    'flame': '#000000',
    's1': '#56B4E9',
    's2_base': '#E69F00',
    's2_ablation': '#999999',
    'hero': '#009E73',
    'genadapt': '#0072B2',
    'dyngrad': '#CC79A7',
    'warn': '#D55E00',
}

DISPLAY_NAMES: Dict[str, str] = {
    'SMIRK-FLAME (baseline)': 'SMIRK-FLAME',
    'SMIRK-FLAME': 'SMIRK-FLAME',
    'stage1_teacher_robust_aug': 'Stage 1',
    'stage2_from_s1robust_semantic': 'Stage 2 (No 3D Reg.)',
    'stage2_smooth_prior': 'Stage 2 (+L2 Prior)',
    'stage2_laplacian_w500': 'Stage 2 (+Lap. 500)',
    'stage2_laplacian_w2000_huber': 'Stage 2 (+Lap. Huber)',
    'stage2_contact_w100_10ep': 'Stage 2 (+Contact)',
    'stage2_contact_w100': 'Stage 2 (+Contact)',
    'stage2_contact_w100_lap150_10ep': 'SMIRK-GNM (Full)',
    'stage2_dyn_gradbal_10ep': 'S2-DynGradBal',
    'stage2_gnm_gen_adapted_10ep': 'S2-GenAdapt+Dyn',
    'stage2_gnm_gen_adapted_static_10ep': 'SMIRK-GNM (+GenAdapt)',
    'stage2_hero_no_dinov2_10ep': 'SMIRK-GNM (w/o DINOv2)',
    'stage2_hero_seed2_10ep': 'SMIRK-GNM (Seed 123)',
}

# Verified Tier 1 Vision-Lead Check 1 & Check 3 measurements (stage2_contact_w100_lap150_10ep, FEED val).
DEFAULT_VISION_LEAD_METRICS: Dict[str, Any] = {
    'latency_ms': {
        'batch_1': {
            'SMIRK-FLAME': {'encoder': 11.50, 'mesh_render': 6.51, 'generator': 15.31, 'total': 33.32},
            'SMIRK-GNM': {'encoder': 11.74, 'mesh_render': 4.27, 'generator': 15.63, 'total': 31.64},
            'hockey_mask_speedup': 2.22,
        },
        'batch_8': {
            'SMIRK-FLAME': {'encoder': 2.19, 'mesh_render': 0.99, 'generator': 4.70, 'total': 7.88},
            'SMIRK-GNM': {'encoder': 2.22, 'mesh_render': 0.53, 'generator': 4.92, 'total': 7.67},
            'hockey_mask_speedup': 3.70,
        },
    },
    'shape_invariance': {
        'ID_10 (N=138)': {'flame_rel_l2': 0.3348, 'gnm_rel_l2': 0.1196, 'flame_cos': 0.9463, 'gnm_cos': 0.9937},
        'ID_8 (N=162)': {'flame_rel_l2': 0.2386, 'gnm_rel_l2': 0.0967, 'flame_cos': 0.9719, 'gnm_cos': 0.9961},
    },
}


def canonical_label(raw: str) -> str:
    """Normalize known label aliases across eval JSON files."""
    if raw == 'stage2_contact_w100':
        return 'stage2_contact_w100_10ep'
    if raw == 'SMIRK-FLAME':
        return 'SMIRK-FLAME (baseline)'
    return raw


def load_feed_eval_records(
    repo_root: Path,
    extra_eval_jsons: Sequence[Path] = (),
) -> Dict[str, Dict[str, Any]]:
    """Merge FEED val eval_encoder.py JSONs into a dict keyed by canonical model label.

    Later files (including ``eval_mesh3d_feed.json`` and user-provided ``extra_eval_jsons``)
    enrich earlier records so ``mesh_3d``, ``region_nme_mp``, and ``paired_delta_vs_flame``
    are preserved cleanly without dropping fields.
    """
    results_root = repo_root / 'docs' / 'results'
    ordered_sources: List[Path] = [
        results_root / 'cv_upgrade' / 'eval_ablation_ladder_feed.json',
        results_root / 'research_exp' / 'eval_smooth_feed.json',
        results_root / 'research_exp' / 'eval_laplacian_feed.json',
        results_root / 'research_exp' / 'eval_contact_feed.json',
        results_root / 'smirk_benchmark' / 'eval_mesh3d_feed.json',
    ]
    for extra in extra_eval_jsons:
        p = extra.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f'--extra-eval-json not found: {p}')
        ordered_sources.append(p)

    merged: Dict[str, Dict[str, Any]] = {}
    for jp in ordered_sources:
        if not jp.is_file():
            continue
        payload = json.loads(jp.read_text())
        data_dir = str(payload.get('data_dir', '')).lower()
        if data_dir and 'feed' not in data_dir and 'feed' not in jp.stem.lower():
            continue
        for row in payload.get('results', []):
            label = canonical_label(str(row.get('label', 'unknown')))
            rec = merged.setdefault(label, {'label': label})
            for k, v in row.items():
                if v is not None:
                    rec[k] = v
    return merged


def load_vision_lead_metrics(vision_lead_json: Optional[Path]) -> Dict[str, Any]:
    """Load Check 1 (shape invariance) & Check 3 (latency) metrics from JSON or verified defaults."""
    if vision_lead_json is None:
        return DEFAULT_VISION_LEAD_METRICS
    p = vision_lead_json.expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f'--vision-lead-json not found: {p}')
    raw = json.loads(p.read_text())
    out = json.loads(json.dumps(DEFAULT_VISION_LEAD_METRICS))

    # Optional structured override if run_vision_lead_checks.py JSON schema is passed.
    c3 = raw.get('check3_latency') or {}
    for bkey in ('batch_1', 'batch_8'):
        if isinstance(c3.get(bkey), dict):
            bdata = c3[bkey]
            for mkey, jkey in (('SMIRK-FLAME', 'flame'), ('SMIRK-GNM', 'gnm')):
                if isinstance(bdata.get(jkey), dict):
                    src = bdata[jkey]
                    if all(k in src for k in ('encoder_ms', 'mesh_render_ms', 'generator_ms', 'total_ms')):
                        out['latency_ms'][bkey][mkey] = {
                            'encoder': float(src['encoder_ms']),
                            'mesh_render': float(src['mesh_render_ms']),
                            'generator': float(src['generator_ms']),
                            'total': float(src['total_ms']),
                        }
            if isinstance(bdata.get('hockey_mask_speedup'), (int, float)):
                out['latency_ms'][bkey]['hockey_mask_speedup'] = float(bdata['hockey_mask_speedup'])

    c1 = raw.get('check1_per_subject') or {}
    if isinstance(c1.get('subjects'), dict) and c1['subjects']:
        parsed_subj: Dict[str, Dict[str, float]] = {}
        for sid, sdata in c1['subjects'].items():
            n = sdata.get('n', '?')
            if 'flame_shape_rel_l2' in sdata and 'gnm_shape_rel_l2' in sdata:
                parsed_subj[f'{sid} (N={n})'] = {
                    'flame_rel_l2': float(sdata['flame_shape_rel_l2']),
                    'gnm_rel_l2': float(sdata['gnm_shape_rel_l2']),
                    'flame_cos': float(sdata.get('flame_shape_cos', 0.0)),
                    'gnm_cos': float(sdata.get('gnm_shape_cos', 0.0)),
                }
        if parsed_subj:
            out['shape_invariance'] = parsed_subj
    return out


def _color_for_label(label: str) -> str:
    if 'FLAME' in label:
        return PALETTE['flame']
    if label == 'stage2_contact_w100_lap150_10ep':
        return PALETTE['hero']
    if 'gen_adapted' in label:
        return PALETTE['genadapt']
    if 'dyn_gradbal' in label:
        return PALETTE['dyngrad']
    if label.startswith('stage1_'):
        return PALETTE['s1']
    if label == 'stage2_from_s1robust_semantic':
        return PALETTE['s2_base']
    return PALETTE['s2_ablation']


def _configure_matplotlib() -> Any:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
        'font.size': 9.5,
        'axes.titlesize': 10.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
        'legend.frameon': True,
        'legend.framealpha': 0.9,
        'legend.edgecolor': '#CCCCCC',
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })
    return plt


def _save_fig(fig: Any, out_dir: Path, stem: str) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for ext in ('png', 'pdf'):
        p = out_dir / f'{stem}.{ext}'
        fig.savefig(p, dpi=300, bbox_inches='tight')
        paths.append(p)
    return paths


def plot_fig1_pareto(records: Dict[str, Dict[str, Any]], out_dir: Path) -> List[Path]:
    """Plot 2D Expressiveness vs. 3D Surface Cleanliness & Render Alignment Pareto front."""
    plt = _configure_matplotlib()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Left panel: FEED Inner NME vs. Closed-Lip |dZ|/s (x1e-3) for all runs with mesh_3d.
    mesh_rows = [
        r for r in records.values()
        if isinstance(r.get('mesh_3d'), dict)
        and isinstance(r['mesh_3d'].get('lip_z_shear_e3'), (int, float))
        and isinstance(r.get('inner_nme_mp'), (int, float))
    ]
    for r in mesh_rows:
        label = r['label']
        x = float(r['inner_nme_mp'])
        y = float(r['mesh_3d']['lip_z_shear_e3'])
        lap = float(r['mesh_3d'].get('mesh_laplacian_e6') or 2.5)
        is_hero = label == 'stage2_contact_w100_lap150_10ep'
        marker = '*' if is_hero else 'o'
        size = 240 if is_hero else max(70, min(180, 45 * lap))
        color = _color_for_label(label)
        ax_l.scatter(x, y, s=size, c=color, marker=marker, edgecolors='black', linewidths=0.8, zorder=4)
        short = DISPLAY_NAMES.get(label, label)
        left_offsets = {
            'stage1_teacher_robust_aug': (-0.0052, -0.45),
            'stage2_from_s1robust_semantic': (0.0010, -0.18),
            'stage2_contact_w100_10ep': (0.0008, 0.28),
            'stage2_contact_w100_lap150_10ep': (0.0012, -0.22),
        }
        dx, dy = left_offsets.get(label, (0.0009, 0.14))
        ax_l.annotate(
            f'{short}\n(Lap {lap:.2f})',
            xy=(x, y),
            xytext=(x + dx, y + dy),
            fontsize=8.0,
            fontweight='bold' if is_hero else 'normal',
            color='#111111',
        )
    ax_l.set_ylim(0.25, 4.45)
    if 'SMIRK-FLAME (baseline)' in records and records['SMIRK-FLAME (baseline)'].get('inner_nme_mp'):
        flame_nme = float(records['SMIRK-FLAME (baseline)']['inner_nme_mp'])
        ax_l.axvline(flame_nme, color=PALETTE['flame'], linestyle=':', linewidth=1.2, alpha=0.8)
        ax_l.text(
            flame_nme - 0.0006,
            4.32,
            'SMIRK-FLAME\nNME',
            ha='right',
            va='top',
            fontsize=7.8,
            color='#222222',
        )
    ax_l.set_title('A. 2D Expression vs. 3D Lip-Contact Cleanliness (FEED Val)')
    ax_l.set_xlabel('FEED Inner MediaPipe NME  (lower = tighter 2D expression)')
    ax_l.set_ylabel('Closed-Lip |ΔZ|/s  (×1e-3, lower = cleaner 3D lips)')
    ax_l.annotate(
        'Better (lower-left)',
        xy=(0.04, 0.24),
        xycoords='axes fraction',
        fontsize=8.0,
        color=PALETTE['hero'],
        fontweight='bold',
    )

    # Right panel: FEED Inner NME vs. Clay Render L1 across Stage 1 & Stage 2 ablations.
    ablation_order = [
        'stage1_teacher_robust_aug',
        'stage2_from_s1robust_semantic',
        'stage2_smooth_prior',
        'stage2_laplacian_w500',
        'stage2_laplacian_w2000_huber',
        'stage2_contact_w100_10ep',
        'stage2_contact_w100_lap150_10ep',
        'stage2_dyn_gradbal_10ep',
        'stage2_gnm_gen_adapted_10ep',
        'stage2_gnm_gen_adapted_static_10ep',
        'stage2_hero_no_dinov2_10ep',
        'stage2_hero_seed2_10ep',
    ]
    present = [
        records[k] for k in ablation_order
        if k in records
        and isinstance(records[k].get('inner_nme_mp'), (int, float))
        and isinstance(records[k].get('render_l1'), (int, float))
    ]
    offsets = {
        'stage1_teacher_robust_aug': (-0.0046, 0.0016),
        'stage2_from_s1robust_semantic': (0.0002, 0.0016),
        'stage2_smooth_prior': (-0.0015, 0.0016),
        'stage2_laplacian_w500': (0.0012, -0.0006),
        'stage2_laplacian_w2000_huber': (0.0012, -0.0024),
        'stage2_contact_w100_10ep': (0.0014, 0.0016),
        'stage2_contact_w100_lap150_10ep': (-0.0018, -0.0036),
    }
    for r in present:
        label = r['label']
        x = float(r['inner_nme_mp'])
        y = float(r['render_l1'])
        is_hero = label == 'stage2_contact_w100_lap150_10ep'
        ax_r.scatter(
            x,
            y,
            s=220 if is_hero else 90,
            c=_color_for_label(label),
            marker='*' if is_hero else 'o',
            edgecolors='black',
            linewidths=0.8,
            zorder=4,
        )
        dx, dy = offsets.get(label, (0.0008, 0.0010))
        ax_r.annotate(
            DISPLAY_NAMES.get(label, label),
            xy=(x, y),
            xytext=(x + dx, y + dy),
            fontsize=8.0,
            fontweight='bold' if is_hero else 'normal',
        )
    ax_r.set_ylim(0.0305, 0.0600)
    ax_r.set_title('B. Stage 2 Ablation Trade-off: 2D NME vs. Clay Render L1')
    ax_r.set_xlabel('FEED Inner MediaPipe NME  (lower = tighter 2D expression)')
    ax_r.set_ylabel('Clay Render L1 vs. FLAME  (lower = closer clay parity)')

    fig.tight_layout(w_pad=2.2)
    paths = _save_fig(fig, out_dir, 'fig1_pareto_2d_vs_3d')
    plt.close(fig)
    return paths


def plot_fig2_region_and_ci(records: Dict[str, Dict[str, Any]], out_dir: Path) -> List[Path]:
    """Plot per-region MediaPipe NME and paired delta vs. SMIRK-FLAME with 95% CIs."""
    plt = _configure_matplotlib()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    # Panel A: Per-region MediaPipe NME grouped bar chart.
    regions = [
        ('brows', 'Brows'),
        ('nose', 'Nose'),
        ('eyes', 'Eyes'),
        ('outer_lips', 'Outer Lips'),
        ('inner_lips', 'Inner Lips'),
    ]
    series_keys = [
        'SMIRK-FLAME (baseline)',
        'stage1_teacher_robust_aug',
        'stage2_from_s1robust_semantic',
        'stage2_contact_w100_lap150_10ep',
    ]
    series = [records[k] for k in series_keys if k in records and isinstance(records[k].get('region_nme_mp'), dict)]
    n_s = max(1, len(series))
    width = 0.78 / n_s
    x_idx = list(range(len(regions)))
    for i, r in enumerate(series):
        vals = [float(r['region_nme_mp'][rk]) for rk, _ in regions]
        pos = [x + (i - (n_s - 1) / 2.0) * width for x in x_idx]
        ax_l.bar(
            pos,
            vals,
            width=width * 0.92,
            label=DISPLAY_NAMES.get(r['label'], r['label']),
            color=_color_for_label(r['label']),
            edgecolor='black',
            linewidth=0.5,
        )
    ax_l.set_xticks(x_idx)
    ax_l.set_xticklabels([rname for _, rname in regions])
    ax_l.set_ylabel('MediaPipe 2D NME  (lower is better)')
    ax_l.set_title('A. Per-Region 2D Landmark NME (FEED Val, N=300)')
    ax_l.legend(loc='upper right', fontsize=8.0)

    # Panel B: Paired delta vs. SMIRK-FLAME (95% CI) for Hero (Contact+Lap), expressed as % of FLAME baseline.
    hero = records.get('stage2_contact_w100_lap150_10ep')
    flame = records.get('SMIRK-FLAME (baseline)')
    if hero and flame and isinstance(hero.get('paired_delta_vs_flame'), dict):
        pd = hero['paired_delta_vs_flame']
        # Flip sign for "lower is better" error metrics so + = Hero better than FLAME on every row.
        metric_specs = [
            ('psnr_db', 'PSNR (dB)', +1.0, 'dB'),
            ('ssim', 'SSIM', +1.0, ''),
            ('recon_face_l1', 'Face L1 (inverted)', -1.0, ''),
            ('recon_mouth_l1', 'Mouth L1 (inverted)', -1.0, ''),
            ('alexnet_dist', 'Blind AlexNet (inv.)', -1.0, ''),
        ]
        y_pos = list(range(len(metric_specs)))
        for idx, (mkey, mlabel, sign, unit) in enumerate(metric_specs):
            entry = pd.get(mkey)
            base_val = flame.get(mkey)
            if not isinstance(entry, dict) or not isinstance(base_val, (int, float)) or base_val == 0:
                continue
            mean_pct = 100.0 * sign * float(entry['mean_diff']) / abs(float(base_val))
            ci_pct = 100.0 * float(entry['ci95_half']) / abs(float(base_val))
            includes_zero = bool(entry.get('includes_zero', False))
            if includes_zero:
                color = '#666666'
                tag = 'tie'
            elif mean_pct > 0:
                color = PALETTE['hero']
                tag = 'GNM > FLAME'
            else:
                color = PALETTE['warn']
                tag = 'FLAME > GNM'
            ax_r.errorbar(
                mean_pct,
                idx,
                xerr=ci_pct,
                fmt='o',
                color=color,
                ecolor=color,
                elinewidth=2.0,
                capsize=4,
                markersize=6,
                zorder=4,
            )
            raw_diff = float(entry['mean_diff'])
            raw_ci = float(entry['ci95_half'])
            fmt_str = f'{raw_diff:+.3f} ± {raw_ci:.3f}' if abs(raw_diff) >= 0.01 else f'{raw_diff:+.4f} ± {raw_ci:.4f}'
            ax_r.text(
                mean_pct,
                idx + 0.24,
                f'{fmt_str} ({tag})',
                ha='center',
                va='bottom',
                fontsize=7.6,
                color=color,
                fontweight='bold' if not includes_zero else 'normal',
            )
        ax_r.axvline(0.0, color='black', linestyle='--', linewidth=1.1)
        ax_r.set_yticks(y_pos)
        ax_r.set_yticklabels([ml for _, ml, _, _ in metric_specs])
        ax_r.set_ylim(-0.6, len(metric_specs) - 0.1)
        ax_r.set_xlabel('Relative Improvement over SMIRK-FLAME  (%, + favors SMIRK-GNM)')
        ax_r.set_title('B. SMIRK-GNM (Full) Paired Δ vs. SMIRK-FLAME (Mean ± 95% CI, N=300)')

    fig.tight_layout()
    paths = _save_fig(fig, out_dir, 'fig2_region_nme_and_paired_ci')
    plt.close(fig)
    return paths


def plot_fig3_latency_and_invariance(vl_metrics: Dict[str, Any], out_dir: Path) -> List[Path]:
    """Plot end-to-end GPU latency breakdown and per-subject shape expression-invariance."""
    plt = _configure_matplotlib()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, 4.2))

    # Panel A: Stacked horizontal bar of End-to-End GPU latency.
    lat = vl_metrics['latency_ms']
    rows: List[Tuple[str, Dict[str, float]]] = [
        ('Batch 1\nSMIRK-FLAME', lat['batch_1']['SMIRK-FLAME']),
        ('Batch 1\nSMIRK-GNM', lat['batch_1']['SMIRK-GNM']),
        ('Batch 8 (per img)\nSMIRK-FLAME', lat['batch_8']['SMIRK-FLAME']),
        ('Batch 8 (per img)\nSMIRK-GNM', lat['batch_8']['SMIRK-GNM']),
    ]
    y_pos = [3.2, 2.2, 1.0, 0.0]
    enc_vals = [r[1]['encoder'] for r in rows]
    rnd_vals = [r[1]['mesh_render'] for r in rows]
    gen_vals = [r[1]['generator'] for r in rows]

    ax_l.barh(y_pos, enc_vals, height=0.62, label='Encoder (3× MNv3)', color='#56B4E9', edgecolor='black', linewidth=0.5)
    ax_l.barh(y_pos, rnd_vals, left=enc_vals, height=0.62, label='3DMM + Rasterizer', color='#009E73', edgecolor='black', linewidth=0.5)
    left2 = [e + m for e, m in zip(enc_vals, rnd_vals)]
    ax_l.barh(y_pos, gen_vals, left=left2, height=0.62, label='SmirkGenerator (UNet)', color='#E69F00', edgecolor='black', linewidth=0.5)
    for y, (_, d) in zip(y_pos, rows):
        ax_l.text(d['total'] + 0.5, y, f"{d['total']:.2f} ms", va='center', fontsize=8.5, fontweight='bold')
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax_l.set_xlim(0, max(d['total'] for _, d in rows) * 1.22)
    ax_l.set_xlabel('GPU Latency per Image (ms, lower is faster)')
    ax_l.set_title('A. End-to-End GPU Latency (17.8k GNM vs. 5k FLAME)')
    ax_l.legend(loc='lower right', fontsize=8.0)
    sp1 = lat['batch_1']['hockey_mask_speedup']
    sp8 = lat['batch_8']['hockey_mask_speedup']
    ax_l.text(
        0.98,
        0.52,
        f'hockey_mask slicing:\n{sp1:.2f}× (B=1) / {sp8:.2f}× (B=8)\nblendshape speedup',
        transform=ax_l.transAxes,
        ha='right',
        va='center',
        fontsize=7.8,
        bbox={'boxstyle': 'round,pad=0.35', 'facecolor': '#F5F5F5', 'edgecolor': '#CCCCCC'},
    )

    # Panel B: Shape expression-invariance (Rel-L2 dispersion across expressions, lower is better).
    inv = vl_metrics['shape_invariance']
    subjects = list(inv.keys())
    x = list(range(len(subjects)))
    w = 0.34
    flame_vals = [inv[s]['flame_rel_l2'] for s in subjects]
    gnm_vals = [inv[s]['gnm_rel_l2'] for s in subjects]
    ax_r.bar([i - w / 2 for i in x], flame_vals, width=w, label='SMIRK-FLAME', color='#4D4D4D', edgecolor='black', linewidth=0.5)
    ax_r.bar([i + w / 2 for i in x], gnm_vals, width=w, label='SMIRK-GNM (Full)', color=PALETTE['hero'], edgecolor='black', linewidth=0.5)
    for i, (fv, gv) in enumerate(zip(flame_vals, gnm_vals)):
        ratio = fv / gv if gv > 0 else 0.0
        ax_r.text(i - w / 2, fv + 0.008, f'{fv:.3f}', ha='center', va='bottom', fontsize=8.3)
        ax_r.text(i + w / 2, gv + 0.008, f'{gv:.3f}\n({ratio:.1f}× lower)', ha='center', va='bottom', fontsize=8.3, fontweight='bold', color=PALETTE['hero'])
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(subjects)
    ax_r.set_ylim(0, max(flame_vals) * 1.25)
    ax_r.set_ylabel('Shape Code Rel-L2 Dispersion  (lower = more invariant)')
    ax_r.set_title('B. Identity Shape Stability Across Expressions (Unseen FEED)')
    ax_r.legend(loc='upper right', fontsize=8.5)

    fig.tight_layout(w_pad=2.4)
    paths = _save_fig(fig, out_dir, 'fig3_latency_and_shape_invariance')
    plt.close(fig)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=REPO_ROOT.parent / 'report_figures',
        help='Output directory for PNG + PDF plots (defaults outside Git repo)',
    )
    parser.add_argument(
        '--extra-eval-json',
        type=Path,
        action='append',
        default=[],
        help='Repeatable path to additional FEED eval_encoder.py JSONs (e.g., GenAdapt, Tier 2)',
    )
    parser.add_argument(
        '--vision-lead-json',
        type=Path,
        default=None,
        help='Optional path to run_vision_lead_checks.py summary JSON',
    )
    args = parser.parse_args()

    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise SystemExit('matplotlib is required. Run inside your smirk-gnm env or pip install matplotlib.') from exc

    records = load_feed_eval_records(REPO_ROOT, extra_eval_jsons=args.extra_eval_json)
    vl_metrics = load_vision_lead_metrics(args.vision_lead_json)

    written: List[Path] = []
    written.extend(plot_fig1_pareto(records, args.out_dir))
    written.extend(plot_fig2_region_and_ci(records, args.out_dir))
    written.extend(plot_fig3_latency_and_invariance(vl_metrics, args.out_dir))

    print(f'Wrote {len(written)} files to {args.out_dir.resolve()}:')
    for p in written:
        print(f'  - {p.name}')


if __name__ == '__main__':
    main()
