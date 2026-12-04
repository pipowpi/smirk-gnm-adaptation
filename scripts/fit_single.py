"""FLAME-to-GNM fitting v2: normal-aligned, point-to-plane, coarse-to-fine 170-dim identity,
alignment refinement, lip-contact clamping, and optional differentiable render refinement.

Preserves original fit_pipeline.py and outputs/pipeline untouched (default output: outputs/pipeline_v2).
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch
import cv2
import trimesh
from scipy.spatial import cKDTree
from skimage.transform import estimate_transform, warp
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
COURSE = Path('/Users/GopiSBU/Courses/CSE 527 - Intro to Computer Vision/Course Project')

LIP_CONTACT_PAIRS = ((61, 67), (62, 66), (63, 65))


def array(t):
    return t.detach().cpu().numpy()


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def similarity(x, y, scaling=True):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, d, vt = np.linalg.svd(xc.T @ yc)
    fix = np.eye(3)
    fix[2, 2] = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ fix @ u.T
    s = float(np.sum(d * np.diag(fix)) / np.sum(xc * xc)) if scaling else 1.0
    return s, r, y.mean(0) - s * x.mean(0) @ r.T


def stats(x):
    d = np.linalg.norm(x, axis=-1)
    return {
        'mean': float(d.mean()),
        'rms': float(np.sqrt(np.mean(d * d))),
        'p95': float(np.quantile(d, 0.95)),
        'max': float(d.max()),
    }


def apply_lip_contact(landmarks):
    """Clamp negative canonical-Y inner-lip gaps to pair midpoint (from lip_contact.py)."""
    target = np.array(landmarks, copy=True)
    changed = []
    for upper, lower in LIP_CONTACT_PAIRS:
        gap = float(target[upper, 1] - target[lower, 1])
        if gap < 0.0:
            mid = 0.5 * (target[upper, 1] + target[lower, 1])
            target[upper, 1] = mid
            target[lower, 1] = mid
            changed.append({'upper': upper, 'lower': lower, 'original_signed_gap': gap})
    return target, changed


def compute_vertex_normals(verts, faces):
    """Differentiable area-weighted unit vertex normals for (V, 3) vertices and (F, 3) faces."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    face_normals = torch.linalg.cross(v1 - v0, v2 - v0, dim=-1)
    vn = torch.zeros_like(verts)
    vn.index_add_(0, faces[:, 0], face_normals)
    vn.index_add_(0, faces[:, 1], face_normals)
    vn.index_add_(0, faces[:, 2], face_normals)
    return vn / vn.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def so3_exp(w):
    """Differentiable Rodrigues formula mapping axis-angle vector (3,) to (3, 3) rotation matrix."""
    theta2 = (w * w).sum()
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-6
    A = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))
    zero = w.new_zeros(())
    K = torch.stack([
        torch.stack([zero, -w[2], w[1]]),
        torch.stack([w[2], zero, -w[0]]),
        torch.stack([-w[1], w[0], zero]),
    ])
    return torch.eye(3, dtype=w.dtype, device=w.device) + A * K + B * (K @ K)


def load_params(path):
    data = np.load(path)
    params = {}
    for k, n in [('shape_params', 300), ('expression_params', 50), ('pose_params', 3),
                 ('jaw_params', 3), ('eyelid_params', 2)]:
        a = np.asarray(data[k], dtype=np.float32)
        if a.shape == (n,):
            a = a[None]
        if a.shape != (1, n) or not np.isfinite(a).all():
            raise ValueError(f'{k}: expected finite (1,{n}), got {a.shape}')
        params[k] = tensor(a)
    if 'cam' in data:
        params['cam'] = tensor(np.asarray(data['cam']).reshape(1, 3))
    return params


class FitterV2:
    def __init__(
        self,
        flame,
        gnm,
        identity_steps=300,
        expression_steps=350,
        head_dims=170,
        normal_weight=0.15,
        normal_min_dot=0.5,
        p2plane_weight=1.0,
        p2point_weight=0.15,
        tail_prior_mult=4.0,
        refine_alignment=True,
        use_lip_contact=True,
        expression_detail=True,
    ):
        self.flame, self.gnm = flame, gnm
        self.identity_steps = identity_steps
        self.expression_steps = expression_steps
        self.normal_weight = normal_weight
        self.normal_min_dot = normal_min_dot
        self.p2plane_weight = p2plane_weight
        self.p2point_weight = p2point_weight
        self.tail_prior_mult = tail_prior_mult
        self.refine_alignment = refine_alignment
        self.use_lip_contact = use_lip_contact
        self.expression_detail = expression_detail

        all_head = [i for i, n in enumerate(gnm.identity_names) if n.startswith('head_')]
        self.head_dims = min(head_dims, len(all_head))
        self.coarse_dims = min(80, self.head_dims)
        self.fine_dims = max(0, self.head_dims - self.coarse_dims)
        self.head = torch.tensor(all_head[:self.head_dims], dtype=torch.long)
        self.expr = torch.tensor([
            i for i, n in enumerate(gnm.expression_names)
            if n.startswith(('left_eye_region_', 'right_eye_region_', 'lower_face_region_'))
        ], dtype=torch.long)
        self.held = [20, 24, 28, 32, 40, 44, 50, 56, 62, 66]
        self.fit = [i for i in range(17, 68) if i not in self.held]
        self.mouth = [i for i in self.fit if i >= 48]

        self.skin = gnm.vertex_group('skin_exterior') > 0.5
        for name in ['mouth_sock', 'tongue', 'gums', 'teeth', 'eyes', 'ears']:
            self.skin &= gnm.vertex_group(name) < 0.5
        self.flame_faces = torch.as_tensor(flame.faces_tensor, dtype=torch.long)
        self.gnm_faces = torch.as_tensor(gnm.triangles, dtype=torch.long)

    def run(self, params, out, initial_neutral=None):
        out.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()

        neutral = {k: v.clone() for k, v in params.items()}
        for k in ['expression_params', 'jaw_params', 'eyelid_params', 'pose_params']:
            neutral[k].zero_()
        canonical = {k: v.clone() for k, v in params.items()}
        canonical['pose_params'].zero_()

        # Recover rigid global pose with eyelids disabled (SMIRK applies eyelid offsets post-skinning).
        clean_canonical = {k: v.clone() for k, v in canonical.items()}
        clean_canonical['eyelid_params'].zero_()
        clean_posed = {k: v.clone() for k, v in params.items()}
        clean_posed['eyelid_params'].zero_()

        with torch.no_grad():
            f0 = self.flame(neutral)
            fp = self.flame(params)
            cc = self.flame(clean_canonical)
            cp = self.flame(clean_posed)

        _, pr, pt = similarity(array(cc['vertices'])[0], array(cp['vertices'])[0], False)
        rigid_check = float(np.max(np.linalg.norm(
            array(cc['vertices'])[0] @ pr.T + pt - array(cp['vertices'])[0], axis=1)))
        if rigid_check > 1e-5:
            raise RuntimeError(f'Unexpected nonrigid clean pose: {rigid_check}')

        fl0_raw = array(f0['landmarks_fan_3d'][0])
        lip_changes = []
        if self.use_lip_contact:
            fl0_adj, lip_changes = apply_lip_contact(fl0_raw)
            fl0 = tensor(fl0_adj)
        else:
            fl0 = tensor(fl0_raw)
        fl0_raw_t = tensor(fl0_raw)
        fl1 = tensor((array(fp['landmarks_fan_3d'])[0] - pt) @ pr)
        fv0 = array(f0['vertices'])[0]
        fvp = array(fp['vertices'])[0]
        fv1 = (fvp - pt) @ pr

        identity_coarse = torch.nn.Parameter(torch.zeros(self.coarse_dims))
        identity_fine = torch.nn.Parameter(torch.zeros(self.fine_dims))
        expression = torch.nn.Parameter(torch.zeros(len(self.expr)))
        rotations = torch.zeros(1, self.gnm.num_joints, 3)
        translation = torch.zeros(1, 3)

        seed = None
        if initial_neutral is not None:
            seed = np.load(initial_neutral)
            if not np.allclose(seed['expression'], 0) or not np.allclose(seed['rotations'], 0) or not np.allclose(seed['translation'], 0):
                raise ValueError('Refined neutral initialization must have zero expression/joint rotation/translation')
            with torch.no_grad():
                init_vec = tensor(seed['identity'][0, array(self.head)])
                identity_coarse.copy_(init_vec[:self.coarse_dims])
                if self.fine_dims > 0:
                    identity_fine.copy_(init_vec[self.coarse_dims:])

        def full_identity():
            return torch.cat([identity_coarse, identity_fine]) if self.fine_dims > 0 else identity_coarse

        def native():
            ident = torch.zeros(1, self.gnm.identity_dim).index_copy(1, self.head, full_identity()[None])
            expr = torch.zeros(1, self.gnm.expression_dim).index_copy(1, self.expr, expression[None])
            v, l = self.gnm.vertices_and_landmarks(
                self.gnm.LANDMARK_TYPE, identity=ident, expression=expr,
                rotations=rotations, translation=translation)
            return ident, expr, v[0], l[0]

        with torch.no_grad():
            _, _, v_init, l_init = native()

        anchor_ids = [27, 30, 36, 39, 42, 45, 48, 54]
        if seed is None:
            s0, r0, t0 = similarity(array(l_init)[anchor_ids], array(fl0)[anchor_ids])
        else:
            s0, r0, t0 = float(seed['scale']), seed['canonical_rotation'], seed['canonical_translation']

        r0_t, t0_t = tensor(r0), tensor(t0)
        log_scale = torch.nn.Parameter(torch.zeros(()))
        rot_delta = torch.nn.Parameter(torch.zeros(3))
        trans_delta = torch.nn.Parameter(torch.zeros(3))

        def current_alignment():
            s_eff = s0 * torch.exp(log_scale.clamp(-0.2, 0.2))
            r_eff = so3_exp(rot_delta) @ r0_t
            t_eff = t0_t + trans_delta
            return s_eff, r_eff, t_eff

        def evaluate():
            ident, expr, v, l = native()
            s_eff, r_eff, t_eff = current_alignment()
            return ident, expr, v, s_eff * (v @ r_eff.T) + t_eff, s_eff * (l @ r_eff.T) + t_eff

        with torch.no_grad():
            _, _, _, initial_v_t, init_l_t = evaluate()
        init_l = array(init_l_t).copy()
        initial_v = array(initial_v_t).copy()

        norm = torch.linalg.vector_norm(fl0[36] - fl0[45]).detach()
        if norm < 1e-6:
            raise ValueError('Degenerate landmark scale')

        land = array(fl0)
        xlim = 0.9 * max(abs(land[0, 0]), abs(land[16, 0]))
        ylo = land[8, 1]
        yhi = land[17:27, 1].max() + 0.03
        zlo = land[[36, 39, 42, 45], 2].mean() - 0.015
        boxes = []
        for inds in [list(range(36, 42)), list(range(42, 48)), list(range(48, 68))]:
            ps = np.concatenate([land[inds, :2], init_l[inds, :2]])
            boxes.append((ps.min(0) - 0.004, ps.max(0) + 0.004))

        def crop(v):
            mask = (abs(v[:, 0]) < xlim) & (v[:, 1] > ylo) & (v[:, 1] < yhi) & (v[:, 2] > zlo)
            for low, high in boxes:
                mask &= ~np.all((v[:, :2] >= low) & (v[:, :2] <= high), axis=1)
            return mask

        # Perioral exterior region (lips + philtrum + chin pout) for Stage 2 surface/normal fit
        mouth_ps = np.concatenate([land[48:68, :2], init_l[48:68, :2]])
        m_low = mouth_ps.min(0) - np.array([0.012, 0.018])
        m_high = mouth_ps.max(0) + np.array([0.012, 0.008])
        def crop_mouth(v):
            return (np.all((v[:, :2] >= m_low) & (v[:, :2] <= m_high), axis=1) & (v[:, 2] > zlo))

        rng = np.random.default_rng(42)
        fi = np.flatnonzero(crop(fv0))
        gi = np.flatnonzero(crop(initial_v) & self.skin)
        if min(len(fi), len(gi)) < 100:
            raise ValueError('Insufficient shared facial points')
        fi = np.sort(rng.choice(fi, min(1000, len(fi)), replace=False))
        gi = np.sort(rng.choice(gi, min(1000, len(gi)), replace=False))

        fi_m = np.flatnonzero(crop_mouth(fv0))
        gi_m = np.flatnonzero(crop_mouth(initial_v) & self.skin)
        if min(len(fi_m), len(gi_m)) >= 30:
            fi_m = np.sort(rng.choice(fi_m, min(400, len(fi_m)), replace=False))
            gi_m = np.sort(rng.choice(gi_m, min(400, len(gi_m)), replace=False))
        else:
            fi_m, gi_m = np.array([], dtype=int), np.array([], dtype=int)

        prior_weights = torch.ones(self.head_dims)
        if self.fine_dims > 0:
            prior_weights[self.coarse_dims:] = self.tail_prior_mult

        histories = {}

        def optimize(stage, steps, param_groups, target_vertices, target_lm, reference_lm=None,
                     lr_min_ratio=0.1):
            opt = torch.optim.Adam(param_groups)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, steps), eta_min=min(g['lr'] for g in param_groups) * lr_min_ratio)
            target_v_t = tensor(target_vertices)
            target_points = target_v_t[fi]
            target_normals_full = compute_vertex_normals(target_v_t, self.flame_faces).detach()
            target_normals_fi = target_normals_full[fi]
            target_n_np = array(target_normals_fi)
            use_mouth_surf = (not stage.startswith('identity')) and len(fi_m) >= 30 and len(gi_m) >= 30
            if use_mouth_surf:
                target_m_pts = target_v_t[fi_m]
                target_m_norm = target_normals_full[fi_m]
                target_m_n_np = array(target_m_norm)
            history = []
            variables = [p for g in param_groups for p in g['params']]

            for step in range(steps + 1):
                opt.zero_grad()
                _, _, _, v, l = evaluate()
                gnm_normals_full = compute_vertex_normals(v, self.gnm_faces)

                if step % 10 == 0:
                    current = array(v)[gi]
                    gnm_n_np = array(gnm_normals_full)[gi]
                    df, jf = cKDTree(target_vertices[fi]).query(current)
                    dr, jr = cKDTree(current).query(target_vertices[fi])

                    dot_f = (gnm_n_np * target_n_np[jf]).sum(-1)
                    dot_r = (gnm_n_np[jr] * target_n_np).sum(-1)

                    dist_ok_f = df <= min(np.quantile(df, 0.8), 0.04)
                    dist_ok_r = dr <= min(np.quantile(dr, 0.8), 0.04)

                    kf = np.flatnonzero(dist_ok_f & (dot_f >= self.normal_min_dot))
                    kr = np.flatnonzero(dist_ok_r & (dot_r >= self.normal_min_dot))
                    if min(len(kf), len(kr)) < 30:
                        kf = np.flatnonzero(dist_ok_f)
                        kr = np.flatnonzero(dist_ok_r)
                    if min(len(kf), len(kr)) < 30:
                        raise ValueError('Too few valid surface pairs')

                    if use_mouth_surf:
                        cur_m = array(v)[gi_m]
                        gnm_mn = array(gnm_normals_full)[gi_m]
                        dmf, jmf = cKDTree(target_vertices[fi_m]).query(cur_m)
                        dmr, jmr = cKDTree(cur_m).query(target_vertices[fi_m])
                        dot_mf = (gnm_mn * target_m_n_np[jmf]).sum(-1)
                        dot_mr = (gnm_mn[jmr] * target_m_n_np).sum(-1)
                        kmf = np.flatnonzero((dmf <= min(np.quantile(dmf, 0.75), 0.02)) & (dot_mf >= 0.65))
                        kmr = np.flatnonzero((dmr <= min(np.quantile(dmr, 0.75), 0.02)) & (dot_mr >= 0.65))

                # Bidirectional point-to-plane + small point-to-point anchor
                diff_f = (v[gi[kf]] - target_points[jf[kf]]) / norm
                nf_t = target_normals_fi[jf[kf]]
                p2plane_f = (diff_f * nf_t).sum(-1).square().mean()
                p2point_f = diff_f.square().sum(-1).mean()
                norm_f = (1.0 - (gnm_normals_full[gi[kf]] * nf_t).sum(-1).clamp(-1.0, 1.0)).mean()

                diff_r = (v[gi[jr[kr]]] - target_points[kr]) / norm
                nr_t = target_normals_fi[kr]
                p2plane_r = (diff_r * nr_t).sum(-1).square().mean()
                p2point_r = diff_r.square().sum(-1).mean()
                norm_r = (1.0 - (gnm_normals_full[gi[jr[kr]]] * nr_t).sum(-1).clamp(-1.0, 1.0)).mean()

                surface = 0.5 * (
                    self.p2plane_weight * (p2plane_f + p2plane_r)
                    + self.p2point_weight * (p2point_f + p2point_r)
                )
                normal_loss = 0.5 * (norm_f + norm_r)
                absolute = ((l[self.fit] - target_lm[self.fit]) / norm).square().sum(-1).mean()

                if stage.startswith('identity'):
                    id_vec = full_identity()
                    reg = (0.001 / 30.0) * (prior_weights * id_vec.square()).sum()
                    align_reg = 0.01 * (log_scale.square() + rot_delta.square().sum() + trans_delta.square().sum())
                    loss = absolute + surface + self.normal_weight * normal_loss + reg + align_reg
                else:
                    mouth_surf_loss = v.new_zeros(())
                    mouth_norm_loss = v.new_zeros(())
                    if use_mouth_surf and min(len(kmf), len(kmr)) >= 15:
                        dm_f = (v[gi_m[kmf]] - target_m_pts[jmf[kmf]]) / norm
                        nm_f = target_m_norm[jmf[kmf]]
                        dm_r = (v[gi_m[jmr[kmr]]] - target_m_pts[kmr]) / norm
                        nm_r = target_m_norm[kmr]
                        mouth_surf_loss = 0.5 * (
                            (dm_f * nm_f).sum(-1).square().mean() + 0.15 * dm_f.square().sum(-1).mean()
                            + (dm_r * nm_r).sum(-1).square().mean() + 0.15 * dm_r.square().sum(-1).mean()
                        )
                        mouth_norm_loss = 0.5 * (
                            (1.0 - (gnm_normals_full[gi_m[kmf]] * nm_f).sum(-1).clamp(-1.0, 1.0)).mean()
                            + (1.0 - (gnm_normals_full[gi_m[jmr[kmr]]] * nm_r).sum(-1).clamp(-1.0, 1.0)).mean()
                        )
                    motion = (((l - reference_lm) - (fl1 - fl0_raw_t))[self.fit] / norm).square().sum(-1).mean()
                    reg = (0.001 / 150.0) * expression.square().sum()
                    if self.expression_detail:
                        eyes = ((l[36:48] - target_lm[36:48]) / norm).square().sum(-1).mean()
                        lips = ((l[48:68] - target_lm[48:68]) / norm).square().sum(-1).mean()
                        upper = [37, 38, 43, 44, 61, 62, 63]
                        lower = [41, 40, 47, 46, 67, 66, 65]
                        gaps = (((l[upper] - l[lower]) - (target_lm[upper] - target_lm[lower])) / norm).square().sum(-1).mean()
                        outer = list(range(48, 60))
                        outer_next = outer[1:] + outer[:1]
                        lip_edges = (((l[outer_next] - l[outer]) - (target_lm[outer_next] - target_lm[outer])) / norm).square().sum(-1).mean()
                        loss = (0.25 * motion + 0.5 * absolute + 3.0 * eyes + 4.0 * lips + 3.0 * gaps + 3.0 * lip_edges
                                + 0.25 * surface + self.normal_weight * normal_loss
                                + 0.5 * mouth_surf_loss + 0.3 * mouth_norm_loss + reg)
                    else:
                        mouth = ((l[self.mouth] - target_lm[self.mouth]) / norm).square().sum(-1).mean()
                        loss = (motion + 0.5 * absolute + mouth + 0.25 * surface + self.normal_weight * normal_loss
                                + 0.5 * mouth_surf_loss + 0.3 * mouth_norm_loss + reg)

                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                history.append(float(loss.detach()))
                if step % 100 == 0 or step == steps:
                    print(f'  {stage} {step}/{steps}: total={history[-1]:.6f} norm={float(normal_loss.detach()):.4f}', flush=True)
                if step < steps:
                    loss.backward()
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in variables):
                        raise RuntimeError('Invalid parameter gradient')
                    torch.nn.utils.clip_grad_norm_(variables, 5.0)
                    opt.step()
                    scheduler.step()
            histories[stage] = history

        # Stage 1: Coarse-to-fine identity + optional alignment refinement
        expression.requires_grad_(False)
        if seed is None:
            align_params = [log_scale, rot_delta, trans_delta]
            for p in align_params:
                p.requires_grad_(self.refine_alignment)

            if self.fine_dims > 0:
                coarse_steps = max(1, self.identity_steps // 2)
                fine_steps = max(1, self.identity_steps - coarse_steps)
                identity_fine.requires_grad_(False)
                groups_1a = [{'params': [identity_coarse], 'lr': 0.03}]
                if self.refine_alignment:
                    groups_1a.append({'params': align_params, 'lr': 1e-3})
                optimize('identity_coarse', coarse_steps, groups_1a, fv0, fl0)

                identity_fine.requires_grad_(True)
                groups_1b = [
                    {'params': [identity_coarse], 'lr': 0.015},
                    {'params': [identity_fine], 'lr': 0.015},
                ]
                if self.refine_alignment:
                    groups_1b.append({'params': align_params, 'lr': 5e-4})
                optimize('identity_fine', fine_steps, groups_1b, fv0, fl0)
            else:
                groups_1 = [{'params': [identity_coarse], 'lr': 0.03}]
                if self.refine_alignment:
                    groups_1.append({'params': align_params, 'lr': 1e-3})
                optimize('identity_coarse', self.identity_steps, groups_1, fv0, fl0)

        # Freeze identity and alignment for Stage 2
        identity_coarse.requires_grad_(False)
        identity_fine.requires_grad_(False)
        for p in (log_scale, rot_delta, trans_delta):
            p.requires_grad_(False)
        expression.requires_grad_(True)

        with torch.no_grad():
            _, _, _, v0, l0 = evaluate()
            v0 = v0.clone()
            l0 = l0.clone()

        optimize('expression', self.expression_steps, [{'params': [expression], 'lr': 0.03}], fv1, fl1, l0)

        with torch.no_grad():
            ident, expr, nv, gv, gl = evaluate()
            s_eff, r_eff, t_eff = current_alignment()
            s_final = float(s_eff.item())
            r_final = array(r_eff)
            t_final = array(t_eff)
            gnm_n_final = array(compute_vertex_normals(gv, self.gnm_faces))
            flame_n_final = array(compute_vertex_normals(tensor(fv1), self.flame_faces))

        pose_residual = float(np.max(np.linalg.norm(fv1 @ pr.T + pt - fvp, axis=1)))
        if pose_residual > 1e-5:
            raise RuntimeError(f'Global pose is not rigid as assumed: {pose_residual}')

        world_r = pr @ r_final
        world_t = t_final @ pr.T + pt
        world_v = s_final * array(nv) @ world_r.T + world_t
        np.testing.assert_allclose(world_v, array(gv) @ pr.T + pt, atol=2e-6)

        np.savez(
            out / 'gnm_params.npz',
            identity=array(ident),
            expression=array(expr),
            rotations=array(rotations),
            translation=array(translation),
            scale=s_final,
            rotation=world_r,
            alignment_translation=world_t,
            canonical_rotation=r_final,
            canonical_translation=t_final,
            pose_rotation=pr,
            pose_translation=pt,
        )
        np.savez(out / 'flame_params.npz', **{k: array(v) for k, v in params.items()})

        gf = array(self.gnm.triangles)
        ff = array(self.flame.faces_tensor)
        for name, v_exp, f_exp in [('flame', fvp, ff), ('gnm', world_v, gf)]:
            trimesh.Trimesh(vertices=v_exp, faces=f_exp, process=False).export(out / f'{name}.ply')

        np.savez(
            out / 'geometry.npz',
            flame_canonical=fv1,
            gnm_canonical=array(gv),
            flame_neutral=fv0,
            gnm_neutral=array(v0),
            flame_landmarks=array(fl1),
            gnm_landmarks=array(gl),
            gnm_world=world_v,
        )
        np.savez(out / 'surface_selection.npz', flame_indices=fi, gnm_indices=gi)

        def surface_stats(v_np, target_np, v_norm=None, t_norm=None):
            d1, idx1 = cKDTree(target_np[fi]).query(v_np[gi])
            d2, idx2 = cKDTree(v_np[gi]).query(target_np[fi])
            res = {
                'mean_nearest_vertex': float((d1.mean() + d2.mean()) / 2),
                'rms_nearest_vertex': float(np.sqrt((np.mean(d1 * d1) + np.mean(d2 * d2)) / 2)),
            }
            if v_norm is not None and t_norm is not None:
                c1 = np.abs((v_norm[gi] * t_norm[fi[idx1]]).sum(-1)).clip(0.0, 1.0)
                c2 = np.abs((v_norm[gi[idx2]] * t_norm[fi]).sum(-1)).clip(0.0, 1.0)
                ang = np.degrees(np.arccos(np.concatenate([c1, c2])))
                res['mean_unsigned_normal_angle_deg'] = float(ang.mean())
            return res

        report = {
            'version': 'fit_pipeline_v2',
            'seconds': time.perf_counter() - start,
            'units': 'Native FLAME coordinates',
            'identity_components': self.head_dims,
            'coarse_dims': self.coarse_dims,
            'fine_dims': self.fine_dims,
            'expression_components': len(self.expr),
            'normal_weight': self.normal_weight,
            'normal_min_dot': self.normal_min_dot,
            'p2plane_weight': self.p2plane_weight,
            'p2point_weight': self.p2point_weight,
            'tail_prior_mult': self.tail_prior_mult,
            'refine_alignment': self.refine_alignment,
            'lip_contact_applied': lip_changes,
            'expression_detail': self.expression_detail,
            'aligned_neutral_landmarks': stats(init_l[17:] - fl0_raw[17:]),
            'fitted_neutral_landmarks': stats(array(l0)[17:] - fl0_raw[17:]),
            'target_landmarks_before_expression': stats(array(l0 - fl1)[17:]),
            'target_landmarks_after_expression': stats(array(gl - fl1)[17:]),
            'mouth_after_expression': stats(array(gl - fl1)[48:68]),
            'eyes_after_expression': stats(array(gl - fl1)[36:48]),
            'target_surface_after_expression': surface_stats(array(gv), fv1, gnm_n_final, flame_n_final),
            'identity_norm': float(ident.norm()),
            'expression_norm': float(expr.norm()),
            'pose_recovery_max_error': pose_residual,
            'saved_mesh_reproduction_checked': True,
        }
        write_json(out / 'fit_report.json', report)
        write_json(out / 'loss_history.json', histories)
        return {
            'params': params,
            'flame_output': fp,
            'world_vertices': tensor(world_v)[None],
            'canonical_vertices': array(gv),
            'target_canonical': fv1,
            'report': report,
            'faces': gf,
            'neutral_gnm': array(v0),
            'neutral_flame': fv0,
        }


def render_refine_stage3(result, renderer, gnm, out, steps=100, mouth_boost=3.0, grad_weight=0.8, hockey_mask=False):
    """Optional Stage 3: mouth-ROI boosted render L1 + shading-gradient loss with landmark ceilings."""
    from src.renderer.util import batch_orth_proj
    saved = dict(np.load(out / 'gnm_params.npz'))
    fp = result['params']
    with torch.no_grad():
        target_v = result['flame_output']['vertices'].detach()
        ref = renderer(target_v, fp['cam'])['rendered_img'].detach()
    refmask = (ref.abs().sum(1) > 0).float()

    if hockey_mask:
        keep = np.asarray(gnm.vertex_group('hockey_mask')) > 0.5
    else:
        keep = np.asarray(gnm.vertex_group('skin_exterior')) > 0.5
        for name in ['ears', 'eyes', 'mouth_sock', 'tongue', 'gums', 'teeth']:
            keep &= np.asarray(gnm.vertex_group(name)) < 0.5
    allfaces = np.asarray(gnm.triangles)
    faces = torch.as_tensor(allfaces[keep[allfaces].all(1)], dtype=torch.long)[None]

    gr = copy.deepcopy(renderer)
    gr.render_full_head = True
    gr.faces = faces
    gr.face_colors = face_vertices_helper(gnm, faces)

    rotation = tensor(saved['rotation'])
    offset = tensor(saved['alignment_translation'])
    scale = float(saved['scale'])
    ident0 = tensor(saved['identity'])
    expr0 = tensor(saved['expression'])
    rot0 = tensor(saved['rotations'])
    trans = tensor(saved['translation'])

    ids = torch.tensor([i for i, n in enumerate(gnm.identity_names) if n.startswith('head_')], dtype=torch.long)
    exids = torch.tensor([
        i for i, n in enumerate(gnm.expression_names)
        if n.startswith(('left_eye_region_', 'right_eye_region_', 'lower_face_region_'))
    ], dtype=torch.long)

    di = torch.zeros(1, len(ids), requires_grad=True)
    de = torch.zeros(1, len(exids), requires_grad=True)
    dr = torch.zeros_like(rot0, requires_grad=True)
    jointmask = torch.zeros_like(rot0)
    jointmask[:, list(gnm.joint_names).index('head')] = 1.0

    def evaluate():
        ident = ident0.clone()
        ident[:, ids] = ident[:, ids] + di
        expr = expr0.clone()
        expr[:, exids] = expr[:, exids] + de
        rot = rot0 + dr * jointmask
        v, l = gnm.vertices_and_landmarks(
            gnm.LANDMARK_TYPE, identity=ident, expression=expr, rotations=rot, translation=trans)
        world = scale * v @ rotation.T + offset
        landmarks = scale * l @ rotation.T + offset
        rendered_img = gr(world, fp['cam'])['rendered_img']
        if not hockey_mask:
            rendered_img = rendered_img * refmask[:, None]
        return rendered_img, world, landmarks, ident, expr, rot

    target_lm = result['flame_output']['landmarks_fan_3d'].detach()
    if target_lm.ndim == 2:
        target_lm = target_lm[None]
    weights = torch.ones(68)
    weights[:17] = 0.25
    weights[48:68] = 2.0

    # Build 2D mouth + chin ROI mask in rendered image coordinates (224x224)
    with torch.no_grad():
        proj_m = batch_orth_proj(target_lm[:, 48:68], fp['cam'])[0, :, :2]
        proj_m = proj_m * proj_m.new_tensor([1.0, -1.0])
        px_m = (proj_m + 1.0) * 112.0
        x0 = max(0, int(px_m[:, 0].min().item()) - 18)
        x1 = min(224, int(px_m[:, 0].max().item()) + 18)
        y0 = max(0, int(px_m[:, 1].min().item()) - 12)
        y1 = min(224, int(px_m[:, 1].max().item()) + 24)
        mouth_roi = torch.zeros((1, 1, 224, 224), dtype=torch.float32)
        mouth_roi[:, :, y0:y1, x0:x1] = 1.0
        mouth_roi = mouth_roi * refmask[:, None]

    initial = evaluate()
    initial_lmk = float(((((initial[2] - target_lm) / 0.06).square().sum(-1)) * weights).mean().detach())
    regions = {'nose': slice(27, 36), 'mouth': slice(48, 68)}
    region_baselines = {
        name: float((initial[2][:, idx] - target_lm[:, idx]).norm(dim=-1).mean().detach())
        for name, idx in regions.items()
    }

    def losses(res):
        img, _, lm, ident, expr, rot = res
        mask = ((img.detach().abs().sum(1) > 0) | (refmask > 0)).float()[:, None]
        w_pix = mask * (1.0 + mouth_boost * mouth_roi)
        l1 = ((img - ref).abs() * w_pix).sum() / (3.0 * w_pix.sum().clamp_min(1.0))
        mouth_l1 = ((img - ref).abs() * mouth_roi).sum() / (3.0 * mouth_roi.sum().clamp_min(1.0))

        # Spatial shading-gradient L1 inside the face mask (sharpens lip crease & chin pout)
        gx_img = img[:, :, :, 1:] - img[:, :, :, :-1]
        gx_ref = ref[:, :, :, 1:] - ref[:, :, :, :-1]
        wx = w_pix[:, :, :, 1:] * mask[:, :, :, :-1]
        gy_img = img[:, :, 1:, :] - img[:, :, :-1, :]
        gy_ref = ref[:, :, 1:, :] - ref[:, :, :-1, :]
        wy = w_pix[:, :, 1:, :] * mask[:, :, :-1, :]
        grad_l1 = 0.5 * (
            ((gx_img - gx_ref).abs() * wx).sum() / (3.0 * wx.sum().clamp_min(1.0))
            + ((gy_img - gy_ref).abs() * wy).sum() / (3.0 * wy.sum().clamp_min(1.0))
        )

        lmk = (((lm - target_lm) / 0.06).square().sum(-1) * weights).mean()
        reg = (ident - ident0).square().mean() + (expr - expr0).square().mean() + (rot - rot0).square().mean()
        drift = torch.relu(lmk - initial_lmk)
        region_vals = {name: (lm[:, idx] - target_lm[:, idx]).norm(dim=-1).mean() for name, idx in regions.items()}
        ratios = torch.stack([region_vals[n] / max(region_baselines[n], 1e-8) for n in regions])
        region_loss = 0.01 * ratios.sum() + 0.5 * torch.relu(ratios - 1.0).square().sum()
        total = l1 + grad_weight * grad_l1 + 3.0 * lmk + 10.0 * drift + 0.001 * reg + region_loss
        rec = {
            'total': float(total.item()),
            'render_l1': float(l1.item()),
            'mouth_render_l1': float(mouth_l1.item()),
            'grad_l1': float(grad_l1.item()),
            'lmk_mse': float(lmk.item()),
            **{n + '_err': float(v.item()) for n, v in region_vals.items()},
        }
        return total, rec

    opt = torch.optim.Adam([
        {'params': [di], 'lr': 0.006},
        {'params': [de], 'lr': 0.005},
        {'params': [dr], 'lr': 0.0002},
    ])
    best = float('inf')
    best_state = [torch.zeros_like(x) for x in (di, de, dr)]
    best_step = 0
    feasible_steps = 0

    for step in range(steps + 1):
        opt.zero_grad()
        res = evaluate()
        loss, rec = losses(res)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite render refinement loss')
        feasible = all(rec[n + '_err'] <= region_baselines[n] + 1e-10 for n in regions)
        feasible_steps += int(feasible)
        if feasible and rec['total'] < best:
            best = rec['total']
            best_step = step
            best_state = [x.detach().clone() for x in (di, de, dr)]
        if step % 20 == 0 or step == steps:
            print(f'  render_refine {step}/{steps}: l1={rec["render_l1"]:.5f} feasible={feasible}', flush=True)
        if step < steps:
            loss.backward()
            torch.nn.utils.clip_grad_norm_([di, de, dr], 1.0)
            opt.step()

    with torch.no_grad():
        for x, y in zip((di, de, dr), best_state):
            x.copy_(y)
        final = evaluate()
        world_v = final[1][0].cpu().numpy()
        saved['identity'] = final[3].cpu().numpy()
        saved['expression'] = final[4].cpu().numpy()
        saved['rotations'] = final[5].cpu().numpy()
        np.savez(out / 'gnm_params.npz', **saved)
        trimesh.Trimesh(vertices=world_v, faces=result['faces'], process=False).export(out / 'gnm.ply')
        result['world_vertices'] = final[1].detach().cpu()

    _, init_rec = losses([x.detach() for x in initial])
    _, final_rec = losses([x.detach() for x in final])
    refine_report = {
        'steps': steps,
        'selected_step': best_step,
        'feasible_steps': feasible_steps,
        'initial': init_rec,
        'final': final_rec,
    }
    write_json(out / 'render_refine_report.json', refine_report)
    return refine_report


def face_vertices_helper(gnm, faces):
    from src.renderer.util import face_vertices
    colors = torch.full((1, len(gnm.template_vertex_positions), 3), 180.0 / 255.0)
    return face_vertices(colors, faces)


def crop_image(path, run_mediapipe):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot read {path}')
    lm = run_mediapipe(image)
    if lm is None:
        raise ValueError(f'No face detected: {path}')
    lm = lm[:, :2]
    left, top = lm.min(0)
    right, bottom = lm.max(0)
    size = int(((right - left + bottom - top) / 2) * 1.4)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    src = np.array([[cx - size / 2, cy - size / 2], [cx - size / 2, cy + size / 2], [cx + size / 2, cy - size / 2]])
    tf = estimate_transform('similarity', src, np.array([[0, 0], [0, 223], [223, 0]]))
    crop = warp(image, tf.inverse, output_shape=(224, 224), preserve_range=True).astype(np.uint8)
    lm = (tf.params @ np.column_stack([lm, np.ones(len(lm))]).T).T[:, :2]
    return tensor(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None] / 255.0, lm


def save_image(path, x):
    a = array(x)[0].transpose(1, 2, 0)
    Image.fromarray(np.uint8(np.clip(a, 0, 1) * 255)).save(path)


def translator_test(
    result, image, lm, renderer, generator, gnm, flame, out, masking, create_mask, face_vertices,
    raw_triangle_mask=False, hockey_mask=False,
):
    with torch.no_grad():
        baseline = renderer(result['flame_output']['vertices'], result['params']['cam'])
        ref_img = baseline['rendered_img']
        ref_mask = (ref_img.abs().sum(dim=1, keepdim=True) > 0).float()

        faces = result['faces']
        if hockey_mask:
            keep = np.asarray(gnm.vertex_group('hockey_mask')) > 0.5
            selected = faces[np.all(keep[faces], axis=1)]
            mask_mode = 'standalone_gnm_hockey_mask'
        elif raw_triangle_mask:
            d, nearest = cKDTree(result['neutral_flame']).query(result['neutral_gnm'])
            face_set = np.zeros(len(result['neutral_flame']), dtype=bool)
            face_set[np.asarray(renderer.final_mask)] = True
            skin = gnm.vertex_group('skin_exterior') > 0.5
            for name in ['mouth_sock', 'tongue', 'gums', 'teeth']:
                skin &= gnm.vertex_group(name) < 0.5
            keep = skin & face_set[nearest] & (d < 0.025)
            selected = faces[np.all(keep[faces], axis=1)]
            mask_mode = 'nearest_neighbor_triangle_transfer'
        else:
            keep = np.asarray(gnm.vertex_group('skin_exterior')) > 0.5
            for name in ['ears', 'eyes', 'mouth_sock', 'tongue', 'gums', 'teeth']:
                keep &= np.asarray(gnm.vertex_group(name)) < 0.5
            selected = faces[np.all(keep[faces], axis=1)]
            mask_mode = 'broad_skin_exterior_flame_silhouette'

        if len(selected) < 100:
            raise ValueError('Too few GNM rendering faces')
        gr = copy.deepcopy(renderer)
        gr.render_full_head = True
        gr.faces = torch.tensor(selected, dtype=torch.long)[None]
        colors = torch.full_like(result['world_vertices'], 180.0 / 255.0)
        gr.face_colors = face_vertices(colors, gr.faces)
        rendered_raw = gr(result['world_vertices'], result['params']['cam'])['rendered_img']
        rendered = rendered_raw if (hockey_mask or raw_triangle_mask) else rendered_raw * ref_mask

        torch.manual_seed(42)
        np.random.seed(42)
        hull = torch.from_numpy(create_mask(lm, (224, 224))).float().unsqueeze(0)
        render_mask = 1.0 - (ref_img == 0).all(dim=1, keepdim=True).float()
        points, _ = masking.mesh_based_mask_uniform_faces(
            baseline['transformed_vertices'],
            flame_faces=flame.faces_tensor,
            face_probabilities=masking.load_probabilities_per_FLAME_triangle(),
            mask_ratio=0.05,
        )
        pmask = torch.zeros_like(render_mask)
        sign = torch.randint(0, 2, (points.size(0),)) * 2 - 1
        rs = torch.rand((points.size(0),)) * 4 + 1
        bound = (points.size(1) * 0.2 * (rs ** sign)).long()
        for i in range(points.size(0)):
            pmask[i, :, points[i, :bound[i], 1], points[i, :bound[i], 0]] = 1
        masked = masking.masking(image, hull, image * pmask, 10, rendered_mask=render_mask)
        rec_f = generator(torch.cat([ref_img, masked], dim=1))
        rec_g = generator(torch.cat([rendered, masked], dim=1))

        for name, x in [
            ('input', image), ('masked_input', masked),
            ('flame_render', ref_img), ('gnm_render', rendered),
            ('flame_reconstruction', rec_f), ('gnm_reconstruction', rec_g),
        ]:
            save_image(out / f'{name}.png', x)

        def mae(x, region=None):
            delta = (x - image).abs()
            return float(delta.mean()) if region is None else float((delta * region).sum() / (region.sum() * 3).clamp_min(1))

        gnm_cov = (rendered_raw.abs().sum(dim=1, keepdim=True) > 0)
        target_cov = (ref_mask > 0)
        sil_iou = float((gnm_cov & target_cov).sum() / (gnm_cov | target_cov).sum().clamp_min(1))
        report = {
            'render_mask_mode': mask_mode,
            'silhouette_iou': sil_iou,
            'flame_full_image_mae': mae(rec_f),
            'gnm_full_image_mae': mae(rec_g),
            'flame_hull_mae': mae(rec_f, hull),
            'gnm_hull_mae': mae(rec_g, hull),
            'reconstruction_difference_mae': float((rec_g - rec_f).abs().mean()),
            'reconstruction_vs_flame_face_mae': float(((rec_g - rec_f).abs() * ref_mask).sum() / (3.0 * ref_mask.sum().clamp_min(1.0))),
            'render_difference_mae': float((rendered - ref_img).abs().mean()),
            'render_face_mae': float(((rendered - ref_img).abs() * ref_mask).sum() / (3.0 * ref_mask.sum().clamp_min(1.0))),
            'target_missing_pixels': int((target_cov & ~gnm_cov).sum()),
            'gnm_render_faces': len(selected),
        }
        write_json(out / 'translator_report.json', report)
        np.savez(out / 'gnm_render_faces.npz', faces=selected)
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smirk', type=Path, default=COURSE / 'smirk')
    p.add_argument('--gnm-repo', type=Path, default=COURSE / 'gnm')
    p.add_argument('--gnm-model', type=Path, default=Path.home() / '.cache/gnm/models/v3_0/gnm_head.npz')
    p.add_argument('--images', nargs='+', type=Path)
    p.add_argument('--params', type=Path)
    p.add_argument('--out', type=Path, default=ROOT / 'outputs/pipeline_v2')
    p.add_argument('--identity-steps', type=int, default=300)
    p.add_argument('--expression-steps', type=int, default=350)
    p.add_argument('--head-dims', type=int, default=170)
    p.add_argument('--normal-weight', type=float, default=0.15)
    p.add_argument('--normal-min-dot', type=float, default=0.5)
    p.add_argument('--p2plane-weight', type=float, default=1.0)
    p.add_argument('--p2point-weight', type=float, default=0.15)
    p.add_argument('--tail-prior-mult', type=float, default=4.0)
    p.add_argument('--no-refine-alignment', action='store_true')
    p.add_argument('--no-lip-contact', action='store_true')
    p.add_argument('--no-expression-detail', action='store_true')
    p.add_argument('--render-refine-steps', type=int, default=100)
    p.add_argument('--hockey-mask', action='store_true', help='Use GNM native hockey_mask truncation with zero FLAME 2D silhouette clipping (standalone mode)')
    p.add_argument('--raw-triangle-mask', action='store_true', help='Use old nearest-neighbor triangle transfer instead of clean broad skin + FLAME silhouette mask')
    args = p.parse_args()

    if args.params and args.images:
        p.error('Choose --params or --images')
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    args.smirk = args.smirk.resolve()
    args.gnm_repo = args.gnm_repo.resolve()
    args.gnm_model = args.gnm_model.resolve()
    if args.images:
        args.images = [x.resolve() for x in args.images]
    if args.params:
        args.params = args.params.resolve()

    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    sys.path.insert(0, str(args.smirk))
    sys.path.insert(0, str(args.gnm_repo))
    os.chdir(args.smirk)

    from src.FLAME.FLAME import FLAME
    from gnm.shape import gnm_pytorch
    flame = FLAME(flame_model_path=str(args.smirk / 'assets/FLAME2020/generic_model_numpy.pkl')).cpu().eval()
    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model)).cpu().eval()
    gnm.LANDMARK_TYPE = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68

    fitter = FitterV2(
        flame, gnm,
        identity_steps=args.identity_steps,
        expression_steps=args.expression_steps,
        head_dims=args.head_dims,
        normal_weight=args.normal_weight,
        normal_min_dot=args.normal_min_dot,
        p2plane_weight=args.p2plane_weight,
        p2point_weight=args.p2point_weight,
        tail_prior_mult=args.tail_prior_mult,
        refine_alignment=not args.no_refine_alignment,
        use_lip_contact=not args.no_lip_contact,
        expression_detail=not args.no_expression_detail,
    )

    if args.params:
        result = fitter.run(load_params(args.params), args.out)
        print(json.dumps(result['report'], indent=2))
        return

    import src.smirk_encoder as enc
    import timm

    def backbone(name, pretrained=True):
        model = timm.create_model(name, pretrained=False, features_only=True)
        return model, model.feature_info[-1]['num_chs']

    enc.create_backbone = backbone
    from src.smirk_generator import SmirkGenerator
    from src.renderer.renderer import Renderer
    from src.renderer.util import face_vertices
    import src.utils.masking as masking
    from utils.image_utils import create_mask
    from utils.mediapipe_utils import run_mediapipe

    checkpoint_path = args.smirk / 'pretrained_models/SMIRK_em1.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    encoder = enc.SmirkEncoder().cpu().eval()
    generator = SmirkGenerator(in_channels=6, out_channels=3, init_features=32, res_blocks=5).cpu().eval()
    for prefix, model in [('smirk_encoder.', encoder), ('smirk_generator.', generator)]:
        model.load_state_dict({k[len(prefix):]: v for k, v in checkpoint.items() if k.startswith(prefix)}, strict=True)
        for par in model.parameters():
            par.requires_grad_(False)
    renderer = Renderer().cpu().eval()

    sources = args.images
    if sources is None:
        sources = [args.smirk / 'samples/test_image1.png', args.smirk / 'samples/test_image2.png']
        cap = cv2.VideoCapture(str(args.smirk / 'samples/skarsgard.mp4'))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 74)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise ValueError('Cannot extract third sample frame')
        extracted = args.out / 'skarsgard_frame74.png'
        cv2.imwrite(str(extracted), frame)
        sources.append(extracted)

    summary = []
    for index, path in enumerate(sources):
        name = f'{index + 1:02d}_{path.stem}'
        out = args.out / name
        out.mkdir(exist_ok=True)
        print(f'Processing {name}: {path}', flush=True)
        try:
            image, lm = crop_image(path, run_mediapipe)
            with torch.no_grad():
                params = encoder(image)
            result = fitter.run(params, out)
            rr = None
            if args.render_refine_steps > 0:
                rr = render_refine_stage3(result, renderer, gnm, out, steps=args.render_refine_steps, hockey_mask=args.hockey_mask)
            tr = translator_test(result, image, lm, renderer, generator, gnm, flame, out, masking, create_mask, face_vertices, raw_triangle_mask=args.raw_triangle_mask, hockey_mask=args.hockey_mask)
            summary.append({'sample': name, 'source': str(path), 'status': 'completed',
                            'fit': result['report'], 'render_refine': rr, 'translator': tr})
        except Exception as exc:
            import traceback
            (out / 'error.log').write_text(traceback.format_exc())
            summary.append({'sample': name, 'status': 'failed', 'error': str(exc)})
            print(traceback.format_exc(), flush=True)
        write_json(args.out / 'summary.json', {
            'version': 'fit_pipeline_v2',
            'samples': summary,
            'checkpoint': str(checkpoint_path),
            'checkpoint_sha256': hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        })

    completed = [r for r in summary if r['status'] == 'completed']
    if completed:
        labels = ['Input', 'FLAME render', 'GNM render', 'FLAME reconstruction', 'GNM reconstruction']
        files = ['input', 'flame_render', 'gnm_render', 'flame_reconstruction', 'gnm_reconstruction']
        sheet = Image.new('RGB', (224 * 5, 254 * len(completed)), 'white')
        draw = ImageDraw.Draw(sheet)
        for row, res in enumerate(completed):
            for col, (label, file) in enumerate(zip(labels, files)):
                draw.text((224 * col + 4, 254 * row + 3), f'{res["sample"]} / {label}', fill='black')
                sheet.paste(Image.open(args.out / res['sample'] / f'{file}.png'), (224 * col, 254 * row + 30))
        sheet.save(args.out / 'comparison.png')
    print(f'Completed {len(completed)}/{len(sources)} samples. Output: {args.out}', flush=True)
    if len(completed) != len(sources):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
