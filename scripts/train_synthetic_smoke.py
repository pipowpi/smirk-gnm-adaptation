"""CUDA-only optimizer wiring test using synthetic GNM landmark targets.

This deliberately fits one artificial pair; it is not real-image training or
evidence of generalization. No FLAME parameters or fitting are used.
"""
import argparse
import json
from pathlib import Path
import sys
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['gnm-repo', 'smirk-repo', 'model', 'checkpoint', 'output']:
        p.add_argument('--' + name, required=True)
    p.add_argument('--steps', type=int, default=30)
    a = p.parse_args()
    assert torch.cuda.is_available(), 'CUDA required; no CPU fallback'
    assert a.steps > 0
    sys.path[:0] = [a.gnm_repo, a.smirk_repo, str(Path(__file__).resolve().parents[1] / 'src')]
    from gnm.shape import gnm_pytorch
    from smirk_gnm.gnm_renderer import GNMRenderer
    from smirk_gnm.gnm_encoder import GNMEncoder
    torch.manual_seed(123)
    device = torch.device('cuda')
    model = gnm_pytorch.GNM.from_custom_file(a.model).to(device).eval()
    renderer = GNMRenderer(model).to(device)
    neutral = model.template_vertex_positions[renderer.vertex_ids].detach()
    center = (neutral.amin(0) + neutral.amax(0)) / 2
    scale = 1.6 / (neutral.amax(0) - neutral.amin(0))[:2].max()
    cam = torch.stack([scale, -center[0], -center[1]])[None]
    encoder = GNMEncoder(model, cam).to(device).eval()
    encoder.load_smirk_backbones(torch.load(a.checkpoint, map_location='cpu', weights_only=True))
    # Freeze feature extractors for the small optimizer test, including BN stats.
    for branch in (encoder.shape_encoder, encoder.expression_encoder, encoder.pose_encoder):
        branch.encoder.requires_grad_(False)
    target_params = {'identity': torch.randn(1, model.identity_dim, device=device)*.03,
        'expression': torch.zeros(1, model.expression_dim, device=device),
        'rotations': torch.zeros(1, model.num_joints, 3, device=device),
        'translation': torch.zeros(1, 3, device=device)}
    target_params['rotations'][:, encoder.head_joint, 1] = .05
    with torch.no_grad():
        v, landmarks = model.vertices_and_landmarks(gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68, **target_params)
        result = renderer(v, cam, landmarks=landmarks)
        image, target = result['rendered_img'].detach(), result['landmarks'].detach()
    optimizer = torch.optim.Adam([p for p in encoder.parameters() if p.requires_grad], lr=1e-4)
    def objective():
        params = encoder(image)
        _, predicted = model.vertices_and_landmarks(gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68,
                     **{k: v for k, v in params.items() if k != 'camera'})
        from src.renderer.util import batch_orth_proj
        projected = batch_orth_proj(predicted, params['camera'])[..., :2] * image.new_tensor([1., -1.])
        lmk = (projected - target).square().mean()
        reg = 1e-4 * (params['identity'].square().mean() + params['expression'].square().mean())
        return lmk, reg
    history = []
    for step in range(a.steps):
        optimizer.zero_grad(set_to_none=True)
        lmk, reg = objective()
        loss = lmk + reg
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in encoder.parameters() if p.requires_grad and p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.)
        optimizer.step()
        history.append({'step': step, 'landmark_mse': lmk.item(), 'total_loss': loss.item()})
    with torch.no_grad():
        final, _ = objective()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    report = {'gpu': torch.cuda.get_device_name(0), 'steps': a.steps,
        'initial_landmark_mse': history[0]['landmark_mse'], 'final_landmark_mse': final.item(),
        'decreased': final.item() < history[0]['landmark_mse'], 'history': history,
        'scope': 'Synthetic one-pair optimizer smoke test only; NOT trained on human photographs.'}
    (out/'synthetic_smoke.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'history'}, indent=2))
    if not report['decreased']:
        raise RuntimeError('Optimizer test did not reduce landmark error; inspect report')


if __name__ == '__main__':
    main()
