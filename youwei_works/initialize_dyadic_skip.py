"""Fit block-shared dyadic skips on training faces before structural recovery."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from youwei_works.author_data import load_author_dataset_builder
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.dyadic_skip import DyadicSkipQATNet
from youwei_works.fft_qat import CKKSChannelCodec
from youwei_works.progressive_recovery import teacher_features
from youwei_works.search_weighted_sum_equalization import embedding_comparison
from youwei_works.train_cyclic_qat import atomic_save, cpu_state
from youwei_works.weighted_sum_qat import WeightedSumPolicy


@torch.no_grad()
def fit_dyadic_pair(current, previous, target, bits, prior, ridge_fraction=1e-3):
    """Regularized 2x2 least squares, then local integer-grid search.

    Channel-mean source skips are the ridge prior. All spatial positions and
    channels contribute, but only two coefficients are fitted. No test faces.
    """
    WeightedSumPolicy(bits)
    x = current.double().flatten()
    z = torch.zeros_like(x) if previous is None else previous.double().flatten()
    y = target.double().flatten()
    if not torch.isfinite(torch.stack((x, z, y))).all():
        raise ValueError('skip calibration requires finite source activations')
    gram = torch.stack((x.square().mean(), (x*z).mean(), (x*z).mean(), z.square().mean())).reshape(2, 2)
    rhs = torch.stack(((x*y).mean(), (z*y).mean()))
    prior = torch.as_tensor(prior, dtype=x.dtype, device=x.device).clone()
    ridge = ridge_fraction*gram.trace().clamp_min(1e-20)
    solution = torch.linalg.solve(gram+ridge*torch.eye(2, device=x.device, dtype=x.dtype), rhs+ridge*prior)
    if previous is None:
        solution[0] = rhs[0]/gram[0, 0].clamp_min(1e-20)
        solution[1] = prior[1] = 0
    scale = 2**bits
    centre = CKKSChannelCodec.round_coefficients(solution*scale)
    offsets = torch.arange(-4, 5, dtype=x.dtype, device=x.device)
    first = centre[0]+offsets
    second = torch.zeros(1, dtype=x.dtype, device=x.device) if previous is None else centre[1]+offsets
    grid = torch.cartesian_prod(first, second).reshape(-1, 2)
    prior_integer = CKKSChannelCodec.round_coefficients(prior*scale)
    grid = torch.cat((grid, prior_integer[None, :]), dim=0)
    candidates = grid/scale
    errors = (y.square().mean()-2*(candidates*rhs).sum(1)
              +((candidates@gram)*candidates).sum(1)).clamp_min(0)
    objective = errors+ridge*(candidates-prior).square().sum(1)
    index = int(objective.argmin())
    chosen = candidates[index]
    return {'current': float(chosen[0]), 'previous': float(chosen[1]),
            'current_numerator': int(grid[index, 0]), 'previous_numerator': int(grid[index, 1]),
            'denominator_bits': bits, 'prior_channel_means': prior.cpu().tolist(),
            'continuous_solution': solution.cpu().tolist(), 'ridge_fraction': ridge_fraction,
            'residual_input_nmse': float(errors[index]/y.square().mean().clamp_min(1e-20)),
            'prior_dyadic_residual_input_nmse': float(errors[-1]/y.square().mean().clamp_min(1e-20))}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--adaface-repo', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--skip-bits', type=int, default=4)
    p.add_argument('--images', type=int, default=64)
    a = p.parse_args()
    if a.output.exists() or a.images < 16:
        p.error('choose a new output and at least16 calibration images')
    policy = WeightedSumPolicy(a.skip_bits)
    rank, local, world = (int(os.environ.get(k, v)) for k, v in
                          (('RANK', '0'), ('LOCAL_RANK', '0'), ('WORLD_SIZE', '1')))
    torch.set_num_threads(1)
    torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group('gloo')
    teacher, source = load_checkpoint(a.source)
    if source.get('format') != 'youwei-cyclic-folded-qat-v1' or not teacher.qat_enabled:
        raise ValueError('initialize from the verified folded-QAT baseline')
    teacher.cuda().eval().requires_grad_(False)
    model = DyadicSkipQATNet.from_model(teacher, policy).cuda().eval()
    model.set_qat(False)
    dataset = load_author_dataset_builder(a.adaface_repo)(str(a.data_root), 'ms1m-retinaface-t1', augment=False)
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(123))[:2*a.images].tolist()
    images = torch.stack([dataset[i][0] for i in indices]).flip(1).cuda()
    target, states = teacher_features(teacher, images)
    finite = torch.isfinite(target).all(1)
    for state in states:
        finite &= torch.isfinite(state).flatten(1).all(1)
    calibration = torch.nonzero(finite[:a.images]).flatten()
    holdout = torch.nonzero(finite[a.images:]).flatten()+a.images
    if min(len(calibration), len(holdout)) < 16:
        raise FloatingPointError('too few finite teacher faces for calibration and holdout')
    before = embedding_comparison(model(images), target)
    rows = []
    for i in range(rank, len(model.blocks), world):
        current = states[i][calibration]
        previous = None if i == 0 else states[i-1][calibration]
        original = teacher.blocks[i]
        weights = [CKKSChannelCodec.quantize(s[None, :], 2**teacher.folded_policy.skip_bits)
                   .reshape(1, -1, 1, 1) for s in (original.s0, original.s1)]
        weighted = current*weights[0]
        if previous is not None:
            weighted = weighted+previous*weights[1]
        row = fit_dyadic_pair(current, previous, weighted, a.skip_bits,
                              [float(original.s0.mean()), float(original.s1.mean())])
        row['block'] = i
        block = model.blocks[i]
        block.s0.fill_(row['current'])
        block.s1.fill_(row['previous'])
        prediction = block(current, previous)
        row['floating_block_teacher_nmse'] = float((prediction-states[i+1][calibration]).square().mean()
                                                  /states[i+1][calibration].square().mean().clamp_min(1e-6))
        rows.append(row)
        print(json.dumps(row), flush=True)
    if world > 1:
        gathered = [None]*world if rank == 0 else None
        dist.gather_object(rows, gathered, dst=0)
    else:
        gathered = [rows]
    if rank == 0:
        rows = sorted([r for part in gathered for r in part], key=lambda r: r['block'])
        for row in rows:
            model.blocks[row['block']].s0.fill_(row['current'])
            model.blocks[row['block']].s1.fill_(row['previous'])
        output = model(images)
        report = {'source': str(a.source.resolve()), 'source_sha256': hashlib.sha256(a.source.read_bytes()).hexdigest(),
                  'method': 'two block-shared dyadic scalars; regularized activation-weighted least squares',
                  'calibration_source': 'seeded MS1M training images; no benchmark faces',
                  'calibration_indices': [indices[i] for i in calibration.cpu().tolist()],
                  'holdout_indices': [indices[i] for i in holdout.cpu().tolist()],
                  'weighted_scale_budget': model.export_metadata()['weighted_scale_budget'],
                  'floating_dw_pw_recovery': True, 'dyadic_projection_active': True,
                  'function_preserving_conversion': False, 'blocks': rows,
                  'before_mean_initialization_embedding': before,
                  'after_calibration_embedding': embedding_comparison(output[calibration], target[calibration]),
                  'after_holdout_embedding': embedding_comparison(output[holdout], target[holdout])}
        a.output.mkdir(parents=True)
        (a.output/'initialization.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        atomic_save({**model.export_metadata(), 'state_dict': cpu_state(model),
                     'equalization': source.get('equalization'), 'dyadic_initialization': report},
                    a.output/'student_initialized.pt')
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
