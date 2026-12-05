"""Fold channel-state scales before fitting two shared dyadic skips per block."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F

from youwei_works.author_data import load_author_dataset_builder
from youwei_works.cyclic_model import CyclicQATNet, load_checkpoint
from youwei_works.dyadic_skip import DyadicSkipQATNet
from youwei_works.fft_qat import CKKSChannelCodec
from youwei_works.initialize_dyadic_skip import fit_dyadic_pair
from youwei_works.progressive_recovery import teacher_features
from youwei_works.search_weighted_sum_equalization import embedding_comparison
from youwei_works.state_gauge import FORMAT, apply_channel_state_gauge_, gauge_teacher_states
from youwei_works.train_cyclic_qat import atomic_save, cpu_state
from youwei_works.weighted_sum_qat import WeightedSumPolicy


def choose_gains(model, bits, minimum=1/64, maximum=64.):
    WeightedSumPolicy(bits)
    if not 0 < minimum <= 1 <= maximum:
        raise ValueError('gain bounds must include1 and be positive')
    gains = [torch.ones(model.channels, device=next(model.parameters()).device, dtype=torch.float64)]
    priors, rows = [], []
    for i, block in enumerate(model.blocks):
        s0 = block.s0.detach().double()
        if s0.numel() != model.channels or (s0 <= .05).any():
            raise ValueError('positive source channel skips above.05 required for stable state gauge')
        ratio = gains[-1]/s0
        alpha = CKKSChannelCodec.round_coefficients((ratio.median().reciprocal()*2**bits))/2**bits
        alpha = alpha.clamp_min(1/2**bits)
        raw = alpha*ratio
        gain = raw.clamp(minimum, maximum)
        gains.append(gain)
        priors.append(float(alpha))
        rows.append({'block': i, 'current_scalar_prior': float(alpha),
                     'gain_min': float(gain.min()), 'gain_max': float(gain.max()),
                     'clipped_channels': int((raw != gain).sum())})
    return torch.stack(gains).to(next(model.parameters()).dtype), priors, rows


def floating_vector_model(source):
    model = CyclicQATNet(arch_config=source.arch_config, budget=source.budget, qat_enabled=False)
    parameter = next(source.parameters())
    model.to(device=parameter.device, dtype=parameter.dtype)
    state = {k: v for k, v in source.state_dict().items() if k not in ('_folded_spec', '_weighted_sum_spec')}
    model.load_state_dict(state, strict=True)
    model.set_qat(False)
    return model.eval()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--adaface-repo', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--skip-bits', type=int, default=3)
    p.add_argument('--images', type=int, default=64)
    p.add_argument('--minimum-gain', type=float, default=1/64)
    p.add_argument('--maximum-gain', type=float, default=64.)
    a = p.parse_args()
    if a.output.exists() or a.images < 16:
        p.error('choose a new output and at least16 training images per split')
    rank, local, world = (int(os.environ.get(k, v)) for k, v in
                          (('RANK', '0'), ('LOCAL_RANK', '0'), ('WORLD_SIZE', '1')))
    torch.set_num_threads(1); torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group('gloo')
    reference, source = load_checkpoint(a.source)
    reference.cuda().eval().requires_grad_(False)
    vector = floating_vector_model(reference)
    gains, priors, gain_rows = choose_gains(vector, a.skip_bits, a.minimum_gain, a.maximum_gain)
    gauged = apply_channel_state_gauge_(copy.deepcopy(vector), gains).eval()
    model = DyadicSkipQATNet.from_model(gauged, WeightedSumPolicy(a.skip_bits)).eval()
    dataset = load_author_dataset_builder(a.adaface_repo)(str(a.data_root), 'ms1m-retinaface-t1', augment=False)
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(123))[:2*a.images].tolist()
    images = torch.stack([dataset[i][0] for i in indices]).flip(1).cuda()
    target, states = teacher_features(vector, images)
    states = gauge_teacher_states(states, gains)
    preserved, actual_states = teacher_features(gauged, images)
    finite = torch.isfinite(target).all(1) & torch.isfinite(preserved).all(1)
    for state in states: finite &= torch.isfinite(state).flatten(1).all(1)
    calibration = torch.nonzero(finite[:a.images]).flatten()
    holdout = torch.nonzero(finite[a.images:]).flatten()+a.images
    if min(len(calibration), len(holdout)) < 16:
        raise FloatingPointError('too few finite floating source faces for a state-gauge proof')
    torch.testing.assert_close(preserved[finite], target[finite], atol=1e-3, rtol=1e-3)
    state_errors = [float((x[finite]-y[finite]).square().mean()/y[finite].square().mean().clamp_min(1e-12))
                    for x, y in zip(actual_states, states)]
    before = embedding_comparison(model(images), target)
    rows = []
    for i in range(rank, len(model.blocks), world):
        current = states[i][calibration]
        previous = None if i == 0 else states[i-1][calibration]
        source_block, block = gauged.blocks[i], model.blocks[i]
        weighted = source_block.s0[None, :, None, None]*current
        if previous is not None: weighted += source_block.s1[None, :, None, None]*previous
        inverse = gains[i+1][None, :, None, None].reciprocal()
        row = fit_dyadic_pair(current*inverse, None if previous is None else previous*inverse,
                              weighted*inverse, a.skip_bits,
                              [priors[i], float(source_block.s1.mean())])
        candidates = []
        for da in (-1, 0, 1):
            for db in ((0,) if i == 0 else (-1, 0, 1)):
                alpha, beta = row['current']+da/2**a.skip_bits, row['previous']+db/2**a.skip_bits
                block.s0.fill_(alpha); block.s1.fill_(beta)
                prediction = block(current, previous)
                error = float(((prediction-states[i+1][calibration])*inverse).square().mean()
                              /(states[i+1][calibration]*inverse).square().mean().clamp_min(1e-6))
                if torch.isfinite(prediction).all(): candidates.append((error, alpha, beta))
        if not candidates: raise FloatingPointError('no finite shared-scalar candidate')
        error, alpha, beta = min(candidates)
        block.s0.fill_(alpha); block.s1.fill_(beta)
        held_current = states[i][holdout]
        held_previous = None if i == 0 else states[i-1][holdout]
        held_input = block.skip_input(held_current, held_previous)
        parameters = block.effective_parameters()
        u = block.dw(held_input, *parameters['dw'])
        g = F.conv2d(u, *parameters['pw1'])
        ranges = {name: {'all_finite': bool(torch.isfinite(value).all()),
                         'max_abs': float(value.abs().max()) if torch.isfinite(value).all() else None}
                  for name, value in (('u',u),('g',g),('product',u*g))}
        row.update(block=i, current=alpha, previous=beta, current_numerator=round(alpha*2**a.skip_bits),
                   previous_numerator=round(beta*2**a.skip_bits), floating_block_teacher_nmse=error,
                   heldout_teacher_state_bilinear_ranges=ranges)
        rows.append(row)
        print(json.dumps({'block': i, 'current': alpha, 'previous': beta, 'block_nmse': error}), flush=True)
    if world > 1:
        gathered = [None]*world if rank == 0 else None
        dist.gather_object(rows, gathered, dst=0)
    else: gathered = [rows]
    if rank == 0:
        rows = sorted([r for part in gathered for r in part], key=lambda r:r['block'])
        for row in rows:
            model.blocks[row['block']].s0.fill_(row['current'])
            model.blocks[row['block']].s1.fill_(row['previous'])
        output, benchmark_reference = model(images), reference(images)
        peak_cal = [float(state[calibration].abs().max()) for state in states]
        peak_hold = [float(state[holdout].abs().max()) for state in states]
        report = {'source': str(a.source.resolve()), 'source_sha256': hashlib.sha256(a.source.read_bytes()).hexdigest(),
                  'method': 'channel-state gauge folded into existing BN/PW/head, then shared dyadic skip fit in original teacher error coordinates',
                  'uses_ijbc_images_or_pair_labels': False, 'calibration_source': 'seeded MS1M training images only',
                  'calibration_indices': [indices[i] for i in calibration.cpu().tolist()],
                  'holdout_indices': [indices[i] for i in holdout.cpu().tolist()],
                  'gain_bounds': [a.minimum_gain,a.maximum_gain], 'channel_gains': gain_rows,
                  'floating_vector_gauge_embedding_max_abs_difference': float((preserved[finite]-target[finite]).abs().max()),
                  'floating_vector_gauge_state_nmse': state_errors, 'calibration_state_peaks': peak_cal,
                  'holdout_state_peaks': peak_hold, 'blocks': rows,
                  'scalar_replacement_is_function_preserving': False,
                  'before_scalar_fit': before,
                  'after_scalar_fit_calibration': embedding_comparison(output[calibration], target[calibration]),
                  'after_scalar_fit_holdout': embedding_comparison(output[holdout], target[holdout]),
                  'after_scalar_fit_to_saved_source': embedding_comparison(output, benchmark_reference),
                  'weighted_scale_budget': model.export_metadata()['weighted_scale_budget'],
                  'additional_inference_operations': 0, 'ciphertext_execution_verified': False}
        metadata = {'format': FORMAT, 'gains': gains.cpu(), 'source_sha256': report['source_sha256'],
                    'gain_bounds': report['gain_bounds'], 'teacher_state_coordinates': 'multiply each teacher state by its channel gains'}
        a.output.mkdir(parents=True)
        (a.output/'initialization.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        for net, name in ((model,'student_initialized.pt'), (gauged,'student_vector_anchor.pt')):
            atomic_save({**net.export_metadata(), 'state_dict':cpu_state(net), 'state_equalization':metadata,
                         'equalization': source.get('equalization'), 'state_gauge_initialization':report}, a.output/name)
    if world > 1: dist.destroy_process_group()


if __name__ == '__main__': main()
