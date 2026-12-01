"""Bounded training-data calibration of equivalent CKKS-QAT parameterizations."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from youwei_works.author_data import load_author_dataset_builder
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.progressive_recovery import teacher_features
from youwei_works.quant_equalization import rescale_product_branch, set_float_scale_budget
from youwei_works.fft_qat import ScaleBudget
from youwei_works.train_cyclic_qat import atomic_save, cpu_state


def gain_candidates(max_pw2_gain=256., min_dw_power=-5, min_gate_power=-4):
    if not math.isfinite(max_pw2_gain) or max_pw2_gain < 1:
        raise ValueError('PW2 weight gain bound must be finite and at least one')
    if not -20 <= min_dw_power <= 0 or not -20 <= min_gate_power <= 0:
        raise ValueError('minimum gain powers must lie in [-20,0]')
    return [(2.**dw_power, 2.**gate_power)
            for dw_power in range(min_dw_power, 3) for gate_power in range(min_gate_power, 3)
            if 1/max_pw2_gain <= 2.**(dw_power+gate_power) <= 4]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--adaface-repo', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--images', type=int, default=64)
    p.add_argument('--max-pw2-gain', type=float, default=256.,
                   help='bound inverse product-branch gain; does not certify ciphertext noise')
    p.add_argument('--min-dw-power', type=int, default=-5)
    p.add_argument('--min-gate-power', type=int, default=-4)
    for name in ('pw2', 'dw', 'pw1'):
        p.add_argument('--'+name+'-bits', type=int)
    p.add_argument('--total-bits', type=int, default=32,
                   help='sum of the three weight encoder scale bits; not ciphertext modulus')
    a = p.parse_args()
    candidates = gain_candidates(a.max_pw2_gain, a.min_dw_power, a.min_gate_power)
    requested_bits = (a.pw2_bits, a.dw_bits, a.pw1_bits)
    if any(value is not None for value in requested_bits) and any(value is None for value in requested_bits):
        p.error('explicit budget changes require all three layer bits')
    if a.total_bits != 32 and a.dw_bits is None:
        p.error('a nondefault total requires all three layer bits')
    requested_budget = (ScaleBudget(pw2_bits=a.pw2_bits, dw_bits=a.dw_bits, pw1_bits=a.pw1_bits,
                                   total_bits=a.total_bits)
                        if a.dw_bits is not None else None)
    rank, local, world = (int(os.environ.get(k, d)) for k, d in
                          (('RANK', '0'), ('LOCAL_RANK', '0'), ('WORLD_SIZE', '1')))
    torch.cuda.set_device(local)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group('nccl')
    model, _ = load_checkpoint(a.checkpoint, qat_enabled=False)
    original_budget = model.export_metadata()['budget']
    if requested_budget is not None:
        set_float_scale_budget(model, requested_budget)
    model.cuda().eval()
    dataset = load_author_dataset_builder(a.adaface_repo)(str(a.data_root), 'ms1m-retinaface-t1', augment=False)
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(123))[:a.images].tolist()
    images = torch.stack([item[0] for item in Subset(dataset, indices)]).flip(1).cuda()
    baseline_embedding, states = teacher_features(model, images)
    finite = torch.isfinite(baseline_embedding).all(1)
    for state in states:
        finite &= torch.isfinite(state).flatten(1).all(1)
    if int(finite.sum()) < 16:
        raise FloatingPointError('too few finite calibration training images')
    states = [state[finite] for state in states]
    images = images[finite]
    baseline_embedding = baseline_embedding[finite]
    selected = []
    for i in range(rank, len(model.blocks), world):
        original = model.blocks[i]
        block = copy.deepcopy(original)
        block.qat_enabled = True
        saved = {name: value.clone() for name, value in block.state_dict().items()}
        inp, prev = states[i], None if i == 0 else states[i-1]
        target = states[i+1]
        best = None
        initial = None
        for dw_gain, gate_gain in candidates:
            block.load_state_dict(saved, strict=True)
            rescale_product_branch(block, dw_gain, gate_gain)
            output = block(inp, prev)
            error = float((output-target).square().mean()/target.square().mean().clamp_min(1e-6))
            if dw_gain == gate_gain == 1:
                initial = error
            if math.isfinite(error) and (best is None or error < best['error']):
                best = {'block': i, 'dw_gain': dw_gain, 'gate_gain': gate_gain,
                        'product_range_gain': dw_gain*gate_gain, 'error': error}
        if best is None:
            raise FloatingPointError(f'no finite equalization candidate for block {i}')
        best['initial_error'] = initial
        selected.append(best)
        print(json.dumps(best), flush=True)
    if world > 1:
        gathered = [None]*world if rank == 0 else None
        dist.gather_object(selected, gathered, dst=0)
    else:
        gathered = [selected]
    if rank == 0:
        selections = sorted([item for part in gathered for item in part], key=lambda row: row['block'])
        for row in selections:
            rescale_product_branch(model.blocks[row['block']], row['dw_gain'], row['gate_gain'])
        preserved = model(images)
        fp_error = float((preserved-baseline_embedding).abs().max())
        torch.testing.assert_close(preserved, baseline_embedding, atol=2e-5, rtol=2e-5)
        report = {'source_checkpoint': str(a.checkpoint.resolve()),
                  'source_sha256': hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                  'calibration_source': '64 seeded training faces, not validation data',
                  'images': len(images), 'floating_max_abs_difference': fp_error,
                  'bits': model.export_metadata()['budget'], 'blocks': selections,
                  'source_bits': original_budget,
                  'max_product_range_gain': max(row['product_range_gain'] for row in selections),
                  'max_pw2_weight_gain': max(1/row['product_range_gain'] for row in selections),
                  'search_max_pw2_gain': a.max_pw2_gain,
                  'search_gain_candidates': candidates}
        a.output.mkdir(parents=True, exist_ok=False)
        (a.output/'equalization.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        atomic_save({**model.export_metadata(), 'state_dict': cpu_state(model),
                     'equalization': report}, a.output/'student_equalized.pt')
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
