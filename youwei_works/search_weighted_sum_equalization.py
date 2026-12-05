"""Equivalent DW/PW1/PW2 equalization at fixed single-DW deployment scales.

u'=a*u,g'=b*g,PW2'=PW2/(a*b) preserves the floating block function.
The default b=1/a also preserves the internal product range.
Selection uses quantized block-output error on training faces, including skip
encoding. Neither the inference graph nor the 8/12/6/2 budget is changed.
"""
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
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.fft_qat import CKKSChannelCodec
from youwei_works.progressive_recovery import teacher_features
from youwei_works.quant_equalization import rescale_product_branch
from youwei_works.train_cyclic_qat import atomic_save, cpu_state
from youwei_works.weighted_sum_qat import WeightedSumPolicy, WeightedSumQATNet
from youwei_works.state_gauge import gauge_teacher_states, saved_gains


def reciprocal_candidates(max_power=12):
    if type(max_power) is not int or not 0 <= max_power <= 16:
        raise ValueError('DW boost power must be an integer in [0,16]')
    return [(2.**power, 2.**(-power)) for power in range(max_power+1)]


def equalization_candidates(max_power=12, product_powers=(0,)):
    reciprocal = reciprocal_candidates(max_power)
    if (not product_powers or any(type(power) is not int or not -4 <= power <= 4
                                 for power in product_powers)):
        raise ValueError('product powers must be nonempty integers in [-4,4]')
    # Always include identity and the reciprocal baseline, independent of CLI order.
    powers = sorted(set(product_powers) | {0})
    return [(a, b*2.**power) for a, b in reciprocal for power in powers]


def compose_equalization(parent, selections):
    previous = {row['block']: row for row in (parent or {}).get('blocks', [])}
    blocks = []
    for row in selections:
        old = previous.get(row['block'], {})
        blocks.append({'block': row['block'],
                       'dw_gain': old.get('dw_gain', 1.)*row['dw_gain'],
                       'gate_gain': old.get('gate_gain', 1.)*row['gate_gain']})
    return {'blocks': blocks, 'incremental_blocks': selections,
            'source_equalization': parent,
            'method': 'function-preserving single-DW/PW1/PW2 equalization'}


@torch.no_grad()
def weight_stats(block):
    result = {}
    for name, (slots, scale, _) in block.encoded_slots().items():
        coefficients = CKKSChannelCodec.round_coefficients(CKKSChannelCodec.encode(slots)*scale)
        decoded = CKKSChannelCodec.decode(coefficients/scale)
        result[name] = {'scale': scale, 'zero_masks': int((coefficients == 0).all(-1).sum()),
                        'masks': len(coefficients), 'max_abs_integer': int(coefficients.abs().max()),
                        'relative_weight_l2_error': float((decoded-slots.double()).norm()
                                                          /slots.double().norm().clamp_min(1e-30))}
    return result


@torch.no_grad()
def select_reciprocal_gain(original, current, previous, target, max_power=12,
                           product_powers=(0,), output_gain=None):
    """Return the best deployment-error candidate without mutating original."""
    block = copy.deepcopy(original).eval()
    block.training_extra_bits = 0
    block.qat_enabled = False
    floating_reference = block(current, previous)
    saved = cpu_state(block)
    inverse = 1. if output_gain is None else output_gain[None, :, None, None].reciprocal()
    denominator = (target*inverse).square().mean().clamp_min(1e-6)
    float_denominator = (floating_reference*inverse).square().mean().clamp_min(1e-6)
    candidates = []
    block.qat_enabled = True
    before_stats = weight_stats(block)
    for dw_gain, gate_gain in equalization_candidates(max_power, product_powers):
        block.load_state_dict(saved, strict=True)
        rescale_product_branch(block, dw_gain, gate_gain)
        output = block(current, previous)
        error = float(((output-target)*inverse).square().mean()/denominator)
        if torch.isfinite(output).all() and torch.isfinite(torch.tensor(error)):
            candidates.append({'dw_gain': dw_gain, 'gate_gain': gate_gain,
                               'product_range_gain': dw_gain*gate_gain,
                               'teacher_nmse': error,
                               'float_encoding_nmse': float(((output-floating_reference)*inverse).square().mean()/float_denominator)})
    if not candidates:
        raise FloatingPointError('no finite deployment-scale equalization candidate')
    best = min(candidates, key=lambda row: row['teacher_nmse'])
    initial = next((row for row in candidates if row['dw_gain'] == row['gate_gain'] == 1.), None)
    block.load_state_dict(saved, strict=True)
    rescale_product_branch(block, best['dw_gain'], best['gate_gain'])
    after_stats = weight_stats(block)
    block.qat_enabled = False
    preserved = block(current, previous)
    torch.testing.assert_close(preserved, floating_reference, atol=2e-5, rtol=2e-5)
    return {**best, 'initial_teacher_nmse': initial['teacher_nmse'] if initial else None,
            'initial_float_encoding_nmse': initial['float_encoding_nmse'] if initial else None,
            'floating_max_abs_difference': float((preserved-floating_reference).abs().max()),
            'weights_before': before_stats, 'weights_after': after_stats,
            'candidates': candidates}


def embedding_comparison(output, reference):
    valid = (torch.isfinite(output).all(1) & torch.isfinite(reference).all(1)
             & (output.double().norm(dim=1) > 0) & (reference.double().norm(dim=1) > 0))
    return {'images': len(output), 'invalid_images': int((~valid).sum()),
            'mean_cosine_to_teacher_on_valid': float(F.cosine_similarity(
                output[valid].double(), reference[valid].double()).mean())
            if valid.any() else None}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--init', type=Path, help='optional recovered block-dyadic student; checkpoint remains the frozen teacher')
    p.add_argument('--skip-bits', type=int, default=8)
    p.add_argument('--adaface-repo', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--images', type=int, default=64, help='calibration count; an equal count is reserved as training-data holdout')
    p.add_argument('--max-power', type=int, default=12)
    p.add_argument('--product-powers', type=int, nargs='+', default=[0],
                   help='powers of two for internal product gain; each in [-4,4], zero always included')
    a = p.parse_args()
    equalization_candidates(a.max_power, a.product_powers)
    if a.output.exists() or a.images < 16:
        p.error('choose a new output and at least16 calibration images')
    rank, local, world = (int(os.environ.get(k, d)) for k, d in
                          (('RANK', '0'), ('LOCAL_RANK', '0'), ('WORLD_SIZE', '1')))
    torch.cuda.set_device(local)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        # Ranks only exchange small Python reports; GPU tensors stay local.
        # CPU gather avoids requiring NCCL peer/SHM support on the chosen node.
        dist.init_process_group('gloo')
    teacher, source = load_checkpoint(a.checkpoint)
    teacher.cuda().eval().requires_grad_(False)
    if not teacher.qat_enabled:
        raise ValueError('use the saved,verified QAT model as the frozen teacher')
    if a.init is not None:
        from youwei_works.dyadic_skip import DyadicSkipQATNet
        recovered, source = load_checkpoint(a.init)
        if not isinstance(recovered, DyadicSkipQATNet):
            raise ValueError('--init requires a recovered block-dyadic checkpoint')
        model = DyadicSkipQATNet.from_model(recovered, WeightedSumPolicy(a.skip_bits, False)).cuda().eval()
        model.set_qat(True)
    else:
        model = WeightedSumQATNet.from_model(teacher, WeightedSumPolicy(a.skip_bits, False)).cuda().eval()
    dataset = load_author_dataset_builder(a.adaface_repo)(str(a.data_root), 'ms1m-retinaface-t1', augment=False)
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(123))[:2*a.images].tolist()
    images = torch.stack([dataset[i][0] for i in indices]).flip(1).cuda()
    target, states = teacher_features(teacher, images)
    state_gains = saved_gains(model, source)
    states = gauge_teacher_states(states, state_gains)
    finite = torch.isfinite(target).all(1)
    for state in states:
        finite &= torch.isfinite(state).flatten(1).all(1)
    if int(finite[:a.images].sum()) < 16 or int(finite[a.images:].sum()) < 16:
        raise FloatingPointError('too few finite teacher images in calibration or holdout')
    calibration = torch.nonzero(finite[:a.images]).flatten()
    holdout = torch.nonzero(finite[a.images:]).flatten()+a.images
    before = embedding_comparison(model(images), target)
    model.set_qat(False)
    floating_reference = model(images)
    if not torch.isfinite(floating_reference[finite]).all():
        raise FloatingPointError('floating reference has nonfinite calibration images')
    selected = []
    for i in range(rank, len(model.blocks), world):
        current = states[i][calibration]
        previous = None if i == 0 else states[i-1][calibration]
        row = select_reciprocal_gain(model.blocks[i], current, previous, states[i+1][calibration],
                                     a.max_power, a.product_powers,
                                     output_gain=None if state_gains is None else state_gains[i+1])
        row['block'] = i
        print(json.dumps({k: row[k] for k in ('block', 'dw_gain', 'gate_gain', 'initial_teacher_nmse', 'teacher_nmse')}), flush=True)
        selected.append(row)
    if world > 1:
        gathered = [None]*world if rank == 0 else None
        dist.gather_object(selected, gathered, dst=0)
    else:
        gathered = [selected]
    if rank == 0:
        selections = sorted([row for part in gathered for row in part], key=lambda row: row['block'])
        for row in selections:
            rescale_product_branch(model.blocks[row['block']], row['dw_gain'], row['gate_gain'])
        preserved = model(images)
        torch.testing.assert_close(preserved[finite], floating_reference[finite], atol=2e-5, rtol=2e-5)
        fp_difference = float((preserved[finite]-floating_reference[finite]).abs().max())
        model.set_qat(True)
        output = model(images)
        report = {'source_checkpoint': str(a.checkpoint.resolve()),
                  'source_sha256': hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                  'student_init_checkpoint': str(a.init.resolve()) if a.init else None,
                  'student_init_sha256': hashlib.sha256(a.init.read_bytes()).hexdigest() if a.init else None,
                  'method': 'per-block equivalent powers of two,selected by deployment quantized block NMSE',
                  'searched_product_powers': sorted(set(a.product_powers) | {0}),
                  'calibration_source': 'seeded MS1M training faces; no benchmark/validation faces',
                  'calibration_indices': [indices[i] for i in calibration.cpu().tolist()],
                  'holdout_indices': [indices[i] for i in holdout.cpu().tolist()],
                  'calibration_images': len(calibration), 'holdout_images': len(holdout),
                  'weighted_scale_budget': model.export_metadata()['weighted_scale_budget'],
                  'floating_full_embedding_max_abs_difference': fp_difference,
                  'blocks': selections, 'before_embedding_comparison': before,
                  'after_calibration_embedding_comparison': embedding_comparison(output[calibration], target[calibration]),
                  'after_holdout_embedding_comparison': embedding_comparison(output[holdout], target[holdout]),
                  'product_range_gains': [row['product_range_gain'] for row in selections],
                  'additional_inference_operations': 0,
                  'rescale_proxy': False, 'max_dw_boost': max(row['dw_gain'] for row in selections)}
        equalization = compose_equalization(source.get('equalization'), selections)
        equalization['calibration_report'] = report
        model.set_qat(False)
        a.output.mkdir(parents=True)
        (a.output/'equalization.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        atomic_save({**model.export_metadata(), 'state_dict': cpu_state(model),
                     'equalization': equalization, 'weighted_sum_equalization': report,
                     'state_equalization': source.get('state_equalization'),
                     'encoder_verified': source.get('encoder_verified', False)}, a.output/'student_equalized.pt')
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
