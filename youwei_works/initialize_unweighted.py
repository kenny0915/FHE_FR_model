"""Training-face affine warm start for existing fixed-sum polynomial blocks.

DW becomes an identity tap and PW1 starts at the constant one, so PW2 can
initially fit target-current-previous. All these parameters remain trainable;
the original quadratic branch, graph and multiplicative depth are retained.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F

from youwei_works.author_data import load_author_dataset_builder
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.progressive_recovery import teacher_features
from youwei_works.train_cyclic_qat import atomic_save, cpu_state
from youwei_works.unweighted_skip import UnweightedQATNet


@torch.no_grad()
def fit_affine_block(block, current, previous, target, ridge=.01):
    if block.qat_enabled or ridge <= 0:
        raise ValueError('affine initialization requires a floating block and positive ridge')
    inp = current+previous
    before = block(current, previous)
    features = inp.permute(0, 2, 3, 1).reshape(-1, inp.shape[1]).double()
    residual = (target-inp).permute(0, 2, 3, 1).reshape_as(features).double()
    mean_x, mean_y = features.mean(0), residual.mean(0)
    x, y = features-mean_x, residual-mean_y
    gram = x.T@x/len(x)
    regularizer = ridge*gram.diagonal().mean().clamp_min(1e-12)
    gram.diagonal().add_(regularizer)
    matrix = torch.linalg.solve(gram, x.T@y/len(x))
    bias = mean_y-mean_x@matrix
    block.dw.weight.zero_()
    block.dw.weight[:, 0] = 1
    block.bn1.weight.copy_((block.bn1.running_var+block.bn1.eps).sqrt())
    alpha1 = block.bn1.weight*torch.rsqrt(block.bn1.running_var+block.bn1.eps)
    block.bn1.bias.copy_(block.bn1.running_mean*alpha1)
    block.pw1.weight.zero_()
    alpha2 = block.bn2.weight*torch.rsqrt(block.bn2.running_var+block.bn2.eps)
    block.bn2.bias.copy_(1+block.bn2.running_mean*alpha2)
    gate = block.gate.sigmoid()
    block.bn3.weight.copy_((block.bn3.running_var+block.bn3.eps).sqrt()/gate)
    alpha3 = block.bn3.weight*torch.rsqrt(block.bn3.running_var+block.bn3.eps)
    block.pw2.weight.copy_(matrix.T.to(block.pw2.weight.dtype)[:, :, None, None])
    block.bn3.bias.copy_(block.bn3.running_mean*alpha3+bias.to(block.bn3.bias.dtype)/gate)
    after = block(current, previous)
    denominator = target.square().mean().clamp_min(1e-6)
    return {'initial_nmse': float((before-target).square().mean()/denominator),
            'affine_nmse': float((after-target).square().mean()/denominator),
            'fitted_matrix_max_abs': float(matrix.abs().max()),
            'fitted_bias_max_abs': float(bias.abs().max()),
            'finite_output': bool(torch.isfinite(after).all()), 'ridge': ridge}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--adaface-repo', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--images', type=int, default=256)
    p.add_argument('--ridge', type=float, default=.01)
    a = p.parse_args()
    if a.output.exists() or a.images < 16 or a.ridge <= 0:
        p.error('choose a new output,at least16 images and positive ridge')
    rank, local, world = (int(os.environ.get(k, d)) for k, d in
                          (('RANK', '0'), ('LOCAL_RANK', '0'), ('WORLD_SIZE', '1')))
    torch.cuda.set_device(local)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group('nccl')
    teacher, _ = load_checkpoint(a.checkpoint, qat_enabled=False)
    teacher.cuda().eval()
    model = UnweightedQATNet.from_model(teacher).cuda().eval()
    dataset = load_author_dataset_builder(a.adaface_repo)(str(a.data_root), 'ms1m-retinaface-t1', augment=False)
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(20261204))[:a.images].tolist()
    images = torch.stack([dataset[i][0] for i in indices]).flip(1).cuda()
    embedding, states = teacher_features(teacher, images)
    finite = torch.isfinite(embedding).all(1)
    for state in states:
        finite &= torch.isfinite(state).flatten(1).all(1)
    if int(finite.sum()) < 16:
        raise FloatingPointError('too few finite teacher training faces')
    images, embedding = images[finite], embedding[finite]
    states = [state[finite] for state in states]
    results = []
    for i in range(rank, len(model.blocks), world):
        previous = torch.zeros_like(states[i]) if i == 0 else states[i-1]
        row = fit_affine_block(model.blocks[i], states[i], previous, states[i+1], a.ridge)
        row['block'] = i
        if not row['finite_output']:
            raise FloatingPointError(f'affine block{i} is nonfinite')
        print(json.dumps(row), flush=True)
        results.append((i, cpu_state(model.blocks[i]), row))
    if world > 1:
        gathered = [None]*world if rank == 0 else None
        dist.gather_object(results, gathered, dst=0)
    else:
        gathered = [results]
    if rank == 0:
        blocks = []
        for i, state, row in sorted([item for part in gathered for item in part], key=lambda item: item[0]):
            model.blocks[i].load_state_dict(state, strict=True)
            blocks.append(row)
        output = model(images)
        finite_output = torch.isfinite(output).all(1)
        report = {'source_checkpoint': str(a.checkpoint.resolve()),
                  'source_sha256': hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                  'scope': 'training-face initialization of existing DW/PW/BN parameters; no new inference operation',
                  'training_images': len(images), 'calibration_indices': indices,
                  'blocks': blocks, 'nonfinite_outputs': int((~finite_output).sum()),
                  'mean_embedding_cosine_to_teacher': float(F.cosine_similarity(
                      output[finite_output], embedding[finite_output], dim=1).mean()) if finite_output.any() else None,
                  'skip_mode': 'current_plus_previous', 'skip_parameters': False}
        a.output.mkdir(parents=True)
        (a.output/'initialization.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        atomic_save({**model.export_metadata(), 'state_dict': cpu_state(model),
                     'unweighted_initialization': report}, a.output/'student_affine.pt')
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
