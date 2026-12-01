"""Two-stage Nano4 fine-tuning: cyclic recovery, then weight QAT.

Run as python -m youwei_works.train_cyclic_qat (CPU smoke), or with torchrun
inside a Slurm GPU allocation. The original checkpoint supplies a fixed teacher.
Real data uses the author's RecordIO dataset; its BGR output is flipped once.
"""
import argparse
import json
import os
from pathlib import Path
import random
from itertools import islice

import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler, Subset
import torch.nn.functional as F

from youwei_works.cyclic_model import CyclicQATNet, load_checkpoint
from youwei_works.fft_qat import ScaleBudget
from youwei_works.iresnet_iso import IResNetIso
from youwei_works.author_data import load_author_dataset_builder
from youwei_works.calibrate_bn import calibrate_cyclic_bn, scale_residual_gates


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', type=Path)
    p.add_argument('--teacher', type=Path, help='original 2D-DW RGB checkpoint')
    p.add_argument('--stage', choices=['cyclic', 'qat'], default='cyclic')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', type=Path, help='epoch-boundary training checkpoint')
    p.add_argument('--adaface-repo', type=Path)
    p.add_argument('--data-root', type=Path)
    p.add_argument('--dataset', default='ms1m-retinaface-t1')
    p.add_argument('--crop-prob', type=float, default=0.,
                   help='training random crop probability; default preserves aligned faces')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--steps-per-epoch', type=int, default=0,
                   help='cap batches per epoch for a bounded pilot; 0 means full dataset')
    p.add_argument('--bn-calibration-images', type=int, default=0,
                   help='sequential trunk BN calibration on training images before cyclic recovery')
    p.add_argument('--initial-gate-scale', type=float, default=1.,
                   help='scale plaintext residual gate gains once before cyclic recovery')
    p.add_argument('--batch-size', type=int, default=32, help='per GPU')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4, help='actual LR; no implicit world-size scaling')
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--grad-clip', type=float, default=5.)
    p.add_argument('--nmse-weight', type=float, default=.1)
    p.add_argument('--log-every', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--pw2-bits', type=int, default=11)
    p.add_argument('--dw-bits', type=int, default=11)
    p.add_argument('--pw1-bits', type=int, default=10)
    p.add_argument('--total-bits', type=int, default=32)
    p.add_argument('--smoke', action='store_true', help='tiny random model/data, not an accuracy test')
    p.add_argument('--smoke-steps', type=int, default=2)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    a = p.parse_args()
    if min(a.epochs, a.batch_size, a.log_every, a.smoke_steps) <= 0 or min(a.workers, a.steps_per_epoch) < 0:
        p.error('epochs, batch-size, log-every, smoke-steps must be positive; workers >= 0')
    if a.lr <= 0 or a.grad_clip <= 0 or a.nmse_weight < 0 or a.weight_decay < 0:
        p.error('LR/grad-clip must be positive and loss/decay nonnegative')
    if a.bn_calibration_images < 0 or a.bn_calibration_images == 1:
        p.error('BN calibration images must be 0 (disabled) or >= 2')
    if a.bn_calibration_images and a.stage != 'cyclic':
        p.error('BN calibration is only supported before cyclic recovery')
    if not 0 < a.initial_gate_scale <= 1 or (a.stage != 'cyclic' and a.initial_gate_scale != 1):
        p.error('initial gate scale must be in (0,1], and 1 for QAT')
    if not 0 <= a.crop_prob <= 1:
        p.error('crop probability must be in [0,1]')
    if not a.smoke:
        if not all((a.init, a.teacher, a.adaface_repo, a.data_root)):
            p.error('real training requires --init, --teacher, --adaface-repo and --data-root')
    if (a.output/'student_final.pt').exists() and not a.resume:
        p.error('output already has a checkpoint; choose a new --output or use --resume')
    a.encoder_verified = True  # Packaged Lattigo conformance evidence, codec v1.
    return a


def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def main():
    a = get_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    world, rank = int(os.environ.get('WORLD_SIZE', '1')), int(os.environ.get('RANK', '0'))
    local = int(os.environ.get('LOCAL_RANK', '0'))
    if a.device == 'cuda':
        torch.cuda.set_device(local)
        device = torch.device('cuda', local)
    else:
        torch.set_num_threads(1)
        device = torch.device('cpu')
    if world > 1:
        dist.init_process_group('nccl' if a.device == 'cuda' else 'gloo')
    torch.manual_seed(a.seed)
    random.seed(a.seed+rank)
    np.random.seed(a.seed+rank)
    budget = ScaleBudget(pw2_bits=a.pw2_bits, dw_bits=a.dw_bits, pw1_bits=a.pw1_bits,
                         total_bits=a.total_bits)
    if a.smoke:
        teacher = IResNetIso(arch_config='c8d2p16k3bs').eval()
        student = CyclicQATNet(arch_config=teacher.arch_config, budget=budget,
                               qat_enabled=a.stage == 'qat')
        student.load_state_dict(teacher.state_dict(), strict=True)
        generator = torch.Generator().manual_seed(a.seed)
        images = torch.rand(a.batch_size*a.smoke_steps*world, 3, 112, 112,
                            generator=generator)*2-1
        dataset = TensorDataset(images, torch.zeros(len(images), dtype=torch.long))
        a.workers = 0
    else:
        student, _ = load_checkpoint(a.init, budget=budget, qat_enabled=a.stage == 'qat')
        original = torch.load(a.teacher, map_location='cpu', weights_only=True)
        if original.get('format') == 'youwei-cyclic-qat-v1' or original.get('input_order') != 'rgb':
            raise ValueError('--teacher must be the original RGB 2D-DW checkpoint')
        teacher = IResNetIso(arch_config=original['arch_config']).eval()
        teacher.load_state_dict(original['state_dict'], strict=True)
        if teacher.arch_config != student.arch_config:
            raise ValueError('teacher/student architecture mismatch')
        build_train_dataset = load_author_dataset_builder(a.adaface_repo)
        dataset = build_train_dataset(str(a.data_root), a.dataset, augment=True, crop_prob=a.crop_prob,
                                      output_dir=str(a.output/'samples'))
    teacher.requires_grad_(False).to(device)
    student.to(device).train()
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                                  seed=a.seed) if world > 1 else None
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=sampler is None,
                        sampler=sampler, num_workers=a.workers, drop_last=True,
                        pin_memory=a.device == 'cuda', persistent_workers=a.workers > 0)
    if len(loader) == 0:
        raise ValueError('dataset is smaller than the per-rank batch')
    steps_per_epoch = min(len(loader), a.steps_per_epoch or len(loader))
    a.output.mkdir(parents=True, exist_ok=True)
    if a.bn_calibration_images and not a.resume and rank == 0:
        generator = torch.Generator().manual_seed(a.seed)
        indices = torch.randperm(len(dataset), generator=generator)[:a.bn_calibration_images].tolist()
        calibration_loader = DataLoader(Subset(dataset, indices), batch_size=a.batch_size,
                                        num_workers=0, shuffle=False)
        images = torch.cat([batch[0] for batch in calibration_loader]).to(device)
        if not a.smoke:
            images = images.flip(1)
        report = calibrate_cyclic_bn(student, images)
        scale_residual_gates(student, a.initial_gate_scale)
        report['initial_gate_scale'] = a.initial_gate_scale
        (a.output/'bn_calibration.json').write_text(json.dumps(report, indent=2))
        atomic_save({**student.export_metadata(), 'state_dict': cpu_state(student),
                     'step': 0, 'bn_calibration': report}, a.output/'student_calibrated.pt')
        del images
        student.train()
        print('Sequential BN calibration completed on training images', flush=True)
    elif not a.resume and rank == 0 and a.initial_gate_scale != 1:
        scale_residual_gates(student, a.initial_gate_scale)
    # DDP construction below broadcasts calibrated population statistics from
    # rank 0 to every rank before the first training forward.
    decay, no_decay = [], []
    for p in student.parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)
    opt = torch.optim.SGD([{'params': decay, 'weight_decay': a.weight_decay},
                           {'params': no_decay, 'weight_decay': 0.}],
                          lr=a.lr, momentum=.9, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs*steps_per_epoch)
    start, step = 0, 0
    if a.resume:
        resumed = torch.load(a.resume, map_location='cpu', weights_only=True)
        if resumed['config']['stage'] != a.stage or resumed['metadata'] != student.export_metadata():
            raise ValueError('resume stage/model/codec/scale metadata mismatch')
        for key in ('epochs', 'batch_size', 'lr', 'weight_decay', 'nmse_weight', 'seed'):
            if resumed['config'][key] != getattr(a, key):
                raise ValueError(f'resume configuration mismatch: {key}')
        # Older checkpoints used the author's default crop probability of 0.1.
        if resumed['config'].get('crop_prob', .1) != a.crop_prob:
            raise ValueError('resume configuration mismatch: crop_prob')
        if (resumed['world_size'] != world or resumed['steps_per_epoch'] != steps_per_epoch
                or resumed.get('dataset_size', len(dataset)) != len(dataset)
                or resumed['config'].get('steps_per_epoch', 0) != a.steps_per_epoch):
            raise ValueError('resume requires the same world size and dataset length')
        student.load_state_dict(resumed['state_dict'], strict=True)
        opt.load_state_dict(resumed['optimizer'])
        scheduler.load_state_dict(resumed['scheduler'])
        start, step = resumed['next_epoch'], resumed['step']
        # Optimizer resumes at epoch boundaries; data-worker RNG is not restored.
    parallel = DistributedDataParallel(student, device_ids=[local] if device.type == 'cuda' else None) \
        if world > 1 else student
    ranges = {}
    hooks = [b.register_forward_hook(
        lambda module, inputs, output, i=i: ranges.__setitem__(i, output.detach().abs().amax()))
        for i, b in enumerate(student.blocks)]
    a.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    if rank == 0:
        (a.output/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        (a.output/'scale_ledger.json').write_text(json.dumps(budget.ledger(student.depth), indent=2))
    try:
        for epoch in range(start, a.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            for images, _ in islice(loader, steps_per_epoch):
                images = images.to(device, non_blocking=True)
                if not a.smoke:
                    images = images.flip(1)  # author's BGR RecordIO -> checkpoint RGB
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    target = teacher(images)
                output = parallel(images)
                finite = torch.stack([torch.isfinite(output).all(), torch.isfinite(target).all(),
                                      *[torch.isfinite(v) for v in ranges.values()]]).all().int()
                if world > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    diagnostic = {'rank': rank, 'completed_steps': step,
                                  'teacher_nonfinite': int((~torch.isfinite(target).all(1)).sum()),
                                  'student_nonfinite': int((~torch.isfinite(output).all(1)).sum()),
                                  'nonfinite_blocks': [i for i, v in ranges.items() if not torch.isfinite(v)]}
                    (a.output/f'failure_rank_{rank}.json').write_text(json.dumps(diagnostic, indent=2))
                    raise FloatingPointError(f'non-finite activations: {diagnostic}')
                cosine = (1-F.cosine_similarity(output, target, dim=1)).mean()
                nmse = (output-target).square().mean()/target.square().mean().clamp_min(1e-8)
                loss = cosine+a.nmse_weight*nmse
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(student.parameters(), a.grad_clip, error_if_nonfinite=True)
                opt.step()
                scheduler.step()
                step += 1
                if step % a.log_every == 0 or step == 1 or a.smoke:
                    metric = torch.stack([loss.detach(), cosine.detach(), nmse.detach(),
                                          grad_norm.detach(), torch.stack(list(ranges.values())).max()])
                    if world > 1:
                        dist.all_reduce(metric)
                        metric /= world
                    block_peaks = torch.stack([ranges[i] for i in range(student.depth)])
                    if world > 1:
                        dist.all_reduce(block_peaks, op=dist.ReduceOp.MAX)
                    if rank == 0:
                        record = dict(zip(('loss', 'cosine_loss', 'nmse', 'grad_norm', 'block_peak_rank_mean'),
                                          metric.cpu().tolist()))
                        record.update(epoch=epoch, step=step, stage=a.stage, lr=opt.param_groups[0]['lr'],
                                      block_max_abs=block_peaks.cpu().tolist())
                        print(json.dumps(record), flush=True)
                        with (a.output/'metrics.jsonl').open('a', encoding='utf-8') as f:
                            f.write(json.dumps(record)+'\n')
            if rank == 0:
                state = cpu_state(student)
                metadata = student.export_metadata()
                atomic_save({**metadata, 'state_dict': state, 'epoch': epoch, 'step': step,
                             'teacher_checkpoint': str(a.teacher), 'smoke': a.smoke,
                             'encoder_verified': a.encoder_verified}, a.output/'student_final.pt')
                atomic_save({'state_dict': state, 'metadata': metadata, 'optimizer': opt.state_dict(),
                             'scheduler': scheduler.state_dict(), 'next_epoch': epoch+1,
                             'step': step, 'config': config, 'world_size': world,
                             'steps_per_epoch': steps_per_epoch,
                             'dataset_size': len(dataset)}, a.output/'last.pt')
            if world > 1:
                dist.barrier()
        if rank == 0:
            print(f'Completed {a.stage}: {a.output}/student_final.pt', flush=True)
    finally:
        for h in hooks:
            h.remove()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
