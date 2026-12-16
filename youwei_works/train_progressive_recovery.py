"""Progressive cyclic64 recovery on Slurm GPUs; checkpoints contain no teacher."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from youwei_works.author_data import load_author_dataset_builder
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.iresnet_iso import IResNetIso
from youwei_works.progressive_recovery import ProgressiveStudent, teacher_features, mixing_fraction
from youwei_works.evaluate_verification import BinPairs, evaluate
from youwei_works.quant_equalization import optimizer_groups, clip_coordinate_grad_norm_
from youwei_works.train_cyclic_qat import atomic_save, cpu_state
from youwei_works.identity_prototypes import load_prototypes, mapped_labels, prototype_loss, verify_label_index
from youwei_works.state_gauge import StateGaugeAdamW, gauge_teacher_states, saved_gains


def distillation_loss(output, target, layer_losses, feature_weight, embedding_weight, nmse_weight=.1):
    cosine = (1-F.cosine_similarity(output, target, dim=1)).mean()
    nmse = (output-target).square().mean()/target.square().mean().clamp_min(1e-6)
    return feature_weight*layer_losses.mean()+embedding_weight*(cosine+nmse_weight*nmse), cosine, nmse


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher', type=Path, required=True)
    p.add_argument('--stage', choices=['cyclic', 'qat'], default='cyclic')
    p.add_argument('--encoder-evidence', type=Path)
    p.add_argument('--init', type=Path)
    p.add_argument('--adaface-repo', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--dataset', default='ms1m-retinaface-t1')
    p.add_argument('--lowres-prob', type=float, default=0., help='training-only author low-resolution augmentation')
    p.add_argument('--photo-prob', type=float, default=0., help='training-only author photometric augmentation')
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--smoke-updates', type=int, default=0,
                   help='stop after this many integration updates, retaining the full planned schedule; never a recovered model')
    p.add_argument('--local-steps', type=int, default=1000)
    p.add_argument('--ramp-steps', type=int, default=4000)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--feature-weight', type=float, default=1.)
    p.add_argument('--embedding-weight', type=float, default=.1)
    p.add_argument('--nmse-weight', type=float, default=.1,
                   help='normalized raw embedding MSE inside the embedding loss; controls norm matching too')
    p.add_argument('--identity-prototypes', type=Path, help='external frozen training-only identity prototypes')
    p.add_argument('--prototype-weight', type=float, default=0.)
    p.add_argument('--prototype-margin', type=float, default=.2, help='training-only additive cosine margin')
    p.add_argument('--prototype-scale', type=float, default=32.)
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--tolerance', type=float, default=.005)
    p.add_argument('--no-early-stop', action='store_true',
                   help='run the planned updates; five-set scores remain diagnostics and checkpoint selection')
    p.add_argument('--initial-mix', type=float, default=0.,
                   help='minimum student-input fraction; 1 starts standalone student distillation immediately')
    p.add_argument('--screen-student-batches', action='store_true',
                   help='preflight the actual loss without gradients before DDP; count and skip unsafe batches')
    p.add_argument('--train-head', action='store_true',
                   help='jointly adapt existing BN/FC/features readout affines; stem and BN statistics stay fixed')
    p.add_argument('--coordinate-grad-clip', action='store_true',
                   help='measure gradient clipping in the parameter coordinates before equalization')
    p.add_argument('--skip-unsafe-gradients', action='store_true',
                   help='after completed DDP backward, count and skip batches with nonfinite gradients; no optimizer update')
    p.add_argument('--folded-masks', action='store_true', help='quantize both DW*skip masks and residual skip masks')
    p.add_argument('--unweighted-skip', action='store_true', help='remove s0/s1; fixed current+previous, then recover')
    p.add_argument('--skip-transition-steps', type=int, default=0,
                   help='training-only ramp from fixed source skip weights to direct additions')
    p.add_argument('--skip-anchor', type=Path, help='weighted checkpoint supplying fixed training-only skip anchors')
    p.add_argument('--folded-dw-bits', type=int, help='default: saved DW bits; actual folded mask scale')
    p.add_argument('--folded-skip-bits', type=int, default=17)
    p.add_argument('--rescale-proxy-bits', type=int, default=0,
                   help='optional constant-scale message rounding surrogate; not true RNS rescale')
    p.add_argument('--folded-raw-dw', action='store_true', help='fold raw DW rather than the source QAT DW')
    p.add_argument('--weighted-sum-dw', action='store_true', help='scheme 3: quantized weighted sum, then one DW')
    p.add_argument('--dyadic-skip', action='store_true',
                   help='two block-shared dyadic scalars, one DW; supported in floating recovery and QAT')
    p.add_argument('--freeze-dyadic-skips', action='store_true',
                   help='snap to current inference scalars and freeze them before constructing the optimizer')
    p.add_argument('--weighted-sum-skip-bits', type=int, default=8, help='split the skip/DW 20-bit subtotal')
    p.add_argument('--weighted-sum-warm-steps', type=int, default=1000,
                   help='anneal the temporary extra skip/DW bits to zero during training')
    p.add_argument('--weighted-sum-extra-bits', type=int, default=8,
                   help='starting extra bits for each of skip and DW, used only during warm training')
    p.add_argument('--weighted-sum-rescale-proxy', action='store_true',
                   help='message-roundtrip proxy at scheme 3 rescale positions after precision warmup')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if min(a.steps, a.batch_size, a.eval_every, a.ramp_steps) < 1 or min(a.local_steps, a.workers) < 0:
        p.error('invalid steps, batch size, ramp, evaluation interval or workers')
    if a.steps <= a.local_steps+a.ramp_steps:
        p.error('include a pure-student phase after local training and mixing ramp')
    if a.smoke_updates < 0 or a.smoke_updates >= a.steps:
        p.error('smoke updates must be zero or smaller than planned steps')
    if a.lr <= 0 or a.feature_weight <= 0 or a.embedding_weight < 0 or a.nmse_weight < 0 or a.tolerance < 0:
        p.error('invalid learning rate, loss weights or tolerance')
    if not 0 <= a.initial_mix <= 1:
        p.error('initial mixing fraction must be in [0,1]')
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (a.lowres_prob, a.photo_prob)):
        p.error('training augmentation probabilities must be finite and in [0,1]')
    if (not math.isfinite(a.prototype_weight) or a.prototype_weight < 0
            or not math.isfinite(a.prototype_margin) or not 0 <= a.prototype_margin < 1
            or not math.isfinite(a.prototype_scale) or a.prototype_scale <= 0):
        p.error('invalid prototype loss weight, margin or scale')
    if (a.identity_prototypes is not None) != (a.prototype_weight > 0):
        p.error('prototype supervision requires both a prototype file and a positive loss weight')
    if a.skip_unsafe_gradients and not a.coordinate_grad_clip:
        p.error('unsafe-gradient skipping requires coordinate gradient clipping')
    if a.stage == 'qat' and a.encoder_evidence is None:
        p.error('QAT requires --encoder-evidence from verify_encoder')
    if a.folded_masks and a.stage != 'qat':
        p.error('folded masks require the QAT stage')
    if a.folded_masks and a.unweighted_skip:
        p.error('unweighted skips do not use folded skip masks')
    if a.weighted_sum_dw:
        if a.stage != 'qat' or a.folded_masks or a.unweighted_skip:
            p.error('weighted-sum DW requires --stage qat and its own weighted skip mode')
        if not (0 <= a.weighted_sum_warm_steps < a.steps
                and 0 <= a.weighted_sum_extra_bits <= 16 and 0 < a.weighted_sum_skip_bits < 20):
            p.error('include updates at the final weighted-sum scales and keep legal bit allocations')
    if a.dyadic_skip:
        if a.weighted_sum_dw or a.folded_masks or a.unweighted_skip:
            p.error('block-dyadic skips require their own skip mode')
        if not (0 <= a.weighted_sum_warm_steps < a.steps
                and 0 <= a.weighted_sum_extra_bits <= 16 and 0 < a.weighted_sum_skip_bits < 20):
            p.error('invalid block-dyadic skip/DW allocation or warmup')
    if a.freeze_dyadic_skips and not a.dyadic_skip:
        p.error('freezing dyadic scalars requires --dyadic-skip')
    if a.skip_transition_steps < 0 or (a.skip_transition_steps and
                                     (a.stage != 'cyclic' or a.skip_transition_steps >= a.steps)):
        p.error('skip transition requires floating recovery followed by a pure direct-skip phase')
    if a.output.exists():
        p.error('choose a new output directory')
    return a


def main():
    a = arguments()
    run_steps = a.smoke_updates or a.steps
    serial_weighted_sum = a.weighted_sum_dw or a.dyadic_skip
    local, rank, world = (int(os.environ.get(k, v)) for k, v in
                          (('LOCAL_RANK', '0'), ('RANK', '0'), ('WORLD_SIZE', '1')))
    torch.cuda.set_device(local)
    torch.set_num_threads(1)
    device = torch.device('cuda', local)
    if world > 1:
        dist.init_process_group('nccl')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed)
    np.random.seed(a.seed+rank)
    random.seed(a.seed+rank)
    source = torch.load(a.teacher, map_location='cpu', weights_only=True)
    folded_teacher = (serial_weighted_sum and source.get('format') == 'youwei-cyclic-folded-qat-v1'
                      and source.get('qat_enabled') is True)
    if source.get('input_order') != 'rgb' or (source.get('qat_enabled', False) and not folded_teacher):
        raise ValueError('teacher must be floating-point RGB, or a folded QAT teacher for weighted-sum DW')
    if source.get('format', '').startswith('youwei-cyclic-'):
        teacher, _ = load_checkpoint(a.teacher, qat_enabled=folded_teacher)
        teacher.to(device).eval()
    else:
        # A spatial floating teacher can supervise QAT directly: the wrapper
        # pads its targets for the loss while keeping the student's 64 sites live.
        teacher = IResNetIso(arch_config=source['arch_config']).to(device).eval()
        teacher.load_state_dict(source['state_dict'], strict=True)
    teacher.requires_grad_(False)
    student, init_payload = load_checkpoint(a.init or a.teacher, qat_enabled=a.stage == 'qat')
    if a.unweighted_skip:
        from youwei_works.unweighted_skip import UnweightedQATNet
        if not isinstance(student, UnweightedQATNet):
            student = UnweightedQATNet.from_model(student)
    if a.folded_masks and student.export_metadata().get('skip_parameters') is False:
        raise ValueError('cannot enable folded weighted masks on an unweighted model')
    if a.folded_masks:
        from youwei_works.folded_qat import FoldedPolicy, FoldedQATNet
        student = FoldedQATNet.from_model(student, FoldedPolicy(
            dw_bits=student.budget.dw_bits if a.folded_dw_bits is None else a.folded_dw_bits,
            skip_bits=a.folded_skip_bits, source_quantized=not a.folded_raw_dw,
            rescale_proxy_bits=a.rescale_proxy_bits))
        if student.export_metadata()['folded_linear_scale_product'] != 2**student.budget.total_bits:
            raise ValueError('folded mask scale product differs from the requested total budget')
    if a.weighted_sum_dw:
        from youwei_works.weighted_sum_qat import WeightedSumPolicy, WeightedSumQATNet
        student = WeightedSumQATNet.from_model(student, WeightedSumPolicy(
            skip_bits=a.weighted_sum_skip_bits, rescale_proxy=a.weighted_sum_rescale_proxy))
    if a.dyadic_skip:
        from youwei_works.dyadic_skip import DyadicSkipQATNet
        from youwei_works.weighted_sum_qat import WeightedSumPolicy
        student = DyadicSkipQATNet.from_model(student, WeightedSumPolicy(
            skip_bits=a.weighted_sum_skip_bits, rescale_proxy=a.weighted_sum_rescale_proxy))
    if student.arch_config != teacher.arch_config:
        raise ValueError('teacher/student architecture mismatch')
    encoder_evidence = None
    if a.stage == 'qat':
        encoder_evidence = json.loads(a.encoder_evidence.read_text())
        codec_hash = hashlib.sha256((Path(__file__).parent/'fft_qat.py').read_bytes()).hexdigest()
        if (not encoder_evidence.get('passed') or encoder_evidence.get('coefficient_mismatches') != 0
                or encoder_evidence.get('codec_name') != student.export_metadata()['codec']
                or encoder_evidence.get('codec_source_sha256') != codec_hash):
            raise ValueError('encoder evidence does not match this codec implementation')
        if serial_weighted_sum:
            policy = student.weighted_sum_policy
            required_scales = {policy.skip_bits, policy.dw_bits, 6, 2}
            if not required_scales.issubset(encoder_evidence.get('tested_scale_bits', ())):
                raise ValueError(f'encoder evidence must cover the deployed scale bits {sorted(required_scales)}')
        if student.export_metadata().get('encoding_policy') is not None:
            policy = student.encoding_policy
            required_scales = {policy.skip_bits, policy.dw_bits, policy.pw1_bits, policy.pw2_bits, policy.bias_bits}
            if policy.folded_dw:
                required_scales.add(policy.skip_bits+policy.dw_bits)
            if not required_scales.issubset(encoder_evidence.get('tested_scale_bits', ())):
                raise ValueError(f'encoder evidence must cover all encoded-skip/bias scales {sorted(required_scales)}')
    student.to(device).train()
    state_gains = saved_gains(student, init_payload)
    if state_gains is not None and not a.coordinate_grad_clip:
        raise ValueError('channel-state gauge training requires coordinate gradient clipping')
    prototypes, class_map, prototype_metadata = None, None, None
    if a.identity_prototypes is not None:
        prototypes, class_map, prototype_metadata = load_prototypes(
            a.identity_prototypes, hashlib.sha256(a.teacher.read_bytes()).hexdigest(), device)
        if prototypes.shape[1] != student.fc.out_features:
            raise ValueError('prototype embedding dimension differs from the student')
    if a.freeze_dyadic_skips:
        student.freeze_skip_scalars()
    skip_anchors = None
    if a.skip_transition_steps:
        anchor_path = a.skip_anchor or a.init or a.teacher
        anchor = torch.load(anchor_path, map_location='cpu', weights_only=True)
        if state_gains is not None:
            anchor_gains = saved_gains(student, anchor)
            if anchor_gains is None or not torch.equal(anchor_gains, state_gains):
                raise ValueError('skip anchors must use the same channel-state gauge as the student')
        skip_anchors = [(anchor['state_dict'][f'blocks.{i}.s0'], anchor['state_dict'][f'blocks.{i}.s1'])
                        for i in range(len(student.blocks))]
    recovery = ProgressiveStudent(student, allow_qat=a.stage == 'qat', train_head=a.train_head,
                                  skip_anchors=skip_anchors, feature_state_gains=state_gains).to(device).train()
    parallel = DistributedDataParallel(recovery, device_ids=[local]) if world > 1 else recovery
    builder = load_author_dataset_builder(a.adaface_repo)
    dataset = builder(str(a.data_root), a.dataset, augment=True, crop_prob=0.,
                      lowres_prob=a.lowres_prob, photo_prob=a.photo_prob,
                      output_dir=str(a.output/'samples'))
    if prototypes is not None:
        verify_label_index(prototype_metadata, a.data_root/a.dataset/'record_index_cache.npz')
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=a.seed)
    loader = DataLoader(dataset, batch_size=a.batch_size, sampler=sampler, num_workers=a.workers,
                        drop_last=True, pin_memory=True, persistent_workers=a.workers > 0)
    # Parameter coordinates remain rescaled even with DW/PW fake quantization
    # disabled during structural recovery.
    equalization = init_payload.get('equalization')
    optimizer = (StateGaugeAdamW(student, a.lr, equalization, state_gains) if state_gains is not None
                 else torch.optim.AdamW(optimizer_groups(student, a.lr, equalization), lr=a.lr))
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config['coordinate_scaled_optimizer'] = equalization is not None
    config['channel_state_gauge_optimizer'] = state_gains is not None
    reference = json.loads(a.reference.read_text())
    names = list(reference['results'])
    validation = {}
    if rank == 0:
        a.output.mkdir(parents=True, exist_ok=False)
        (a.output/'config.json').write_text(json.dumps(config, indent=2))
        for name in names:
            path = a.validation/f'{name}.bin'
            if hashlib.sha256(path.read_bytes()).hexdigest() != reference['results'][name]['data_sha256']:
                raise ValueError(f'validation source mismatch: {name}')
            validation[name] = BinPairs(path)
    if world > 1:
        dist.barrier()
    step, epoch, skipped_teacher, skipped_student = 0, 0, 0, 0
    skipped_gradients = 0
    best_score, previous_mix = -math.inf, a.initial_mix
    previous_skip_mix = 0. if a.skip_transition_steps else 1.
    skip_transition_holds = 0
    completed = False

    def save_model(path, evaluation=None):
        atomic_save({**student.export_metadata(), 'state_dict': cpu_state(student),
                     'step': step, 'training_method': f'progressive-{a.stage}-block-distillation',
                     'encoder_verified': encoder_evidence is not None,
                     'encoder_evidence': encoder_evidence,
                     'equalization': equalization,
                     'prototype_supervision': prototype_metadata,
                     'state_equalization': init_payload.get('state_equalization'),
                     'teacher_checkpoint': str(a.teacher), 'teacher_input_fraction_at_training': 1-previous_mix,
                     'skip_transition_at_training': previous_skip_mix,
                     'pure_student_evaluation': evaluation, 'config': config}, path)

    try:
        while step < run_steps and not completed:
            sampler.set_epoch(epoch)
            for images, labels in loader:
                extra_bits = 0
                if serial_weighted_sum:
                    warm_steps = a.weighted_sum_warm_steps
                    if warm_steps and step < warm_steps:
                        extra_bits = math.ceil(a.weighted_sum_extra_bits*(warm_steps-step)/warm_steps)
                    student.set_training_extra_bits(extra_bits)
                images = images.to(device, non_blocking=True).flip(1)
                prototype_targets, prototype_count = None, 0
                if prototypes is not None:
                    prototype_targets = mapped_labels(labels.to(device, non_blocking=True), class_map)
                    known_count = (prototype_targets >= 0).sum()
                    if world > 1:
                        dist.all_reduce(known_count)
                    prototype_count = int(known_count)
                target, states = teacher_features(teacher, images)
                states = gauge_teacher_states(states, state_gains)
                teacher_ok = torch.stack([torch.isfinite(target).all(),
                                          *[torch.isfinite(value).all() for value in states]]).all().int()
                if world > 1:
                    dist.all_reduce(teacher_ok, op=dist.ReduceOp.MIN)
                if not teacher_ok.item():
                    # All ranks skip the same batch before entering DDP. Targets
                    # are never repaired or used as supervision when invalid.
                    skipped_teacher += 1
                    if rank == 0:
                        print(json.dumps({'skipped_nonfinite_teacher_batch': skipped_teacher,
                                          'completed_steps': step}), flush=True)
                    if skipped_teacher > 100:
                        raise FloatingPointError('too many non-finite teacher batches')
                    continue
                intended = max(a.initial_mix, mixing_fraction(step, a.local_steps, a.ramp_steps))
                mix = min(intended, previous_mix+1/max(1, a.ramp_steps))
                skip_mix = (min((step+1)/a.skip_transition_steps, 1.,
                                previous_skip_mix+1/a.skip_transition_steps) if a.skip_transition_steps else 1.)
                if a.screen_student_batches:
                    with torch.no_grad():
                        probe_output, probe_layers, probe_peaks = recovery(images, states, mix, skip_mix)
                        probe_loss = distillation_loss(probe_output, target, probe_layers,
                                                       a.feature_weight, a.embedding_weight, a.nmse_weight)[0]
                        if prototypes is not None:
                            probe_loss += a.prototype_weight*prototype_loss(
                                probe_output, prototype_targets, prototypes, a.prototype_margin,
                                a.prototype_scale, prototype_count, world)
                        probe_ok = (torch.isfinite(probe_loss) & torch.isfinite(probe_peaks).all()).int()
                    if world > 1:
                        dist.all_reduce(probe_ok, op=dist.ReduceOp.MIN)
                    if not probe_ok.item() and skip_mix > previous_skip_mix:
                        skip_mix = previous_skip_mix
                        with torch.no_grad():
                            probe_output, probe_layers, probe_peaks = recovery(images, states, mix, skip_mix)
                            probe_loss = distillation_loss(probe_output, target, probe_layers,
                                                           a.feature_weight, a.embedding_weight, a.nmse_weight)[0]
                            if prototypes is not None:
                                probe_loss += a.prototype_weight*prototype_loss(
                                    probe_output, prototype_targets, prototypes, a.prototype_margin,
                                    a.prototype_scale, prototype_count, world)
                            probe_ok = (torch.isfinite(probe_loss) & torch.isfinite(probe_peaks).all()).int()
                        if world > 1:
                            dist.all_reduce(probe_ok, op=dist.ReduceOp.MIN)
                        skip_transition_holds += 1
                    if not probe_ok.item():
                        # No DDP forward/backward has started and BN statistics
                        # are fixed. Do not repair invalid outputs or use their gradients.
                        skipped_student += 1
                        if rank == 0:
                            print(json.dumps({'skipped_unsafe_student_batch': skipped_student,
                                              'completed_steps': step}), flush=True)
                        if skipped_student > 100:
                            raise FloatingPointError('too many unsafe student batches')
                        continue
                optimizer.zero_grad(set_to_none=True)
                output, layer_losses, peaks = parallel(images, states, mix, skip_mix)
                loss, cosine, nmse = distillation_loss(output, target, layer_losses,
                                                      a.feature_weight, a.embedding_weight, a.nmse_weight)
                classification = output.new_zeros(())
                if prototypes is not None:
                    classification = prototype_loss(output, prototype_targets, prototypes,
                                                    a.prototype_margin, a.prototype_scale,
                                                    prototype_count, world)
                    loss = loss+a.prototype_weight*classification
                finite = torch.stack([torch.isfinite(loss), torch.isfinite(peaks).all()]).all().int()
                if world > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    # DDP backward must finish before another forward. A zero
                    # backward through non-finite outputs is unsafe: stop with
                    # an explicit diagnostic rather than corrupt optimizer state.
                    raise FloatingPointError(f'non-finite student at step {step}, mix={mix}')
                loss.backward()
                grad = (optimizer.clip_coordinate_grad_norm_(error_if_nonfinite=not a.skip_unsafe_gradients)
                        if state_gains is not None else
                        clip_coordinate_grad_norm_(optimizer.param_groups,
                                                    error_if_nonfinite=not a.skip_unsafe_gradients)
                        if a.coordinate_grad_clip else
                        torch.nn.utils.clip_grad_norm_(recovery.parameters(), 5., error_if_nonfinite=True))
                if a.skip_unsafe_gradients:
                    gradient_ok = torch.isfinite(grad).int()
                    if world > 1:
                        dist.all_reduce(gradient_ok, op=dist.ReduceOp.MIN)
                    if not gradient_ok.item():
                        # DDP backward has completed. Clear every rank's gradients;
                        # parameters, AdamW moments and schedule stay at the last
                        # successful update. Never replace invalid gradient entries.
                        optimizer.zero_grad(set_to_none=True)
                        skipped_gradients += 1
                        if rank == 0:
                            print(json.dumps({'skipped_nonfinite_gradient_batch': skipped_gradients,
                                              'completed_steps': step, 'mix': mix}), flush=True)
                        if skipped_gradients > 100:
                            raise FloatingPointError('too many non-finite gradient batches')
                        continue
                warmup = min(1., (step+1)/100)
                decay = .1+.9*.5*(1+math.cos(math.pi*step/a.steps))
                for group in optimizer.param_groups:
                    group['lr'] = a.lr*warmup*decay*group['lr_multiplier']
                optimizer.step()
                step += 1
                previous_mix = mix
                previous_skip_mix = skip_mix
                if step == 1 or step % 50 == 0:
                    names_metrics = ('loss', 'feature_loss', 'cosine_loss', 'nmse', 'grad_norm', 'peak')
                    values_metrics = [loss.detach(), layer_losses.mean().detach(), cosine.detach(),
                                      nmse.detach(), grad.detach(), peaks.max()]
                    if prototypes is not None:
                        names_metrics += ('prototype_loss', 'prototype_known_fraction')
                        values_metrics += [classification.detach(), (prototype_targets >= 0).float().mean()]
                    metrics = torch.cat([torch.stack(values_metrics), layer_losses.detach()])
                    if world > 1:
                        dist.all_reduce(metrics)
                        metrics /= world
                    if rank == 0:
                        row = dict(zip(names_metrics, metrics[:len(names_metrics)].cpu().tolist()))
                        row.update(step=step, mix=mix, lr=optimizer.param_groups[0]['lr'])
                        row.update(skip_transition=skip_mix, skip_transition_holds=skip_transition_holds)
                        row['block_relative_error'] = metrics[len(names_metrics):].cpu().tolist()
                        if serial_weighted_sum:
                            row['training_extra_skip_dw_bits'] = extra_bits
                        print(json.dumps(row), flush=True)
                        with (a.output/'metrics.jsonl').open('a') as stream:
                            stream.write(json.dumps(row)+'\n')
                if step % a.eval_every == 0 or step == run_steps:
                    if world > 1:
                        dist.barrier()
                    achieved = torch.tensor(0, device=device)
                    if rank == 0:
                        # Always evaluate the standalone cyclic forward, never
                        # the training wrapper or teacher-forced activations.
                        student.eval()
                        results = {name: evaluate(student, data, device=device, batch_size=128,
                                                   workers=4, flip=True)
                                   for name, data in validation.items()}
                        valid = all(row['valid'] for row in results.values())
                        score = min(results[name]['accuracy']-reference['results'][name]['accuracy']
                                    for name in names) if valid else -math.inf
                        evaluation = {'step': step, 'mix_at_training': mix,
                                      'skip_transition_at_training': previous_skip_mix,
                                      'pure_cyclic_forward': True, 'results': results,
                                      'qat_enabled': student.qat_enabled,
                                      'worst_accuracy_gap': score if valid else None,
                                      'skipped_teacher_batches': skipped_teacher,
                                      'skipped_student_batches': skipped_student,
                                      'skipped_gradient_batches': skipped_gradients}
                        (a.output/f'verification_step_{step}.json').write_text(
                            json.dumps(evaluation, indent=2, allow_nan=False))
                        save_model(a.output/f'student_step_{step}.pt', evaluation)
                        save_model(a.output/'student_final.pt', evaluation)
                        if valid and score > best_score:
                            best_score = score
                            save_model(a.output/'student_best.pt', evaluation)
                        atomic_save({'state_dict': cpu_state(student), 'optimizer': optimizer.state_dict(),
                                     'step': step, 'config': config, 'best_score': best_score,
                                     'mix': mix, 'skipped_teacher_batches': skipped_teacher,
                                     'skip_transition': previous_skip_mix,
                                     'skipped_student_batches': skipped_student,
                                     'skipped_gradient_batches': skipped_gradients}, a.output/'last.pt')
                        final_schedule = (not serial_weighted_sum
                                          or (step > a.weighted_sum_warm_steps and previous_mix == 1))
                        achieved.fill_(not a.smoke_updates and not a.no_early_stop and final_schedule
                                       and valid and score >= -a.tolerance)
                        print(json.dumps({'verification_step': step, 'mix': mix,
                                          'accuracy': {name: row['accuracy'] for name, row in results.items()},
                                          'worst_gap': score if valid else None,
                                          'target_achieved': bool(achieved.item())}), flush=True)
                        student.train()
                    if world > 1:
                        dist.broadcast(achieved, src=0)
                    completed = bool(achieved.item())
                if completed or step >= run_steps:
                    break
            epoch += 1
        if rank == 0:
            (a.output/'status.json').write_text(json.dumps(
                {'target_achieved': completed, 'steps': step, 'smoke_only': bool(a.smoke_updates),
                 'planned_steps': a.steps, 'skipped_teacher_batches': skipped_teacher,
                 'skip_transition': previous_skip_mix, 'skip_transition_holds': skip_transition_holds,
                 'skipped_student_batches': skipped_student,
                 'skipped_gradient_batches': skipped_gradients,
                 'best_worst_accuracy_gap': best_score if math.isfinite(best_score) else None}, indent=2))
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
