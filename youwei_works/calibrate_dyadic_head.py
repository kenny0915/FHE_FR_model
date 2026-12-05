"""Training-data-only teacher alignment, folded into the existing linear FC.

Only the affine math is reused from controlled_degree2; its IJB-C-based main
is never called. Here fitting and ridge selection use disjoint MS1M images.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from controlled_degree2.calibrate_linear_head import fit_alignment, fold_alignment, source_split
from youwei_works.author_data import load_author_dataset_builder
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.dyadic_skip import DyadicSkipQATNet
from youwei_works.iresnet_iso import IResNetIso
from youwei_works.train_cyclic_qat import atomic_save, cpu_state


def load_alignment_teacher(path):
    """Keep the original spatial teacher spatial; preserve saved cyclic QAT."""
    source = torch.load(path, map_location='cpu', weights_only=True)
    if source.get('input_order') != 'rgb':
        raise ValueError('alignment teacher must use RGB inputs')
    if source.get('format', '').startswith('youwei-cyclic-'):
        return load_checkpoint(path)
    if source.get('qat_enabled', False):
        raise ValueError('a spatial alignment teacher must be floating point')
    model = IResNetIso(arch_config=source['arch_config'])
    model.load_state_dict(source['state_dict'], strict=True)
    return model, source


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--teacher', type=Path, required=True)
    p.add_argument('--adaface-repo', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fit-images', type=int, default=32768)
    p.add_argument('--holdout-images', type=int, default=8192)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=83)
    p.add_argument('--skip-if-target', type=Path)
    a = p.parse_args()
    source_sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    if a.skip_if_target is not None:
        target = json.loads(a.skip_if_target.read_text())
        if target.get('checkpoint_sha256') != source_sha:
            raise ValueError('source target report refers to a different checkpoint')
        if target.get('target_achieved') and target.get('require_qat'):
            print('Source already passes the agreed QAT target; no head calibration needed.', flush=True)
            return
    if a.output.exists():
        p.error('choose a new output directory')
    rank, local, world = (int(os.environ.get(k, d)) for k, d in
                          (('RANK', '0'), ('LOCAL_RANK', '0'), ('WORLD_SIZE', '1')))
    torch.cuda.set_device(local)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group('gloo')
    if rank == 0:
        a.output.mkdir(parents=True)
    if world > 1:
        dist.barrier()
    model, source = load_checkpoint(a.checkpoint)
    teacher, teacher_source = load_alignment_teacher(a.teacher)
    if not isinstance(model, DyadicSkipQATNet) or not model.qat_enabled:
        raise ValueError('use a dyadic QAT student')
    if model.arch_config != teacher.arch_config:
        raise ValueError('alignment teacher/student architecture mismatch')
    model.cuda().eval().requires_grad_(False)
    teacher.cuda().eval().requires_grad_(False)
    dataset = load_author_dataset_builder(a.adaface_repo)(str(a.data_root), 'ms1m-retinaface-t1', augment=False)
    fit_ids, holdout_ids = source_split(len(dataset), a.fit_images, a.holdout_images, a.seed)
    if rank == 0:
        np.savez(a.output/'split.npz', fit_source_indices=fit_ids, holdout_source_indices=holdout_ids)
    for name, ids in [('fit', fit_ids), ('holdout', holdout_ids)]:
        local_ids = ids[len(ids)*rank//world:len(ids)*(rank+1)//world]
        loader = DataLoader(Subset(dataset, local_ids.tolist()), batch_size=a.batch_size,
                            num_workers=a.workers, pin_memory=True, shuffle=False)
        xs, ys, kept_ids = [], [], []
        position, invalid = 0, 0
        for batch in loader:
            images = batch[0].cuda(non_blocking=True).flip(1)
            x = torch.stack((model(images), model(images.flip(3))), 1)
            y = torch.stack((teacher(images), teacher(images.flip(3))), 1)
            valid = (torch.isfinite(x).flatten(1).all(1) & torch.isfinite(y).flatten(1).all(1)
                     & (x.double().norm(dim=2) > 1e-12).all(1) & (y.double().norm(dim=2) > 1e-12).all(1))
            xs.append(x[valid].reshape(-1, x.shape[-1]).cpu())
            ys.append(y[valid].reshape(-1, y.shape[-1]).cpu())
            kept_ids.extend(local_ids[position:position+len(images)][valid.cpu().numpy()].tolist())
            position += len(images)
            invalid += int((~valid).sum())
        atomic_save({'source': torch.cat(xs), 'teacher': torch.cat(ys),
                     'source_indices': kept_ids, 'invalid_sources': invalid},
                    a.output/f'{name}_rank_{rank}.pt')
        print(json.dumps({'rank': rank, 'split': name, 'images': position, 'invalid_sources': invalid}), flush=True)
    if world > 1:
        dist.barrier()
    if rank == 0:
        cache = {}
        for name in ('fit', 'holdout'):
            parts = [torch.load(a.output/f'{name}_rank_{r}.pt', map_location='cpu', weights_only=True)
                     for r in range(world)]
            cache[name] = {'source': torch.cat([v['source'] for v in parts]).double().cuda(),
                           'teacher': torch.cat([v['teacher'] for v in parts]).double().cuda(),
                           'ids': [i for v in parts for i in v['source_indices']],
                           'invalid': sum(v['invalid_sources'] for v in parts)}
        x, y = cache['fit']['source'], cache['fit']['teacher']
        vx, vy = cache['holdout']['source'], cache['holdout']['teacher']
        if len(x) < 4*x.shape[1] or len(vx) < 1024:
            raise ValueError('too few valid source-disjoint training faces')
        baseline = float((1-F.cosine_similarity(vx, vy)).mean())
        best_loss, best = baseline, None
        candidates = [{'ridge': None, 'holdout_cosine_loss': baseline, 'identity': True}]
        for ridge in (1e-4, 1e-3, .01, .1, 1., 10., 100.):
            matrix, bias = fit_alignment(x, y, ridge)
            loss = float((1-F.cosine_similarity(vx@matrix.T+bias, vy)).mean())
            candidates.append({'ridge': ridge, 'holdout_cosine_loss': loss, 'identity': False})
            if loss < best_loss:
                best_loss, best = loss, (ridge, matrix, bias)
        report = {'source_checkpoint': str(a.checkpoint.resolve()), 'source_sha256': source_sha,
                  'teacher_checkpoint': str(a.teacher.resolve()),
                  'teacher_sha256': hashlib.sha256(a.teacher.read_bytes()).hexdigest(),
                  'teacher_format': teacher_source.get('format'),
                  'teacher_qat_enabled': teacher_source.get('qat_enabled', False),
                  'fit_dataset': 'MS1M-retinaface-t1 training images only',
                  'uses_ijbc_images_or_pair_labels': False, 'fit_images': len(cache['fit']['ids']),
                  'holdout_images': len(cache['holdout']['ids']),
                  'invalid_fit_sources': cache['fit']['invalid'], 'invalid_holdout_sources': cache['holdout']['invalid'],
                  'seed': a.seed, 'original_and_flip_views': True, 'candidates': candidates,
                  'identity_holdout_cosine_loss': baseline, 'selected_holdout_cosine_loss': best_loss,
                  'selected_ridge': None if best is None else best[0], 'improved': best is not None,
                  'additional_inference_operations': 0, 'weight_scale_budget': source['weighted_scale_budget']}
        if best is not None:
            check_ids = cache['holdout']['ids'][:16]
            images = torch.stack([dataset[i][0] for i in check_ids]).flip(1).cuda()
            before = torch.stack((model(images), model(images.flip(3))), 1).flatten(0, 1).double()
            fold_alignment(model, best[1], best[2])
            actual = torch.stack((model(images), model(images.flip(3))), 1).flatten(0, 1).double()
            expected = before@best[1].T+best[2]
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
            report['fold_max_abs_difference'] = float((actual-expected).abs().max())
            state = cpu_state(model)
            changed = [n for n, v in state.items() if not torch.equal(v, source['state_dict'][n])]
            if not changed or not set(changed) <= {'fc.weight', 'fc.bias'}:
                raise RuntimeError(f'unexpected state changes: {changed}')
            report['changed_state_keys'] = changed
            atomic_save({'matrix': best[1].cpu(), 'bias': best[2].cpu()}, a.output/'alignment.pt')
            atomic_save({**source, **model.export_metadata(), 'state_dict': state,
                         'head_alignment': report, 'head_alignment_additional_sgd_steps': 0},
                        a.output/'student_aligned.pt')
        (a.output/'head_alignment.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(report), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
