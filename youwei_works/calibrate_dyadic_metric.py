"""Fit a regularized angular metric from MS1M labels, using training caches.

No IJB-C faces or labels are used. The selected linear map is folded into the
existing FC; every trunk weight, mask, scalar and BN buffer stays unchanged.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from controlled_degree2.calibrate_linear_head import fold_alignment
from youwei_works.author_data import load_author_dataset_builder
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.dyadic_skip import DyadicSkipQATNet
from youwei_works.train_cyclic_qat import atomic_save, cpu_state


def within_class_covariance(features, labels):
    if features.ndim != 2 or labels.shape != features.shape[:1] or not torch.isfinite(features).all():
        raise ValueError('finite features and one label per source required')
    x = features.double()
    _, inverse, counts = torch.unique(labels, return_inverse=True, return_counts=True)
    dof = len(x)-len(counts)
    if dof <= 0:
        raise ValueError('repeated identities required for within-class covariance')
    means = torch.zeros(len(counts), x.shape[1], device=x.device, dtype=x.dtype)
    means.index_add_(0, inverse, x)
    means /= counts[:, None]
    residual = x-means[inverse]
    return residual.T@residual/dof


def whitening_transform(covariance, strength):
    if not 0 <= strength <= .8 or covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError('square covariance and strength in [0,.8] required')
    c = covariance.double()
    if not torch.isfinite(c).all() or not torch.allclose(c, c.T, atol=1e-10, rtol=1e-8):
        raise ValueError('finite symmetric covariance required')
    scale = c.diagonal().mean()
    if scale <= 0:
        raise ValueError('nonzero within-class variance required')
    eigenvalues, vectors = torch.linalg.eigh(c/scale)
    if eigenvalues.min() < -1e-7:
        raise ValueError('covariance must be positive semidefinite')
    gains = ((1-strength)+strength*eigenvalues.clamp_min(0)).rsqrt()
    gains /= gains.square().mean().sqrt()
    return (vectors*gains)@vectors.T


def verification_pairs(labels, negative_count, seed):
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(np.unique(labels)) < 2 or negative_count < 1:
        raise ValueError('at least two identities and positive negative count required')
    order = np.argsort(labels, kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(labels[order]))+1)
    positives = []
    for indices in groups:
        if len(indices) > 1:
            i, j = np.triu_indices(len(indices), k=1)
            positives.append(np.stack((indices[i], indices[j]), 1))
    positive = np.concatenate(positives) if positives else np.empty((0, 2), dtype=np.int64)
    rng = np.random.default_rng(seed)
    negatives, remaining = [], negative_count
    while remaining:
        pairs = rng.integers(len(labels), size=(remaining+1024, 2), dtype=np.int64)
        pairs = pairs[labels[pairs[:, 0]] != labels[pairs[:, 1]]][:remaining]
        negatives.append(pairs)
        remaining -= len(pairs)
    return positive, np.concatenate(negatives)


def strict_point(positive_scores, negative_scores, far=1e-4):
    if not 0 <= far < 1 or not len(positive_scores) or not len(negative_scores):
        raise ValueError('nonempty genuine/impostor scores and FAR in [0,1) required')
    if not torch.isfinite(positive_scores).all() or not torch.isfinite(negative_scores).all():
        raise ValueError('finite verification scores required')
    allowed = math.floor(far*len(negative_scores))
    threshold = torch.kthvalue(negative_scores, len(negative_scores)-allowed).values
    return {'tar_percent': float((positive_scores > threshold).double().mean()*100),
            'actual_far': float((negative_scores > threshold).double().mean()),
            'threshold': float(threshold), 'genuine_pairs': len(positive_scores),
            'sampled_impostor_pairs': len(negative_scores)}


def pair_scores(features, pairs, chunk=32768):
    scores = []
    for section in pairs.split(chunk):
        scores.append((features[section[:, 0]]*features[section[:, 1]]).sum(1))
    return torch.cat(scores)


def cached_sources(root, split):
    parts = [torch.load(p, map_location='cpu', weights_only=True)
             for p in sorted(root.glob(f'{split}_rank_*.pt'))]
    if not parts:
        raise ValueError(f'missing training cache: {split}')
    ids = np.asarray([i for part in parts for i in part['source_indices']], dtype=np.int64)
    views = torch.cat([part['source'] for part in parts])
    if len(views) != 2*len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError('cache must contain two views per unique source')
    fused = views.reshape(len(ids), 2, -1).sum(1)
    if not torch.isfinite(fused).all() or (fused.double().norm(dim=1) <= 1e-12).any():
        raise ValueError('invalid fused training cache')
    return F.normalize(fused.double(), dim=1), ids


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--alignment-cache', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--adaface-repo', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--negative-pairs', type=int, default=10000000)
    p.add_argument('--minimum-positive-pairs', type=int, default=2048)
    p.add_argument('--seed', type=int, default=87)
    p.add_argument('--skip-if-target', type=Path)
    a = p.parse_args()
    digest = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    if a.skip_if_target:
        target = json.loads(a.skip_if_target.read_text())
        if target.get('checkpoint_sha256') != digest:
            raise ValueError('target report belongs to another checkpoint')
        if target.get('target_achieved') and target.get('require_qat'):
            print('Source already meets the target; no metric fit needed.')
            return
    if a.output.exists():
        p.error('choose a new output directory')
    alignment = json.loads((a.alignment_cache/'head_alignment.json').read_text())
    if alignment['source_sha256'] != digest or alignment['uses_ijbc_images_or_pair_labels'] is not False:
        raise ValueError('source-matched MS1M-only embedding caches required')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, source = load_checkpoint(a.checkpoint)
    if not isinstance(model, DyadicSkipQATNet) or not model.qat_enabled:
        raise ValueError('saved dyadic QAT checkpoint required')
    fit, fit_ids = cached_sources(a.alignment_cache, 'fit')
    holdout, holdout_ids = cached_sources(a.alignment_cache, 'holdout')
    if np.intersect1d(fit_ids, holdout_ids).size:
        raise ValueError('fit and holdout sources must be disjoint')
    label_path = a.data_root/'ms1m-retinaface-t1/record_index_cache.npz'
    with np.load(label_path) as index:
        labels = index['labels']
    if min(fit_ids.min(), holdout_ids.min()) < 0 or max(fit_ids.max(), holdout_ids.max()) >= len(labels):
        raise ValueError('cached source index outside the training label array')
    positives, negatives = verification_pairs(labels[holdout_ids], a.negative_pairs, a.seed)
    a.output.mkdir(parents=True)
    report = {'source_checkpoint': str(a.checkpoint.resolve()), 'source_sha256': digest,
              'training_embedding_cache': str(a.alignment_cache.resolve()),
              'training_labels_sha256': hashlib.sha256(label_path.read_bytes()).hexdigest(),
              'fit_images': len(fit), 'holdout_images': len(holdout),
              'source_disjoint': True, 'identity_disjoint': False, 'uses_training_identity_labels': True,
              'uses_ijbc_images_or_pair_labels': False, 'seed': a.seed,
              'selection': 'MS1M holdout source-pair TAR at FAR<=1e-4; identity wins ties',
              'minimum_positive_pairs': a.minimum_positive_pairs,
              'holdout_positive_pairs': len(positives), 'negative_pairs_sampled_with_replacement': True,
              'weight_scale_budget': source['weighted_scale_budget'], 'additional_inference_operations': 0,
              'improved': False}
    if len(positives) >= a.minimum_positive_pairs:
        fit, holdout = fit.cuda(), holdout.cuda()
        covariance = within_class_covariance(fit, torch.as_tensor(labels[fit_ids], device='cuda'))
        positives, negatives = (torch.as_tensor(v, device='cuda') for v in (positives, negatives))
        candidates, best, best_tar = [], None, -1.
        for strength in (0., .05, .1, .2, .4, .6, .8):
            matrix = whitening_transform(covariance, strength)
            features = F.normalize(holdout@matrix.T, dim=1).float()
            point = strict_point(pair_scores(features, positives), pair_scores(features, negatives))
            candidates.append({'strength': strength, **point})
            if point['tar_percent'] > best_tar:
                best_tar, best = point['tar_percent'], (strength, matrix)
        report.update(candidates=candidates, selected_strength=best[0], improved=best[0] != 0.)
        if report['improved']:
            model.cuda().eval().requires_grad_(False)
            dataset = load_author_dataset_builder(a.adaface_repo)(str(a.data_root), 'ms1m-retinaface-t1', augment=False)
            images = torch.stack([dataset[int(i)][0] for i in holdout_ids[:16]]).flip(1).cuda()
            before = model(images).double()
            fold_alignment(model, best[1], torch.zeros(512, device='cuda', dtype=torch.float64))
            actual, expected = model(images).double(), before@best[1].T
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
            state = cpu_state(model)
            changed = [n for n, v in state.items() if not torch.equal(v, source['state_dict'][n])]
            if not changed or not set(changed) <= {'fc.weight', 'fc.bias'}:
                raise RuntimeError(f'non-FC state changed: {changed}')
            report.update(changed_state_keys=changed, fold_max_abs_difference=float((actual-expected).abs().max()))
            atomic_save({'matrix': best[1].cpu(), 'covariance': covariance.cpu()}, a.output/'metric.pt')
            atomic_save({**source, **model.export_metadata(), 'state_dict': state,
                         'training_label_metric': report, 'metric_additional_sgd_steps': 0},
                        a.output/'student_metric.pt')
    else:
        report['skip_reason'] = 'too few distinct-source genuine holdout pairs'
    (a.output/'metric_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
