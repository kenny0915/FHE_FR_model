"""Training-only frozen identity prototypes and CosFace loss.

Prototypes are built from cached original-teacher embeddings of MS1M training
faces. They are external loss parameters, never part of the exported backbone.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from youwei_works.train_cyclic_qat import atomic_save


FORMAT = 'youwei-training-identity-prototypes-v1'


def build_prototypes(features, labels, minimum_sources=2, class_count=None):
    if (features.ndim != 2 or labels.shape != features.shape[:1] or not len(labels)
            or labels.dtype != torch.long or (labels < 0).any() or minimum_sources < 2
            or not torch.isfinite(features).all() or (features.double().norm(dim=1) <= 1e-12).any()):
        raise ValueError('finite nonzero features, nonnegative long labels and >=2 sources required')
    classes, inverse, counts = torch.unique(labels, return_inverse=True, return_counts=True)
    sums = torch.zeros(len(classes), features.shape[1], device=features.device, dtype=torch.float64)
    sums.index_add_(0, inverse, F.normalize(features.double(), dim=1))
    norms = sums.norm(dim=1)
    kept = (counts >= minimum_sources) & (norms > 1e-12)
    if int(kept.sum()) < 2:
        raise ValueError('at least two identities with reliable prototypes required')
    count = int(labels.max())+1 if class_count is None else class_count
    if count <= int(labels.max()):
        raise ValueError('class map does not cover source labels')
    mapping = torch.full((count,), -1, dtype=torch.long, device=features.device)
    mapping[classes[kept]] = torch.arange(int(kept.sum()), device=features.device)
    return {'prototypes': F.normalize(sums[kept], dim=1).float(), 'class_map': mapping,
            'class_ids': classes[kept], 'source_counts': counts[kept]}


def mapped_labels(labels, class_map):
    inside = (labels >= 0) & (labels < len(class_map))
    return torch.where(inside, class_map[labels.clamp(0, len(class_map)-1)], -1)


def prototype_loss(embeddings, targets, prototypes, margin=.2, scale=32.,
                   global_count=None, world_size=1):
    """Globally averaged frozen-prototype CosFace CE; unknown identities excluded.

    targets are mapped classifier indices, or -1. DDP averages rank gradients,
    so each local loss is multiplied by world_size/global_known_count.
    """
    known = targets >= 0
    count = int(known.sum()) if global_count is None else global_count
    if not known.any() or count == 0:
        return embeddings.sum()*0.
    cosine = F.linear(F.normalize(embeddings[known].float(), dim=1), prototypes.detach().float())
    logits = cosine.clone()
    indices = targets[known]
    logits[torch.arange(len(indices), device=indices.device), indices] -= margin
    return F.cross_entropy(logits*scale, indices, reduction='sum')*(world_size/count)


def load_prototypes(path, teacher_sha256, device):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != FORMAT or payload.get('teacher_sha256') != teacher_sha256:
        raise ValueError('identity prototypes must match the exact floating teacher embedding basis')
    prototypes, mapping = payload['prototypes'], payload['class_map']
    if (prototypes.ndim != 2 or len(prototypes) < 2 or mapping.ndim != 1 or not len(mapping)
            or mapping.dtype != torch.long or not torch.isfinite(prototypes).all()
            or not torch.allclose(prototypes.norm(dim=1), torch.ones(len(prototypes)), atol=1e-5)
            or (mapping < -1).any() or (mapping >= len(prototypes)).any()):
        raise ValueError('invalid frozen identity prototypes or class mapping')
    metadata = {key: value for key, value in payload.items()
                if key not in ('prototypes', 'class_map', 'class_ids', 'source_counts')}
    metadata.update(path=str(Path(path).resolve()), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    return prototypes.to(device).detach(), mapping.to(device), metadata


def verify_label_index(metadata, path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != metadata.get('training_labels_sha256'):
        raise ValueError('identity prototype class mapping belongs to another training label index')


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--labels', type=Path, required=True)
    p.add_argument('--teacher', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--minimum-sources', type=int, default=2)
    a = p.parse_args()
    if a.output.exists():
        p.error('choose a new output')
    torch.set_num_threads(1)
    report = json.loads((a.cache/'head_alignment.json').read_text())
    teacher_sha = hashlib.sha256(a.teacher.read_bytes()).hexdigest()
    if (report['teacher_sha256'] != teacher_sha or report.get('teacher_qat_enabled') is not False
            or report['uses_ijbc_images_or_pair_labels'] is not False):
        raise ValueError('original-teacher MS1M training caches required')
    all_ids, features, invalid = [], [], 0
    for split in ('fit', 'holdout'):
        paths = sorted(a.cache.glob(f'{split}_rank_*.pt'))
        if not paths:
            raise ValueError('both training-cache splits required')
        for path in paths:
            row = torch.load(path, map_location='cpu', weights_only=True)
            ids, views = row['source_indices'], row['teacher']
            if len(views) != 2*len(ids):
                raise ValueError('two original-teacher views per training source required')
            fused = views.reshape(len(ids), 2, -1).sum(1)
            if not torch.isfinite(fused).all() or (fused.double().norm(dim=1) <= 1e-12).any():
                raise ValueError('invalid original-teacher cache')
            features.append(fused)
            all_ids.extend(ids)
            invalid += row['invalid_sources']
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('prototype sources must be unique')
    with np.load(a.labels) as index:
        all_labels = index['labels']
    ids = np.asarray(all_ids, dtype=np.int64)
    if ids.min() < 0 or ids.max() >= len(all_labels):
        raise ValueError('cached image indices outside training labels')
    built = build_prototypes(torch.cat(features).cuda(),
                             torch.as_tensor(all_labels[ids], device='cuda'),
                             a.minimum_sources, int(all_labels.max())+1)
    report = {'format': FORMAT, 'teacher_sha256': teacher_sha,
              'training_labels_sha256': hashlib.sha256(a.labels.read_bytes()).hexdigest(),
              'cache': str(a.cache.resolve()), 'source_images': len(ids),
              'invalid_sources_excluded_by_cache': invalid, 'minimum_sources_per_identity': a.minimum_sources,
              'identities': len(built['prototypes']), 'embedding_dimension': built['prototypes'].shape[1],
              'classes_total': len(built['class_map']),
              'training_image_fraction_with_prototype': float((built['class_map'].cpu().numpy()[all_labels] >= 0).mean()),
              'source_indices_sha256': hashlib.sha256(ids.tobytes()).hexdigest(),
              'uses_training_identity_labels': True, 'uses_ijbc_images_or_pair_labels': False,
              'cache_splits_used': ['fit', 'holdout'],
              'independent_prototype_validation': False,
              'scope': 'both splits are MS1M training images; former FC holdout is now prototype fit data; fixed loss arms, no IJB-C fitting',
              'additional_inference_operations': 0}
    a.output.mkdir(parents=True)
    atomic_save({**report, **{k: v.cpu() for k, v in built.items()}}, a.output/'prototypes.pt')
    (a.output/'prototypes.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
