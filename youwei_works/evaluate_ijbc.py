"""Full IJB-C evaluation with saved QAT mode and explicit invalid-source accounting."""
import argparse
import csv
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_curve
from skimage.transform import SimilarityTransform
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from controlled_degree2.channelwise_acceptance import conservative_roc_point
from youwei_works.evaluate_verification import load_evaluation_model


# Preserve the legacy float32 construction: writing pre-added decimal values
# changes one coordinate by an ulp and can change OpenCV interpolation pixels.
ALIGNMENT = np.array([[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366],
                      [33.5493, 92.3655], [62.7299, 92.2041]], dtype=np.float32)
ALIGNMENT[:, 0] += 8.
FARS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def aligned_rgb(image, landmarks):
    transform = SimilarityTransform()
    if not transform.estimate(landmarks, ALIGNMENT):
        raise ValueError('cannot estimate IJB-C five-point alignment')
    aligned = cv2.warpAffine(image, transform.params[:2], (112, 112), borderValue=0.)
    return cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()


class IJBCImages(Dataset):
    def __init__(self, root, rows):
        self.root, self.rows = Path(root), rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        cv2.setNumThreads(1)
        fields = self.rows[index].split()
        if len(fields) != 12:
            raise ValueError('expected name, ten landmark coordinates and faceness')
        image = cv2.imread(str(self.root/fields[0]))
        if image is None:
            raise FileNotFoundError(self.root/fields[0])
        landmarks = np.asarray(fields[1:11], dtype=np.float32).reshape(5, 2)
        return torch.from_numpy(aligned_rgb(image, landmarks))


def prepare_features(views, faceness):
    """Count raw failures first; zero the entire source only for labeled diagnostics."""
    if views.ndim != 3 or views.shape[1] != 2 or len(views) != len(faceness):
        raise ValueError('expected [sources, original/flip, embedding] and one score per source')
    if not np.isfinite(faceness).all() or (faceness < 0).any():
        raise ValueError('faceness scores must be finite and nonnegative')
    finite = np.isfinite(views).all(axis=2)
    with np.errstate(invalid='ignore', over='ignore'):
        fused = views[:, 0]+views[:, 1]
        fused_finite = np.isfinite(fused).all(axis=1)
        # FP64 norm avoids counting finite large outputs as infinite from squaring.
        zero = fused_finite & (np.linalg.norm(fused.astype(np.float64), axis=1) <= 1e-12)
    invalid = ~finite.all(axis=1) | ~fused_finite | zero
    clean = fused.copy()
    clean[invalid] = 0
    weighted = clean*faceness[:, None]
    if not np.isfinite(weighted).all():
        raise FloatingPointError('faceness weighting overflowed')
    counts = {'source_images': len(views), 'augmented_embeddings': 2*len(views),
              'nonfinite_original_embeddings': int((~finite[:, 0]).sum()),
              'nonfinite_flip_embeddings': int((~finite[:, 1]).sum()),
              'nonfinite_augmented_embeddings': int((~finite).sum()),
              'sources_with_nonfinite_view': int((~finite.all(axis=1)).sum()),
              'nonfinite_fused_embeddings': int((~fused_finite).sum()),
              'zero_fused_embeddings': int(zero.sum()), 'invalid_sources': int(invalid.sum())}
    return weighted, invalid, counts


def aggregate_templates(features, templates, medias):
    """Average within each template/media, sum media, then L2-normalize template."""
    if not np.isfinite(features).all():
        raise ValueError('aggregation requires finite inputs')
    if len(features) != len(templates) or len(features) != len(medias):
        raise ValueError('template/media row count mismatch')
    order = np.lexsort((medias, templates))
    tids, mids = templates[order], medias[order]
    starts = np.r_[0, np.flatnonzero((np.diff(tids) != 0) | (np.diff(mids) != 0))+1]
    counts = np.diff(np.r_[starts, len(order)])
    means = np.add.reduceat(features[order], starts, axis=0)/counts[:, None]
    media_tids = tids[starts]
    template_starts = np.r_[0, np.flatnonzero(np.diff(media_tids) != 0)+1]
    sums = np.add.reduceat(means.astype(np.float64), template_starts, axis=0)
    norms = np.linalg.norm(sums, axis=1)
    if not np.isfinite(norms).all():
        raise FloatingPointError('non-finite aggregated template')
    zero = norms <= 1e-12
    sums /= np.where(zero, 1., norms)[:, None]
    return sums, media_tids[template_starts], zero


def pair_scores(features, ids, pairs, chunk=10000):
    indices = np.searchsorted(ids, pairs[:, :2])
    if (indices >= len(ids)).any() or not np.array_equal(ids[indices], pairs[:, :2]):
        raise ValueError('pair refers to missing template')
    scores = np.empty(len(pairs), np.float64)
    for start in range(0, len(pairs), chunk):
        first, second = indices[start:start+chunk].T
        scores[start:start+chunk] = np.einsum('ij,ij->i', features[first], features[second])
    if not np.isfinite(scores).all():
        raise FloatingPointError('non-finite pair score')
    return scores


def tar_report(labels, scores):
    if set(np.unique(labels)) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError('finite scores with both genuine and impostor labels required')
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return {str(far): conservative_roc_point(fpr, tpr, far) for far in FARS}


def score_extraction(root, output, rows, world, model_report):
    meta = root/'meta'
    relations = np.loadtxt(meta/'ijbc_face_tid_mid.txt', dtype=str)
    names = [line.split()[0] for line in rows]
    if list(relations[:, 0]) != names:
        raise ValueError('image and template metadata order differs')
    templates, medias = relations[:, 1].astype(np.int64), relations[:, 2].astype(np.int64)
    faceness = np.array([float(line.split()[-1]) for line in rows], dtype=np.float32)
    features = np.empty((len(rows), 512), np.float32)
    invalid = np.empty(len(rows), bool)
    counts = {}
    with (output/'invalid_sources.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source_index', 'image_name', 'nonfinite_original', 'nonfinite_flip',
                         'nonfinite_fused', 'zero_fused'])
        for rank in range(world):
            start, stop = len(rows)*rank//world, len(rows)*(rank+1)//world
            views = np.load(output/f'views_rank_{rank}.npy', mmap_mode='r')
            if views.shape != (stop-start, 2, 512):
                raise ValueError('incomplete extraction shard')
            weighted, bad, local_counts = prepare_features(views, faceness[start:stop])
            features[start:stop], invalid[start:stop] = weighted, bad
            for key, value in local_counts.items():
                counts[key] = counts.get(key, 0)+value
            for i in np.flatnonzero(bad):
                finite = np.isfinite(views[i]).all(axis=1)
                with np.errstate(invalid='ignore', over='ignore'):
                    fused = views[i, 0]+views[i, 1]
                writer.writerow([start+int(i), names[start+i], not finite[0], not finite[1],
                                 not np.isfinite(fused).all(),
                                 np.isfinite(fused).all() and np.linalg.norm(fused.astype(np.float64)) <= 1e-12])
    # Save counts before expensive template/pair scoring, including failure cases.
    (output/'embedding_counts.json').write_text(json.dumps(counts, indent=2)+'\n')
    vectors, ids, zero = aggregate_templates(features, templates, medias)
    np.save(output/'template_features.npy', vectors)
    np.save(output/'template_ids.npy', ids)
    pairs = np.loadtxt(meta/'ijbc_template_pair_label.txt', dtype=np.int64)
    scores = pair_scores(vectors, ids, pairs)
    np.save(output/'pair_scores.npy', scores)
    points = tar_report(pairs[:, 2], scores)
    valid = counts['invalid_sources'] == 0 and not zero.any()
    affected = np.unique(templates[invalid])
    affected_pairs = np.isin(pairs[:, 0], affected) | np.isin(pairs[:, 1], affected)
    report = {**model_report, 'target': 'IJBC', 'complete': True, 'counts': counts,
              'templates': len(ids), 'zero_templates': int(zero.sum()), 'pairs': len(pairs),
              'genuine_pairs': int((pairs[:, 2] == 1).sum()),
              'impostor_pairs': int((pairs[:, 2] == 0).sum()),
              'templates_with_invalid_sources': len(affected),
              'pairs_touching_templates_with_invalid_sources': int(affected_pairs.sum()),
              'valid_unmodified_embeddings': valid, 'tar_at_far': points if valid else None,
              'zero_invalid_source_diagnostic_tar_at_far': None if valid else points,
              'nonfinite_policy': 'Count raw original, flip and fused embeddings before any replacement. If either view is non-finite, fused is non-finite or fused is zero, zero the entire source contribution for diagnostic scoring. Keep every template and every official pair; unmodified TAR is null when any source or template is invalid.',
              'protocol': 'five-point similarity alignment to ArcFace 112x112; RGB [-1,1]; FP32 without AMP/TF32; raw original+flip; retain feature norm; faceness weighting; mean within media, sum media, template L2 normalization; cosine; maximum empirical TAR at actual FAR <= requested FAR',
              'metadata_sha256': {p.name: sha256(p) for p in sorted(meta.glob('ijbc_*.txt'))},
              'ciphertext_inference': False}
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if report.get('folded_policy') is not None or (report.get('skip_mode') is not None and report.get('qat_enabled')):
        from youwei_works.ijbc_target import assess
        required_bits = 32 if report.get('model_format') == 'youwei-cyclic-encoded-skip-qat-v1' else 28
        target = assess(report, required_weight_scale_bits=required_bits)
        (output/'target_96.json').write_text(json.dumps(target, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, allow_nan=False), flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('original', 'cyclic'), default='cyclic')
    parser.add_argument('--qat', choices=('saved', 'on', 'off'), default='saved')
    parser.add_argument('--batch-size', type=int, default=64, help='source images per GPU batch; two forward views')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    rank, local, world = (int(os.environ.get(k, default)) for k, default in
                          (('RANK', 0), ('LOCAL_RANK', 0), ('WORLD_SIZE', 1)))
    torch.set_num_threads(2)
    torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        # Only filesystem coordination barriers use distributed communication;
        # each rank performs independent GPU inference and writes its own views.
        dist.init_process_group('gloo', timeout=timedelta(hours=1))
    try:
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
        if world > 1:
            dist.barrier()
        rows = (args.data/'meta/ijbc_name_5pts_score.txt').read_text().splitlines()
        start, stop = len(rows)*rank//world, len(rows)*(rank+1)//world
        dataset = IJBCImages(args.data/'loose_crop', rows[start:stop])
        model, payload = load_evaluation_model(args.checkpoint, args.mode, args.qat)
        model.cuda().eval()
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                            pin_memory=True, shuffle=False)
        views = np.lib.format.open_memmap(args.output/f'views_rank_{rank}.npy', mode='w+',
                                         dtype=np.float32, shape=(len(dataset), 2, 512))
        position = 0
        for batch in loader:
            images = batch.cuda(non_blocking=True).float().div_(255).sub_(.5).div_(.5)
            # Separate forward calls match five-set validation, including remainder batches.
            output = torch.stack((model(images), model(images.flip(3))), dim=1)
            views[position:position+len(batch)] = output.cpu().numpy()
            position += len(batch)
            if position % (args.batch_size*100) == 0 or position == len(dataset):
                print(json.dumps({'rank': rank, 'processed_sources': position,
                                  'total_sources': len(dataset)}), flush=True)
        views.flush()
        if position != len(dataset):
            raise RuntimeError('incomplete source coverage')
        model_report = {'checkpoint': str(args.checkpoint.resolve()),
                        'checkpoint_sha256': sha256(args.checkpoint), 'checkpoint_step': payload.get('step'),
                        'mode': args.mode, 'qat_requested': args.qat,
                        'qat_enabled': bool(getattr(model, 'qat_enabled', False)),
                        'model_format': payload.get('format'),
                        'skip_mode': payload.get('skip_mode'),
                        'skip_parameters': payload.get('skip_parameters'),
                        'budget': payload.get('budget'),
                        'encoding_policy': payload.get('encoding_policy'),
                        'encoding_scope': payload.get('encoding_scope'),
                        'scale_ledger': payload.get('scale_ledger'),
                        'weighted_scale_budget': payload.get('weighted_scale_budget'),
                        'folded_policy': payload.get('folded_policy'),
                        'weighted_sum_policy': payload.get('weighted_sum_policy'),
                        'dyadic_skip_policy': payload.get('dyadic_skip_policy'),
                        'block_skip_scalars': payload.get('block_skip_scalars'),
                        'scheme3': payload.get('scheme3'),
                        'rescale_simulation': payload.get('rescale_simulation'),
                        'world_size': world, 'torch_version': str(torch.__version__)}
        if world > 1:
            dist.barrier()
        if rank == 0:
            score_extraction(args.data, args.output, rows, world, model_report)
        if world > 1:
            dist.barrier()
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
