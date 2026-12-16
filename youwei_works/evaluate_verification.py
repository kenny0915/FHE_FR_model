"""RGB face verification from standard .bin pairs, with strict finite checks."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold

from youwei_works.cyclic_model import load_checkpoint
from youwei_works.iresnet_iso import IResNetIso


class BinPairs(Dataset):
    def __init__(self, path):
        with Path(path).open('rb') as stream:
            self.images, labels = pickle.load(stream, encoding='bytes')
        self.labels = np.asarray(labels, dtype=bool)
        if len(self.images) != 2*len(self.labels):
            raise ValueError('expected exactly two consecutive images per verification pair')

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = cv2.imdecode(np.frombuffer(self.images[index], np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (112, 112, 3):
            raise ValueError(f'verification image {index} must decode to 112x112 BGR')
        rgb = image[:, :, ::-1].copy()
        return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(127.5).sub_(1)


def score_pairs(embeddings, labels, folds=10):
    embeddings = np.asarray(embeddings)
    labels = np.asarray(labels, dtype=bool)
    if embeddings.ndim != 2 or len(embeddings) != 2*len(labels):
        raise ValueError('embedding count must equal twice the pair count')
    if not np.isfinite(embeddings).all() or not np.allclose(
            np.linalg.norm(embeddings, axis=1), 1, atol=1e-4):
        raise ValueError('scoring requires finite unit embeddings')
    # Match the author's evaluate_utils.evaluate: ordered folds, squared L2,
    # strict dist < threshold, thresholds [0,4) at increments of 0.01.
    distances = np.square(embeddings[::2]-embeddings[1::2]).sum(axis=1)
    thresholds = np.arange(0, 4, .01)
    correct = (distances[None, :] < thresholds[:, None]) == labels[None, :]
    accuracy, selected = [], []
    for train, test in KFold(n_splits=folds, shuffle=False).split(labels):
        best = correct[:, train].mean(axis=1).argmax()
        accuracy.append(float(correct[best, test].mean()))
        selected.append(float(thresholds[best]))
    return {'accuracy': float(np.mean(accuracy)), 'std': float(np.std(accuracy)),
            'fold_accuracy': accuracy, 'fold_threshold': selected, 'pairs': len(labels)}


def load_evaluation_model(checkpoint, mode, qat='saved'):
    if qat not in ('saved', 'on', 'off'):
        raise ValueError('QAT mode must be saved, on or off')
    if mode == 'original':
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (payload.get('input_order') != 'rgb' or payload.get('format') == 'youwei-cyclic-qat-v1'
                or qat == 'on'):
            raise ValueError('original mode requires the RGB 2D-DW checkpoint without QAT')
        model = IResNetIso(arch_config=payload['arch_config'])
        model.load_state_dict(payload['state_dict'], strict=True)
        return model, payload
    if mode != 'cyclic':
        raise ValueError('evaluation mode must be original or cyclic')
    enabled = None if qat == 'saved' else qat == 'on'
    return load_checkpoint(checkpoint, qat_enabled=enabled)


@torch.no_grad()
def normalize_embeddings(output):
    """Preserve ordinary FP32 scores; normalize finite overflowing norms in FP64.

    Finite components can have an infinite FP32 sum of squares. This is not a
    nonfinite embedding. Raw nonfinite and zero vectors remain invalid.
    """
    norms = output.norm(dim=1)
    overflow = torch.isfinite(output).all(1) & ~torch.isfinite(norms)
    normalized = F.normalize(output, dim=1)
    if overflow.any():
        normalized[overflow] = F.normalize(output[overflow].double(), dim=1).to(output.dtype)
    return normalized, int(overflow.sum())


@torch.no_grad()
def evaluate(model, dataset, *, device, batch_size, workers, flip=True):
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers,
                        shuffle=False, pin_memory=device.type == 'cuda')
    features, bad_count, zero_count, norm_overflows = [], 0, 0, 0
    peaks = {}

    def hook(index):
        def observe(module, inputs, output):
            peak = output.detach().abs().amax()
            peaks[index] = torch.maximum(peaks[index], peak) if index in peaks else peak
        return observe

    handles = [block.register_forward_hook(hook(i)) for i, block in enumerate(model.blocks)]
    try:
        for images in loader:
            images = images.to(device, non_blocking=True)
            output = model(images).float()
            if flip:
                output = output+model(images.flip(3)).float()
            finite = torch.isfinite(output).all(dim=1)
            bad_count += int((~finite).sum())
            zero_count += int(((output.norm(dim=1) <= 1e-12) & finite).sum())
            normalized, overflows = normalize_embeddings(output)
            norm_overflows += overflows
            features.append(normalized.cpu())
    finally:
        for handle in handles:
            handle.remove()
    block_ranges = [float(peaks[i].cpu()) for i in range(len(model.blocks))]
    finite_trunk = all(np.isfinite(value) for value in block_ranges)
    valid = not bad_count and not zero_count and finite_trunk
    result = {'valid': valid, 'nonfinite_embeddings': bad_count,
              'zero_embeddings': zero_count, 'images': len(dataset),
              'fp32_norm_overflows_normalized_in_fp64': norm_overflows,
              'block_max_abs': [value if np.isfinite(value) else None for value in block_ranges]}
    if valid:
        result.update(score_pairs(torch.cat(features).numpy(), dataset.labels))
    else:
        result.update(accuracy=None, std=None, pairs=len(dataset.labels))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--mode', choices=['original', 'cyclic'], required=True)
    parser.add_argument('--qat', choices=['saved', 'on', 'off'], default='saved',
                        help='preserve checkpoint mode by default; on also measures direct PTQ of FP weights')
    parser.add_argument('--data', type=Path, required=True, help='directory of verification .bin files')
    parser.add_argument('--sets', nargs='+', default=['lfw', 'cfp_fp', 'agedb_30', 'cplfw', 'calfw'])
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--no-flip', action='store_true')
    parser.add_argument('--report-invalid', action='store_true',
                        help='finish with null accuracy rather than fail for invalid features')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error('batch size must be positive and workers nonnegative')
    torch.set_num_threads(2)
    # Keep baseline and cyclic GPU arithmetic consistent, without TF32/AMP.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, payload = load_evaluation_model(args.checkpoint, args.mode, args.qat)
    device = torch.device(args.device)
    model.to(device).eval()
    report = {'checkpoint': str(args.checkpoint.resolve()),
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'mode': args.mode, 'arch_config': model.arch_config,
              'checkpoint_step': payload.get('step'), 'input_order': 'rgb',
              'protocol': 'ordered 10-fold; train-fold threshold [0,4), step .01; squared L2',
              'flip': not args.no_flip, 'qat_enabled': bool(getattr(model, 'qat_enabled', False)),
              'qat_requested': args.qat,
              'torch_version': str(torch.__version__), 'results': {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        dataset = BinPairs(args.data/f'{name}.bin')
        result = evaluate(model, dataset, device=device, batch_size=args.batch_size,
                          workers=args.workers, flip=not args.no_flip)
        result['data_sha256'] = hashlib.sha256((args.data/f'{name}.bin').read_bytes()).hexdigest()
        report['results'][name] = result
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps({'set': name, **result}, allow_nan=False), flush=True)
    if not args.report_invalid and not all(result['valid'] for result in report['results'].values()):
        raise SystemExit('invalid verification: non-finite or zero features; see report')


if __name__ == '__main__':
    main()
