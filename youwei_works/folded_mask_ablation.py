"""Frozen skip ablation on a deterministic single-image IJB-C template sample."""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
from skimage.transform import SimilarityTransform
import torch
import torch.nn.functional as F


from youwei_works.cyclic_model import load_checkpoint
from youwei_works.fft_qat import CKKSChannelCodec, signed_diagonals_to_matrices, signed_pointwise_diagonals


ALIGNMENT = np.array([[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366],
                      [33.5493, 92.3655], [62.7299, 92.2041]], dtype=np.float32)
ALIGNMENT[:, 0] += 8
SEED = 20261204


def select_pairs(root, positives=64, negatives=256):
    meta = root / "meta"
    single = {}
    with (meta / "ijbc_face_tid_mid.txt").open() as stream:
        for line in stream:
            name, template, _ = line.split()
            tid = int(template)
            single[tid] = None if tid in single else name
    single = {tid: name for tid, name in single.items() if name is not None}
    pairs = np.loadtxt(meta / "ijbc_template_pair_label.txt", dtype=np.int32)
    allowed = np.zeros(int(pairs[:, :2].max()) + 1, dtype=bool)
    allowed[[tid for tid in single if tid < len(allowed)]] = True
    eligible = pairs[(pairs[:, 2] == 1) & allowed[pairs[:, 0]] & allowed[pairs[:, 1]]]
    rng = random.Random(SEED)
    shuffled = list(range(len(eligible)))
    rng.shuffle(shuffled)
    chosen = []
    tids, names = set(), set()
    for index in shuffled:
        a, b, label = map(int, eligible[index])
        candidate_names = {single[a], single[b]}
        if len(candidate_names) != 2 or candidate_names & names:
            continue
        chosen.append((a, b, label))
        tids.update((a, b))
        names.update(candidate_names)
        if len(chosen) == positives:
            break
    if len(chosen) != positives:
        raise ValueError("could not get the prespecified distinct positive sources")
    allowed.fill(False)
    allowed[list(tids)] = True
    eligible = pairs[(pairs[:, 2] == 0) & allowed[pairs[:, 0]] & allowed[pairs[:, 1]]]
    chosen.extend(tuple(map(int, eligible[i])) for i in rng.sample(range(len(eligible)), negatives))
    return sorted(tids), single, chosen


def load_aligned(root, tids, names):
    requested = {names[tid] for tid in tids}
    images = {}
    cv2.setNumThreads(1)
    with (root / "meta/ijbc_name_5pts_score.txt").open() as stream:
        for line in stream:
            name, *values = line.split()
            if name not in requested or name in images:
                continue
            landmarks = np.asarray(values[:10], dtype=np.float32).reshape(5, 2)
            transform = SimilarityTransform()
            if not transform.estimate(landmarks, ALIGNMENT):
                raise ValueError("IJB-C alignment failed")
            img = cv2.imread(str(root / "loose_crop" / name))
            if img is None:
                raise FileNotFoundError(root / "loose_crop" / name)
            aligned = cv2.warpAffine(img, transform.params[:2], (112, 112), borderValue=0)
            images[name] = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()
            if len(images) == len(requested):
                break
    return torch.from_numpy(np.stack([images[names[tid]] for tid in tids])).float().div_(127.5).sub_(1)


def compile_masks(model):
    masks = []
    for b in model.blocks:
        params = b.effective_parameters()
        dw, bias = params["dw"]
        dw = CKKSChannelCodec.quantize(dw.T, model.budget.scale("dw")).T
        pointwise = []
        for name in ("pw1", "pw2"):
            weight, offset = params[name]
            diagonal = CKKSChannelCodec.quantize(signed_pointwise_diagonals(weight), model.budget.scale(name))
            pointwise.append((signed_diagonals_to_matrices(diagonal), offset))
        masks.append((dw, bias, pointwise))
    return masks


def pointwise(x, weights):
    centre, next_pixel, prev_pixel = weights[0]
    return (F.conv2d(x, centre, weights[1])
            + F.conv2d(torch.roll(x.flatten(2), -1, -1).reshape_as(x), next_pixel)
            + F.conv2d(torch.roll(x.flatten(2), 1, -1).reshape_as(x), prev_pixel))


def folded_dw_mask(dw, s, scale):
    return CKKSChannelCodec.quantize((dw * s[:, None]).T, scale).T


def folded_ste_check(block, x, prev):
    """Check the folded formulation, including learned-skip gradients."""
    with torch.enable_grad():
        dw, bias = block.effective_parameters()["dw"]
        s0, s1 = block.s0, block.s1
        expected = block.dw(x * s0[None, :, None, None] + prev * s1[None, :, None, None], dw, bias)
        actual = block.dw(x, dw * s0[:, None], bias) + block.dw(prev, dw * s1[:, None])
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-7)
        fake = (block.dw(x, folded_dw_mask(dw, s0, 2**24), bias)
                + block.dw(prev, folded_dw_mask(dw, s1, 2**24)))
        grads = torch.autograd.grad(fake.square().mean(), (block.dw.weight, s0, s1))
        if not all(torch.isfinite(g).all().item() and g.abs().max().item() > 0 for g in grads):
            raise ValueError("non-finite or zero folded-QAT gradient")


def run_forward(model, masks, images, variant, folded, first_bad):
    current = F.pad(model.prelu(model.bn1(model.conv1(images))), (0, 1, 0, 1))
    previous = torch.zeros_like(current)
    for index, (layer, (dw, bias, pw)) in enumerate(zip(model.blocks, masks)):
        if variant == "identity":
            bypass = current
        elif variant == "unweighted_sum":
            bypass = current + previous
        else:
            bypass = current * layer.s0[None, :, None, None] + previous * layer.s1[None, :, None, None]
        if folded is None:
            u = layer.dw(bypass, dw, bias)
        else:
            a, b = folded[index]
            u = layer.dw(current, a, bias) + layer.dw(previous, b)
        output = bypass + pointwise(u * pointwise(u, pw[0]), pw[1])
        finite = torch.isfinite(output.flatten(1)).all(dim=1)
        for i in torch.nonzero((first_bad < 0) & ~finite).flatten():
            first_bad[i] = index
        current, previous = output, current
        if not (first_bad < 0).any():
            return torch.full((len(images), 512), float("nan"))
    current = current[:, :, :model.real_side, :model.real_side].contiguous()
    return model.features(model.fc(model.dropout(torch.flatten(model.bn2(current), 1))))


def pair_metrics(features, tids, pairs):
    indices = {tid: i for i, tid in enumerate(tids)}
    first, second, labels = np.array([(indices[a], indices[b], label) for a, b, label in pairs]).T
    scores = (features[first] * features[second]).sum(axis=1)
    pos, neg = scores[labels == 1], scores[labels == 0]
    cutoff = np.sort(neg)[-(int(len(neg) * 0.01) + 1)]
    auc = ((pos[:, None] > neg).mean() + 0.5 * (pos[:, None] == neg).mean())
    return {"auc": float(auc), "tar_at_far_at_most_1pct": float((pos > cutoff).mean()),
            "observed_far": float((neg > cutoff).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="IJB-C root containing meta and loose_crop")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--raw-folded", action="store_true",
                        help="compare baseline to a fold of the unquantized DW master")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.pairs < 1 or args.threads < 1:
        parser.error("--pairs and --threads must be positive")
    root, checkpoint = args.data, args.checkpoint
    tids, names, pairs = select_pairs(root, args.pairs, 4 * args.pairs)
    images = load_aligned(root, tids, names)
    model, _ = load_checkpoint(checkpoint)
    model.eval()
    if not model.qat_enabled:
        raise ValueError("folded-mask ablation requires a QAT checkpoint")
    with torch.no_grad():
        masks = compile_masks(model)
        cached = run_forward(model, masks, images[:2], "baseline", None, torch.full((2,), -1))
        torch.testing.assert_close(cached, model(images[:2]), rtol=1e-5, atol=1e-6)
        stem = F.pad(model.prelu(model.bn1(model.conv1(images[:2]))), (0, 1, 0, 1))
    folded_ste_check(model.blocks[1], stem[:1], stem[1:2])
    report = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "scope": "frozen QAT checkpoint, deterministic single-source IJB-C template sample",
        "seed": SEED, "sources": len(images), "positives": args.pairs, "negatives": 4 * args.pairs,
        "flip_fusion": True, "folded_mask_ste_gradient_check": True,
        "folds_use_unquantized_dw": args.raw_folded, "variants": {},
    }
    baseline_features = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    variants = {"baseline": None, "unweighted_sum": None, "identity": None,
                "weighted_folded_D22": 22, "weighted_folded_D24": 24, "weighted_folded_D26": 26}
    if args.raw_folded:
        variants = {"baseline": None, "weighted_folded_raw_D24": 24}
    with torch.no_grad():
        for name, bits in variants.items():
            folded = None
            if bits is not None:
                folded = []
                for block, (dw, _, _) in zip(model.blocks, masks):
                    if args.raw_folded:
                        dw = block.effective_parameters()["dw"][0]
                    folded.append((folded_dw_mask(dw, block.s0, 2**bits),
                                   folded_dw_mask(dw, block.s1, 2**bits)))
            features, failures = [], Counter()
            for batch in images.split(8):
                a, b = (torch.full((len(batch),), -1) for _ in range(2))
                z = run_forward(model, masks, batch, name, folded, a)
                z += run_forward(model, masks, batch.flip(3), name, folded, b)
                features.append(z)
                failures.update(int(i) for i in torch.minimum(
                    torch.where(a < 0, 24, a), torch.where(b < 0, 24, b)) if int(i) != 24)
            raw = torch.cat(features)
            finite = torch.isfinite(raw).all(dim=1)
            row = {"nonfinite_sources": int((~finite).sum()), "first_bad_block": dict(failures)}
            if finite.all() and (raw.norm(dim=1) > 1e-12).all():
                features = F.normalize(raw, dim=1)
                if baseline_features is None:
                    baseline_features = features
                row.update(pair_metrics(features.numpy(), tids, pairs),
                           mean_cosine_to_baseline=float((features * baseline_features).sum(dim=1).mean()))
            report["variants"][name] = row
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            print(name, json.dumps(row, allow_nan=False), flush=True)
            gc.collect()


if __name__ == "__main__":
    main()
