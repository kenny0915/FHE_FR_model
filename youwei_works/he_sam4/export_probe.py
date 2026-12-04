"""Export the block 2–4 HE probe from a QAT checkpoint and one normalized RGB input."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from youwei_works.cyclic_model import fold_bn, load_checkpoint
from youwei_works.fft_qat import CKKSChannelCodec, signed_diagonals_to_matrices, signed_pointwise_diagonals


@contextmanager
def tensor_file(path):
    entries = []
    offset = 0
    with path.with_suffix(".bin").open("wb") as stream:
        def add(name, tensor):
            nonlocal offset
            value = np.asarray(tensor.detach().cpu().numpy(), dtype="<f8")
            if not np.isfinite(value).all():
                raise ValueError(f"non-finite tensor {name}")
            entries.append(dict(name=name, shape=list(value.shape), offset=offset, count=value.size))
            offset += value.size
            value.tofile(stream)

        yield add
    path.with_suffix(".json").write_text(json.dumps({"tensors": entries}, indent=2) + "\n",
                                         encoding="utf-8")


def pointwise(x, mask, bias):
    centre, following, previous = signed_diagonals_to_matrices(mask)
    flat = x.flatten(2)
    return (F.conv2d(x, centre, bias)
            + F.conv2d(flat.roll(-1, -1).reshape_as(x), following)
            + F.conv2d(flat.roll(1, -1).reshape_as(x), previous))


@torch.no_grad()
def export(checkpoint, image_path, output):
    image = np.load(image_path, allow_pickle=False)
    if image.shape != (3, 112, 112) or not np.isfinite(image).all() or np.abs(image).max() > 1:
        raise ValueError("expected a normalized finite RGB CHW (3,112,112) .npy input in [-1,1]")
    model, saved = load_checkpoint(checkpoint)
    if saved.get('format') == 'youwei-cyclic-folded-qat-v1':
        raise ValueError('this legacy probe exporter builds unfolded goldens; use folded integer payloads instead')
    if saved.get('format') == 'youwei-cyclic-weighted-sum-qat-v1':
        raise ValueError('this probe does not execute quantized weighted sums followed by a single DW')
    model.eval()
    budget = saved["budget"]
    if not model.qat_enabled or len(model.blocks) != 24 or budget["total_bits"] != 28:
        raise ValueError("expected the 24-block QAT checkpoint with budget 28")
    output.mkdir(parents=True, exist_ok=False)
    stem, bias = fold_bn(model.conv1.weight, model.bn1)
    current = F.pad(F.conv2d(torch.from_numpy(image.copy()).float().double().unsqueeze(0),
                            stem.double(), bias.double(), stride=16), (0, 1, 0, 1))
    previous = torch.zeros_like(current)
    with tensor_file(output / "weights") as weights, tensor_file(output / "golden") as golden:
        def record(name, value):
            golden(name, value[0].permute(1, 2, 0).contiguous().reshape(-1))

        for index, block in enumerate(model.blocks[:5]):
            name = f"block{index}"
            bypass = current * block.s0.double()[None, :, None, None]
            bypass = bypass + previous * block.s1.double()[None, :, None, None]
            record(f"{name}.input", bypass)
            if index >= 2:
                weights(f"{name}.s0", block.s0)
                weights(f"{name}.s1", block.s1)
            values = {}
            for operation, (weight, bias) in block.effective_parameters().items():
                slots = weight.T if operation == "dw" else signed_pointwise_diagonals(weight)
                scale = model.budget.scale(operation)
                encoded = CKKSChannelCodec.integer_payload(slots, scale)["coefficients"]
                decoded = CKKSChannelCodec.decode_complex(encoded.double() / scale).real.contiguous()
                values[operation] = decoded, bias.double()
                if index >= 2:
                    for field, tensor in (("coeff", encoded), ("decoded", decoded), ("bias", bias)):
                        weights(f"{name}.{operation}.{field}", tensor)
            mask, bias = values["dw"]
            u = torch.fft.irfft(torch.fft.rfft(bypass.flatten(2))
                               * torch.fft.rfft(mask.T).unsqueeze(0), n=64).reshape_as(bypass)
            u = u + bias[None, :, None, None]
            g = pointwise(u, *values["pw1"])
            product = u * g
            branch = pointwise(product, *values["pw2"])
            current, previous = bypass + branch, current
            for field, tensor in (("dw", u), ("pw1", g), ("product", product), ("res", current)):
                record(f"{name}.{field}", tensor)
    summary = dict(status="EXPORTED", scope="blocks 0–4 golden, blocks 2–4 weights",
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), budget=budget)
    (output / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-npy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    export(args.checkpoint, args.input_npy, args.output)


if __name__ == "__main__":
    main()
