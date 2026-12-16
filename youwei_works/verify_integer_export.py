"""Verify all exported integer coefficients against the checkpoint's QAT forward weights."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.fft_qat import CKKSChannelCodec, signed_pointwise_diagonals


@torch.no_grad()
def verify(model, payload):
    if payload.get('format') == 'youwei-cyclic-encoded-skip-qat-v1':
        from youwei_works.encoded_skip_qat import verify_export
        return verify_export(model, payload)
    if payload.get('format') == 'youwei-cyclic-dyadic-skip-qat-v1':
        from youwei_works.dyadic_skip import verify_dyadic_export
        return verify_dyadic_export(model, payload)
    if payload.get('format') == 'youwei-cyclic-folded-qat-v1':
        from youwei_works.folded_qat import verify_folded_export
        return verify_folded_export(model, payload)
    if payload.get('format') == 'youwei-cyclic-weighted-sum-qat-v1':
        from youwei_works.folded_qat import verify_encoded_export
        return verify_encoded_export(model, payload, ('weighted_sum_policy', 'weighted_scale_budget', 'scheme3'),
                                     label='weighted-sum')
    if not model.qat_enabled or not payload.get('qat_enabled'):
        raise ValueError('integer verification requires QAT-enabled model and payload')
    metadata = model.export_metadata()
    for key in ('codec', 'budget', 'arch_config', 'format'):
        if payload[key] != model.export_metadata()[key]:
            raise ValueError(f'export metadata mismatch: {key}')
    if metadata.get('skip_mode') is not None:
        for key in ('skip_mode', 'skip_parameters'):
            if payload.get(key) != metadata[key]:
                raise ValueError(f'export metadata mismatch: {key}')
    expected_names = {f'blocks.{i}.{name}' for i in range(len(model.blocks))
                      for name in ('dw', 'pw1', 'pw2')}
    if set(payload['layers']) != expected_names:
        raise ValueError('export layer set does not match the model')
    report = {'passed': True, 'layers': {}, 'coefficients_checked': 0}
    for i, block in enumerate(model.blocks):
        for name, (weight, bias) in block.effective_parameters().items():
            key = f'blocks.{i}.{name}'
            item = payload['layers'][key]
            scale = model.budget.scale(name)
            slots = weight.T if name == 'dw' else signed_pointwise_diagonals(weight)
            if (item['scale'] != scale or item['coefficient_stride'] != 65536//(2*slots.shape[-1])
                    or item['ring_degree'] != 65536):
                raise ValueError(f'export scale/stride/ring mismatch: {key}')
            integers = item['coefficients']
            expected = CKKSChannelCodec.round_coefficients(CKKSChannelCodec.encode(slots)*scale).to(torch.int64).cpu()
            if integers.dtype != torch.int64 or not torch.equal(integers, expected):
                raise ValueError(f'export coefficient mismatch: {key}')
            torch.testing.assert_close(item['bias_fp'], bias.cpu(), atol=0, rtol=0)
            decoded = CKKSChannelCodec.decode_complex(integers.to(device=weight.device, dtype=torch.float64)/scale)
            runtime = CKKSChannelCodec.quantize(slots, scale)
            torch.testing.assert_close(decoded.real.to(runtime.dtype), runtime, atol=0, rtol=0)
            report['coefficients_checked'] += integers.numel()
            report['layers'][key] = {'scale': scale, 'shape': list(integers.shape),
                                     'max_abs_integer': int(integers.abs().max()),
                                     'runtime_weight_difference': 0.,
                                     'max_imaginary_error': float(decoded.imag.abs().max())}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--coefficients', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'),
                        help='default: payload folding backend; choose explicitly only for a cross-backend audit')
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, _ = load_checkpoint(args.checkpoint)
    payload = torch.load(args.coefficients, map_location='cpu', weights_only=True)
    device = args.device or payload.get('folding_device', 'cpu')
    report = verify(model.to(device).eval(), payload)
    report['runtime_device'] = str(next(model.parameters()).device)
    report['payload_folding_device'] = payload.get('folding_device', 'cpu')
    report['checkpoint_sha256'] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    report['coefficients_sha256'] = hashlib.sha256(args.coefficients.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'layers'}))


if __name__ == '__main__':
    main()
