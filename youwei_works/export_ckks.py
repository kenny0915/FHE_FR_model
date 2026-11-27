"""Export integer CKKS weight coefficients, or a target-encoder test vector."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.fft_qat import CKKSChannelCodec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--conformance-vector', action='store_true')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu',
                   help='fold and encode on the same backend used for accuracy evaluation')
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.conformance_vector:
        c = 512
        # Non-palindromic dyadic values reveal slot-order/sign/normalization mistakes.
        slots = ((torch.arange(c, dtype=torch.float64)*37 % 257)-128)/128
        scale = 2048
        payload = CKKSChannelCodec.integer_payload(slots, scale)
        full = torch.zeros(65536, dtype=torch.int64)
        full[::payload['coefficient_stride']] = payload['coefficients']
        with a.output.open('wb') as f:
            np.savez(f, slots=slots.repeat(64).numpy(), scale=np.int64(scale),
                     coefficients=full.numpy(), compressed_slots=slots.numpy(),
                     compressed_coefficients=payload['coefficients'].numpy(),
                     slot_generator=np.int64(5), ring_degree=np.int64(65536))
        print(f'Target encoder test vector: {a.output}; compare signed coefficients before RNS reduction')
        return
    if not a.checkpoint:
        p.error('--checkpoint is required unless --conformance-vector is selected')
    model, checkpoint = load_checkpoint(a.checkpoint)
    if not model.qat_enabled:
        p.error('checkpoint has QAT disabled; run the QAT stage before integer export')
    payload = model.to(a.device).eval().integer_payload()
    payload['folding_device'] = str(next(model.parameters()).device)
    payload['source_checkpoint'] = str(a.checkpoint)
    payload['encoder_verified'] = checkpoint.get('encoder_verified', False)
    payload['state_dict'] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(payload, a.output)
    summary = {k: {field: item[field] for field in ('scale', 'coefficient_stride',
                  'max_rounding_distance', 'max_slot_error', 'max_imaginary_error')}
               for k, item in payload['layers'].items()}
    a.output.with_suffix('.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Exported {len(summary)} trunk weight tensors to {a.output}')


if __name__ == '__main__':
    main()
