"""Check PyTorch's sparse canonical coefficients against real Lattigo Encode."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import torch
from youwei_works.fft_qat import CKKSChannelCodec, signed_pointwise_diagonals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('outputs/youwei_encoder_check.json'))
    p.add_argument('--scale-bits', type=int, nargs='+', default=[10, 11, 32])
    p.add_argument('--slot-gains', type=float, nargs='+', default=[1.])
    a = p.parse_args()
    if any(not 0 <= value <= 40 for value in a.scale_bits) or any(
            not math.isfinite(value) or value <= 0 for value in a.slot_gains):
        p.error('scale bits must be in [0,40] and slot gains finite and positive')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(20261127)
    weights = torch.randn(512, 512, 1, 1, generator=generator, dtype=torch.float64)*.05
    diagonals = signed_pointwise_diagonals(weights)
    vectors = [diagonals[i] for i in (0, 510, 511, 512, 1022)]
    vectors.append(torch.randn(512, generator=generator, dtype=torch.float64)*.1)
    # Constant half-integers reveal the encoder's rounding convention.
    vectors += [torch.full((512,), .5/(2**11)), torch.full((512,), -.5/(2**11))]
    cases = []
    for vector in [value*gain for value in vectors for gain in a.slot_gains]:
        for scale in [2**bits for bits in a.scale_bits]:
            for shift in (0, 64):
                shifted = torch.roll(vector, shift)
                payload = CKKSChannelCodec.integer_payload(shifted, scale)
                cases.append({'slots': shifted.tolist(), 'scale': scale,
                              'coefficients': payload['coefficients'].tolist()})
    inputs = a.output.with_suffix('.input.json')
    inputs.write_text(json.dumps(cases), encoding='utf-8')
    oracle = Path(__file__).parent/'encoder_check'
    result = subprocess.run(['go', 'run', '.', str(inputs.resolve())], cwd=oracle,
                             capture_output=True, text=True, check=False)
    if result.stderr:
        print(result.stderr)
    print(result.stdout)
    if result.returncode:
        raise SystemExit(result.returncode)
    report = json.loads(result.stdout)
    report['scope'] = 'signed PW and DW periodic channel masks, G phase rotations; no encrypted evaluation'
    report['codec_name'] = CKKSChannelCodec.name
    report['codec_source_sha256'] = hashlib.sha256((Path(__file__).parent/'fft_qat.py').read_bytes()).hexdigest()
    report['tested_scale_bits'] = a.scale_bits
    report['tested_slot_gains'] = a.slot_gains
    a.output.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
