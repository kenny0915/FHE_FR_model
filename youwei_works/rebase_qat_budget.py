"""Rebase a saved bilinear QAT model and verify every integer coefficient."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from youwei_works.author_data import load_author_dataset_builder
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.fft_qat import ScaleBudget
from youwei_works.quant_equalization import rebase_qat_scale_budget
from youwei_works.train_cyclic_qat import atomic_save, cpu_state


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--adaface-repo', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    for name in ('pw2', 'dw', 'pw1', 'total'):
        p.add_argument('--'+name+'-bits', type=int, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('choose a new output directory')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, source = load_checkpoint(a.checkpoint)
    model.to(a.device).eval()
    budget = ScaleBudget(pw2_bits=a.pw2_bits, dw_bits=a.dw_bits,
                         pw1_bits=a.pw1_bits, total_bits=a.total_bits)
    dataset = load_author_dataset_builder(a.adaface_repo)(str(a.data_root), 'ms1m-retinaface-t1', augment=False)
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(123))[:64].tolist()
    images = torch.stack([dataset[i][0] for i in indices]).flip(1).to(a.device)
    before = model(images)
    previous = model.integer_payload()
    report = rebase_qat_scale_budget(model, budget)
    after = model(images)
    torch.testing.assert_close(after, before, atol=0, rtol=0, equal_nan=True)
    current = model.integer_payload()
    count = 0
    for key, layer in current['layers'].items():
        assert torch.equal(layer['coefficients'], previous['layers'][key]['coefficients']), key
        count += layer['coefficients'].numel()
    report.update(source_checkpoint=str(a.checkpoint.resolve()),
                  source_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                  device=a.device, coefficients_checked=count, coefficient_mismatches=0,
                  training_faces_checked=64, embedding_max_abs_difference=0.,
                  finite_sources_checked=int(torch.isfinite(before).all(1).sum()),
                  calibration_indices=indices)
    prior_equalization = source.get('equalization') or {}
    gains = {row['block']: row for row in prior_equalization.get('blocks', [])}
    equalization = {'blocks': [dict(block=i,
                                  dw_gain=gains.get(i, {}).get('dw_gain', 1.)*report['dw_gain'],
                                  gate_gain=gains.get(i, {}).get('gate_gain', 1.)*report['gate_gain'])
                              for i in range(len(model.blocks))],
                    'source_equalization': prior_equalization, 'scale_rebase': report}
    a.output.mkdir(parents=True)
    payload = {**source, **model.export_metadata(), 'state_dict': cpu_state(model),
               'equalization': equalization, 'scale_rebase': report}
    atomic_save(payload, a.output/'student_final.pt')
    restored, _ = load_checkpoint(a.output/'student_final.pt')
    restored.to(a.device).eval()
    torch.testing.assert_close(restored(images), before, atol=0, rtol=0, equal_nan=True)
    report['strict_reload_embedding_max_abs_difference'] = 0.
    (a.output/'scale_rebase.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
