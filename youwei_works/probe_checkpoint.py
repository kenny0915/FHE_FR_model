"""Small real-checkpoint probe; synthetic inputs measure integrity, not accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from youwei_works.cyclic_model import load_checkpoint
from youwei_works.iresnet_iso import IResNetIso


def describe(tensor):
    finite = torch.isfinite(tensor)
    return {'shape': list(tensor.shape), 'nonfinite_values': int((~finite).sum()),
            'max_abs': float(tensor[finite].abs().max()) if finite.any() else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('youwei_works/student_final.pt'))
    p.add_argument('--output', type=Path, default=Path('outputs/youwei_checkpoint_probe.json'))
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    teacher = IResNetIso(arch_config=checkpoint['arch_config']).eval()
    teacher.load_state_dict(checkpoint['state_dict'], strict=True)
    model, _ = load_checkpoint(a.checkpoint, qat_enabled=False)
    model.eval()
    images = torch.rand(1, 3, 112, 112)*2-1
    peaks = {}
    hooks = [b.register_forward_hook(lambda m, i, o, n=n: peaks.__setitem__(str(n), describe(o)))
             for n, b in enumerate(model.blocks)]
    report = {'checkpoint_sha256': hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
              'arch_config': checkpoint['arch_config'], 'step': checkpoint.get('step'),
              'input': 'one seeded synthetic RGB image in [-1,1]; not face accuracy',
              'strict_load': True, 'metadata': model.export_metadata()}
    with torch.no_grad():
        baseline = teacher(images)
        report['original'] = describe(baseline)
        for enabled, name in ((False, 'cyclic64'), (True, 'cyclic64_qat')):
            model.set_qat(enabled)
            value = model(images)
            report[name] = {**describe(value), 'blocks': dict(peaks)}
            if torch.isfinite(baseline).all() and torch.isfinite(value).all():
                report[name]['cosine_to_original'] = float(F.cosine_similarity(baseline, value).mean())
                report[name]['relative_l2_to_original'] = float((baseline-value).norm()/baseline.norm().clamp_min(1e-12))
        report['dw_shapes'] = [list(b.dw.weight.shape) for b in model.blocks]
    for h in hooks:
        h.remove()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('metadata', 'dw_shapes')}, indent=2))


if __name__ == '__main__':
    main()
