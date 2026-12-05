"""Gate full recovery on actual DDP smoke checkpoint and optimizer invariants."""
import argparse
import json
from pathlib import Path

import torch


def audit(initial, checkpoint, last, status):
    if checkpoint.get('step') != 2 or status.get('steps') != 2:
        raise ValueError('two completed smoke optimizer updates required')
    if checkpoint.get('config', {}).get('channel_state_gauge_optimizer') is not True:
        raise ValueError('smoke did not exercise the channel-gauge optimizer')
    if checkpoint.get('qat_enabled') is not False or checkpoint['weighted_scale_budget'] != {
            'skip_bits': 3, 'dw_bits': 17, 'pw1_bits': 6, 'pw2_bits': 2, 'total_bits': 28}:
        raise ValueError('smoke must use the floating-recovery deployment scalar policy')
    if not torch.equal(initial['state_equalization']['gains'], checkpoint['state_equalization']['gains']):
        raise ValueError('smoke changed the prescribed channel-state coordinate system')
    before, after = initial['state_dict'], checkpoint['state_dict']
    if before.keys() != after.keys() or any(not torch.isfinite(v).all() for v in after.values() if v.is_floating_point()):
        raise ValueError('smoke changed backbone schema or produced nonfinite parameters')
    if any(v.numel() != 1 for name, v in after.items() if name.endswith(('.s0', '.s1'))):
        raise ValueError('smoke backbone must contain only shared scalar skips')
    fixed = [name for name in before if name.endswith(('.running_mean', '.running_var', '.num_batches_tracked'))
             or name.startswith(('conv1.', 'bn1.'))]
    if any(not torch.equal(before[name], after[name]) for name in fixed):
        raise ValueError('smoke changed frozen stem or gauged BN population buffers')
    changed = [name for name in before if not torch.equal(before[name], after[name])]
    if not changed:
        raise ValueError('smoke performed no materialized parameter update')
    shadows = last.get('optimizer', {}).get('state_gauge_masters')
    if not shadows or any(not torch.isfinite(v).all() for row in shadows.values() for v in row.values()):
        raise ValueError('missing or nonfinite canonical optimizer shadow masters')
    if status.get('skipped_gradient_batches') != 0:
        raise ValueError('smoke encountered a nonfinite gradient batch')
    return {'passed': True, 'steps': 2, 'changed_parameter_tensors': len(changed),
            'shadow_parameter_tensors': len(shadows), 'all_materialized_and_shadow_tensors_finite': True,
            'frozen_stem_and_gauged_bn_buffers_unchanged': True, 'backbone_schema_unchanged': True,
            'scope': 'training integration only; scalar endpoint accuracy has not recovered yet'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', type=Path, required=True)
    p.add_argument('--smoke', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    load = lambda path: torch.load(path, map_location='cpu', weights_only=True)
    report = audit(load(a.init), load(a.smoke/'student_final.pt'), load(a.smoke/'last.pt'),
                   json.loads((a.smoke/'status.json').read_text()))
    (a.smoke/'integration_invariants.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
