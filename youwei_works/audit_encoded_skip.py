"""Small integration and conditional-fallback gates for encoded-skip32 jobs."""
import argparse,hashlib,json
from pathlib import Path
import torch
from youwei_works.ijbc_target import assess


def fallback_needed(report, target, checkpoint):
    expected=assess(report,required_weight_scale_bits=32)
    if expected!=target or target['checkpoint_sha256']!=hashlib.sha256(checkpoint.read_bytes()).hexdigest():
        raise ValueError('parent target/report/checkpoint mismatch')
    if not expected['checks']['complete_full_ijbc'] or not expected['checks']['qat_enabled']:
        raise ValueError('full QAT IJB-C must finish before considering folded DW')
    tar=expected['tar_percent']
    if tar is None:raise ValueError('missing parent TAR')
    if tar>=96:
        if not expected['target_achieved']:
            raise ValueError('TAR reached96 but other checks failed; investigate instead of switching architecture')
        return False
    return True


def audit_smoke(initial, smoke, status):
    if smoke.get('step')!=2 or status.get('steps')!=2 or status.get('smoke_only') is not True:
        raise ValueError('two smoke-only optimizer updates required')
    if status.get('skipped_gradient_batches')!=0:
        raise ValueError('smoke encountered unsafe gradients')
    if initial['encoding_policy']!=smoke['encoding_policy'] or initial['weighted_scale_budget']!=smoke['weighted_scale_budget']:
        raise ValueError('smoke changed deployment encoding scales')
    a,b=initial['state_dict'],smoke['state_dict']
    if a.keys()!=b.keys() or any(not torch.isfinite(v).all() for v in b.values() if v.is_floating_point()):
        raise ValueError('smoke produced nonfinite state or changed schema')
    fixed=[n for n in a if not n.startswith('blocks.') or n.endswith(('.running_mean','.running_var','.num_batches_tracked'))]
    if any(not torch.equal(a[n],b[n]) for n in fixed):raise ValueError('frozen endpoints or BN buffers changed')
    changed=[n for n in a if not torch.equal(a[n],b[n])]
    if not any(n.endswith(('.s0','.s1')) for n in changed):raise ValueError('smoke did not update vector skips')
    return {'passed':True,'steps':2,'changed_parameter_tensors':len(changed),'skip_parameters_updated':True,
            'parameters_finite':True,'frozen_endpoints_and_bn_unchanged':True,'scope':'integration only, not target accuracy'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--init',type=Path,required=True);p.add_argument('--smoke',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    load=lambda path:torch.load(path,map_location='cpu',weights_only=True)
    report=audit_smoke(load(a.init),load(a.smoke/'student_final.pt'),json.loads((a.smoke/'status.json').read_text()))
    (a.smoke/'integration_invariants.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':main()
