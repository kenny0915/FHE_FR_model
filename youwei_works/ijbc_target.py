"""Assess the agreed full-IJB-C target with a bounded invalid-source allowance."""
import argparse
import json
from pathlib import Path


def assess(report, minimum_tar=96., far=1e-4, maximum_invalid_sources=49,
           required_weight_scale_bits=None, require_qat=True, require_unweighted_skip=False):
    counts = report['counts']
    invalid = counts['invalid_sources']
    points = (report['tar_at_far'] if report['valid_unmodified_embeddings'] else
              report['zero_invalid_source_diagnostic_tar_at_far']) or {}
    point = points.get(str(far), {})
    tar, actual_far = point.get('tar_percent'), point.get('actual_far')
    checks = {
        'complete_full_ijbc': report.get('complete') is True and report.get('target') == 'IJBC'
        and counts['source_images'] == 469375 and counts['augmented_embeddings'] == 938750
        and report['pairs'] == 15658489,
        'qat_enabled': report.get('qat_enabled') is True,
        'invalid_sources_within_allowance': 0 <= invalid <= maximum_invalid_sources,
        'nonfinite_sources_within_allowance': 0 <= counts['sources_with_nonfinite_view'] <= maximum_invalid_sources,
        'no_zero_templates': report['zero_templates'] == 0,
        'tar_at_least_target': tar is not None and minimum_tar <= tar <= 100,
        'actual_far_within_target': actual_far is not None and 0 <= actual_far <= far,
    }
    if not require_qat:
        checks.pop('qat_enabled')
        checks['floating_recovery'] = report.get('qat_enabled') is False
    if require_unweighted_skip:
        checks['unweighted_skip'] = (report.get('skip_mode') == 'current_plus_previous'
                                     and report.get('skip_parameters') is False)
    if required_weight_scale_bits is not None:
        if report.get('skip_mode') == 'current_plus_previous':
            ledger = report.get('budget') or {}
            bits = [ledger.get(name+'_bits') for name in ('dw', 'pw1', 'pw2')]
            checks['three_factor_shared_scale_budget'] = (
                all(type(value) is int and value >= 0 for value in bits)
                and sum(bits) == required_weight_scale_bits == ledger.get('total_bits'))
            checks['skip_is_fixed_addition'] = report.get('skip_parameters') is False
        else:
            _assess_weighted_budget(report, checks, required_weight_scale_bits)
    return {'target_achieved': all(checks.values()), 'checks': checks,
            'minimum_tar_percent': minimum_tar, 'requested_far': far,
            'required_weight_scale_bits': required_weight_scale_bits,
            'require_qat': require_qat, 'require_unweighted_skip': require_unweighted_skip,
            'maximum_invalid_sources_inclusive': maximum_invalid_sources,
            'tar_percent': tar, 'actual_far': actual_far, 'invalid_sources': invalid,
            'nonfinite_augmented_embeddings': counts['nonfinite_augmented_embeddings'],
            'scoring_policy': 'zero entire invalid source contribution; retain all official templates/pairs',
            'checkpoint_sha256': report['checkpoint_sha256']}


def _assess_weighted_budget(report, checks, required_weight_scale_bits):
    ledger = report.get('weighted_scale_budget') or {}
    bits = [ledger.get(name+'_bits') for name in ('skip', 'dw', 'pw1', 'pw2')]
    valid_bits = all(type(value) is int and value >= 0 for value in bits)
    policy, budget = report.get('folded_policy') or {}, report.get('budget') or {}
    checks['four_factor_shared_scale_budget'] = (valid_bits
        and sum(bits) == required_weight_scale_bits == ledger.get('total_bits'))
    if report.get('model_format', report.get('format')) == 'youwei-cyclic-encoded-skip-qat-v1':
        policy = report.get('encoding_policy') or {}
        folded = policy.get('folded_dw')
        expected_mode = 'encoded_vector_skip_folded_dw' if folded else 'encoded_vector_skip_then_dw'
        checks['encoded_skip_policy_matches_budget'] = (valid_bits
            and required_weight_scale_bits == 32 and type(folded) is bool
            and report.get('skip_mode') == expected_mode and report.get('skip_parameters') is True
            and all(policy.get(n+'_bits') == bits[i] for i,n in enumerate(('skip','dw','pw1','pw2')))
            and budget.get('dw_bits') == bits[0]+bits[1] and budget.get('total_bits') == 32
            and budget.get('pw1_bits') == bits[2] and budget.get('pw2_bits') == bits[3])
        scope = report.get('encoding_scope') or {}
        checks['trunk_bias_encoding_enabled'] = ('trunk.biases' in scope.get('covered',[])
            and type(policy.get('bias_bits')) is int and 1 <= policy['bias_bits'] <= 40
            and scope.get('bias_message_scale_bits') == policy['bias_bits'])
        return
    if report.get('skip_mode') in ('weighted_sum_then_dw', 'block_dyadic_weighted_sum_then_dw'):
        policy = report.get('weighted_sum_policy') or {}
        schedule = report.get('scheme3') or {}
        checks['serial_weighted_sum_dw_scales_match_budget'] = (valid_bits
            and report.get('skip_parameters') is True
            and policy.get('skip_bits') == bits[0] and budget.get('dw_bits') == bits[0]+bits[1]
            and budget.get('pw1_bits') == bits[2] and budget.get('pw2_bits') == bits[3]
            and budget.get('total_bits') == required_weight_scale_bits)
        checks['scheme3_residual_cutpoints'] = (
            schedule.get('cut_after_residual_blocks') == list(range(1, 24, 3))
            and schedule.get('bts_operands') == ['current_residual', 'previous_residual']
            and schedule.get('s2c_input_level') == 3 and schedule.get('post_bts_compute_level') == 9)
        if report.get('skip_mode') == 'block_dyadic_weighted_sum_then_dw':
            dyadic = report.get('dyadic_skip_policy') or {}
            values = report.get('block_skip_scalars') or []
            checks['two_shared_dyadic_scalars_per_block'] = (
                valid_bits and dyadic.get('parameters_per_block') == 2
                and dyadic.get('denominator_bits') == bits[0]
                and dyadic.get('active_during_floating_recovery') is True
                and len(values) == 24 and [r.get('block') for r in values] == list(range(24))
                and all(type(r.get(n+'_numerator')) is int
                        and r.get(n) == r[n+'_numerator']/2**bits[0]
                        for r in values for n in ('current', 'previous')))
        return
    checks['folded_scales_match_four_factor_budget'] = (valid_bits
        and policy.get('dw_bits') == bits[0]+bits[1] and policy.get('skip_bits') == bits[0]
        and budget.get('pw1_bits') == bits[2] and budget.get('pw2_bits') == bits[3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weight-scale-bits', type=int)
    parser.add_argument('--floating-recovery', action='store_true')
    parser.add_argument('--require-unweighted-skip', action='store_true')
    parser.add_argument('--require-pass', action='store_true', help='exit3 after writing a failed target report')
    args = parser.parse_args()
    result = assess(json.loads(args.report.read_text()), required_weight_scale_bits=args.weight_scale_bits,
                    require_qat=not args.floating_recovery, require_unweighted_skip=args.require_unweighted_skip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, allow_nan=False))
    if args.require_pass and not result['target_achieved']:
        raise SystemExit(3)


if __name__ == '__main__':
    main()
