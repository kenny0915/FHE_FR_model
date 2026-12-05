import copy

import pytest
import torch

from youwei_works.cyclic_model import CyclicQATNet
from youwei_works.fft_qat import ScaleBudget
from youwei_works.progressive_recovery import teacher_features
from youwei_works.state_gauge import (
    FORMAT, StateGaugeAdamW, apply_channel_state_gauge_, gauge_teacher_states, parameter_factors, saved_gains,
)


torch.set_num_threads(1)


def source():
    torch.manual_seed(92)
    model = CyclicQATNet(arch_config='c8d3p16k3bs', budget=ScaleBudget(2, 20, 6, 28), qat_enabled=False).double().eval()
    with torch.no_grad():
        for block in model.blocks:
            block.s0.uniform_(.7, 1.3)
            block.s1.uniform_(-.2, .1)
            block.bn1.bias.uniform_(-.1, .1)
            block.bn2.bias.uniform_(-.1, .1)
            block.bn3.weight.fill_(.2)
            block.bn3.bias.uniform_(-.1, .1)
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.running_mean.uniform_(-.1, .1)
    return model


def gains():
    return torch.cat((torch.ones(1, 8), torch.linspace(.3, 3., 24).reshape(3, 8))).double()


def test_vector_state_gauge_preserves_full_embeddings_and_every_teacher_state():
    original = source()
    model = apply_channel_state_gauge_(copy.deepcopy(original), gains())
    image = torch.randn(2, 3, 112, 112, dtype=torch.float64)
    expected, states = teacher_features(original, image)
    actual, transformed = teacher_features(model, image)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for target, actual_state in zip(gauge_teacher_states(states, gains()), transformed):
        torch.testing.assert_close(actual_state, target, atol=1e-10, rtol=1e-10)
    assert all(torch.equal(a.dw.weight, b.dw.weight) for a, b in zip(original.blocks, model.blocks))


def test_feature_distillation_loss_is_measured_in_original_coordinates_after_gauge():
    from youwei_works.progressive_recovery import ProgressiveStudent
    teacher = source()
    student = copy.deepcopy(teacher)
    with torch.no_grad(): student.blocks[0].pw2.weight.mul_(1.05)
    gauged = apply_channel_state_gauge_(copy.deepcopy(student), gains())
    image = torch.randn(2, 3, 112, 112, dtype=torch.float64)
    _, states = teacher_features(teacher, image)
    expected, losses, _ = ProgressiveStudent(student)(image, states, 1.)
    actual, gauged_losses, _ = ProgressiveStudent(gauged, feature_state_gains=gains())(
        image, gauge_teacher_states(states, gains()), 1.)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(gauged_losses, losses, atol=1e-10, rtol=1e-10)
    assert float(losses.sum()) > 0


def test_two_scalar_model_is_exact_when_transformed_previous_skip_is_shared():
    from youwei_works.dyadic_skip import DyadicSkipQATNet
    from youwei_works.initialize_state_gauge import choose_gains
    from youwei_works.weighted_sum_qat import WeightedSumPolicy
    original = source()
    chosen, _, rows = choose_gains(original, 3, .01, 100.)
    assert not any(row['clipped_channels'] for row in rows)
    with torch.no_grad():
        for i, block in enumerate(original.blocks):
            block.s1.copy_((0. if i == 0 else -.125)*chosen[max(0, i-1)]/chosen[i+1])
    gauged = apply_channel_state_gauge_(copy.deepcopy(original), chosen)
    shared = DyadicSkipQATNet.from_model(gauged, WeightedSumPolicy(3)).eval()
    image = torch.randn(2, 3, 112, 112, dtype=torch.float64)
    torch.testing.assert_close(shared(image), original(image), atol=1e-10, rtol=1e-10)
    assert all(block.s0.numel() == block.s1.numel() == 1 for block in shared.blocks)


def test_gauge_metadata_rejects_invalid_gains_and_qat_equivalence_claim():
    model = source()
    assert saved_gains(model, {}) is None
    torch.testing.assert_close(saved_gains(model, {'state_equalization': {'format': FORMAT, 'gains': gains()}}), gains())
    with pytest.raises(ValueError):
        saved_gains(model, {'state_equalization': {'format': 'unknown', 'gains': gains()}})
    bad = gains(); bad[0, 0] = .9
    with pytest.raises(ValueError):
        apply_channel_state_gauge_(model, bad)
    model.set_qat(True)
    with pytest.raises(ValueError, match='disabled'):
        apply_channel_state_gauge_(model, gains())


def test_shadow_adam_matches_canonical_updates_and_zero_lr_preserves_materialized_parameters():
    model = apply_channel_state_gauge_(source(), gains())
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.blocks[0].bn1.bias.requires_grad_(True)
    before = model.blocks[0].bn1.bias.detach().clone()
    factor = parameter_factors(model, gains())['blocks.0.bn1.bias']
    canonical = torch.nn.Parameter(before/factor)
    reference = torch.optim.AdamW([canonical], lr=.001, weight_decay=1e-5)
    optimizer = StateGaugeAdamW(model, .001, None, gains())
    initial = canonical.detach().clone()
    for step in range(3):
        optimizer.zero_grad(); reference.zero_grad()
        gradient = torch.linspace(.1, .8, 8, dtype=torch.float64)*(step+1)
        model.blocks[0].bn1.bias.grad = gradient.clone()
        canonical.grad = gradient*factor
        optimizer.clip_coordinate_grad_norm_(max_norm=1e6)
        reference.step(); optimizer.step()
        torch.testing.assert_close(model.blocks[0].bn1.bias, before+(canonical-initial)*factor, atol=1e-12, rtol=1e-12)
    for group in optimizer.param_groups: group['lr'] = 0.
    unchanged = model.blocks[0].bn1.bias.detach().clone()
    optimizer.zero_grad(); model.blocks[0].bn1.bias.grad = torch.ones_like(unchanged)
    optimizer.clip_coordinate_grad_norm_(); optimizer.step()
    torch.testing.assert_close(model.blocks[0].bn1.bias, unchanged, atol=0, rtol=0)
    assert 'state_gauge_masters' in optimizer.state_dict()


def test_gauge_clip_composes_uniform_equalization_and_nonfinite_skip_leaves_model_unchanged():
    model = apply_channel_state_gauge_(source(), gains())
    for parameter in model.parameters(): parameter.requires_grad_(False)
    parameter = model.blocks[0].bn2.bias
    parameter.requires_grad_(True)
    optimizer = StateGaugeAdamW(model, .01, {'blocks': [{'block': 0, 'dw_gain': 4., 'gate_gain': .25}]}, gains())
    parameter.grad = torch.ones_like(parameter)*100
    expected = (parameter.grad*gains()[1].reciprocal()).norm()*.25
    torch.testing.assert_close(optimizer.clip_coordinate_grad_norm_(), expected)
    assert optimizer.entries[0]['master'].grad.norm()*.25 <= 5.
    before = parameter.detach().clone(); optimizer.zero_grad(); parameter.grad = torch.full_like(parameter, float('inf'))
    assert not torch.isfinite(optimizer.clip_coordinate_grad_norm_(error_if_nonfinite=False))
    torch.testing.assert_close(parameter, before, atol=0, rtol=0)
    assert optimizer.entries[0]['master'].grad is None


def test_gauge_choice_has_bounded_positive_gains_and_dyadic_current_priors():
    from youwei_works.initialize_state_gauge import choose_gains
    model = source()
    chosen, priors, rows = choose_gains(model, 3, .5, 2.)
    assert chosen.shape == (4, 8) and (chosen >= .5).all() and (chosen <= 2).all()
    assert all(value*8 == round(value*8) for value in priors) and len(rows) == 3
    with torch.no_grad(): model.blocks[0].s0[0] = 0
    with pytest.raises(ValueError, match='positive source'):
        choose_gains(model, 3)


def test_floating_vector_conversion_removes_folded_policy_and_disables_saved_qat():
    from youwei_works.folded_qat import FoldedPolicy, FoldedQATNet
    from youwei_works.initialize_state_gauge import floating_vector_model
    original = source().float()
    folded = FoldedQATNet.from_model(copy.deepcopy(original), FoldedPolicy())
    folded.set_qat(True)
    vector = floating_vector_model(folded)
    assert not vector.qat_enabled and '_folded_spec' not in vector.state_dict()
    image = torch.randn(2, 3, 112, 112)
    torch.testing.assert_close(vector(image), original(image), atol=0, rtol=0)


def test_smoke_gate_accepts_finite_updated_shadow_model_and_rejects_corruption():
    from youwei_works.audit_state_gauge_smoke import audit
    initial = {'state_equalization': {'gains': torch.ones(2, 3)},
               'state_dict': {'conv1.weight': torch.ones(2), 'blocks.0.bn1.bias': torch.ones(3),
                              'blocks.0.bn1.running_mean': torch.zeros(3),
                              'blocks.0.s0': torch.ones(1), 'blocks.0.s1': torch.zeros(1)}}
    checkpoint = copy.deepcopy(initial)
    checkpoint.update(step=2, config={'channel_state_gauge_optimizer': True}, qat_enabled=False,
                      weighted_scale_budget=dict(skip_bits=3,dw_bits=17,pw1_bits=6,pw2_bits=2,total_bits=28))
    checkpoint['state_dict']['blocks.0.bn1.bias'] += .01
    last = {'optimizer': {'state_gauge_masters': {'blocks.0.bn1.bias': {'master':torch.ones(3)}}}}
    status = {'steps':2,'skipped_gradient_batches':0}
    assert audit(initial, checkpoint, last, status)['passed']
    bad = copy.deepcopy(checkpoint); bad['state_dict']['blocks.0.bn1.bias'][0] = float('inf')
    with pytest.raises(ValueError, match='nonfinite parameters'): audit(initial, bad, last, status)
    bad = copy.deepcopy(checkpoint); bad['state_dict']['conv1.weight'] += 1
    with pytest.raises(ValueError, match='frozen stem'): audit(initial, bad, last, status)
    with pytest.raises(ValueError, match='shadow masters'): audit(initial, checkpoint, {}, status)
