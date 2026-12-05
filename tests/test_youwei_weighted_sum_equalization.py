import copy

import pytest
import torch

from youwei_works.cyclic_model import CyclicQATNet, load_checkpoint
from youwei_works.fft_qat import ScaleBudget
from youwei_works.quant_equalization import (
    clip_coordinate_grad_norm_, optimizer_groups, rescale_product_branch,
)
from youwei_works.search_weighted_sum_equalization import (
    compose_equalization, embedding_comparison, equalization_candidates,
    reciprocal_candidates, select_reciprocal_gain, weight_stats,
)
from youwei_works.weighted_sum_qat import WeightedSumPolicy, WeightedSumQATNet

torch.set_num_threads(1)


def model():
    torch.manual_seed(82)
    original = CyclicQATNet(arch_config='c8d1p16k3bs',
                            budget=ScaleBudget(2, 20, 6, 28), qat_enabled=False).eval()
    return WeightedSumQATNet.from_model(original, WeightedSumPolicy()).double().eval()


def test_reciprocal_rescaling_preserves_nonlinear_function_bias_and_input_gradient():
    m = model()
    block = m.blocks[0]
    with torch.no_grad():
        block.bn3.weight.fill_(1)
        block.bn1.bias.uniform_(-.2, .2)
        block.bn2.bias.uniform_(-.3, .3)
        block.bn3.bias.uniform_(-.1, .1)
        block.s1.uniform_(-.2, .2)
    x = torch.randn(2, 8, 8, 8, dtype=torch.float64, requires_grad=True)
    previous = torch.randn_like(x)
    before = block(x, previous)
    gradient = torch.autograd.grad(before.square().sum(), x)[0]
    rescale_product_branch(block, 256., 1/256.)
    after = block(x, previous)
    torch.testing.assert_close(after, before, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(after.square().sum(), x)[0], gradient, atol=0, rtol=0)


def test_deployment_calibration_reduces_zero_dw_masks_and_output_error_without_mutation():
    m = model()
    block = m.blocks[0]
    with torch.no_grad():
        block.dw.weight.zero_()
        block.dw.weight[:, 0] = .02
        block.pw1.weight.copy_(50*torch.eye(8, dtype=torch.float64)[:, :, None, None])
        block.pw2.weight.copy_(3.5*torch.eye(8, dtype=torch.float64)[:, :, None, None])
        block.bn3.weight.fill_(1)
        block.s1.fill_(.125)
    rescale_product_branch(block, 1/256., 256.)
    x, prev = torch.randn(4, 8, 8, 8, dtype=torch.float64), torch.randn(4, 8, 8, 8, dtype=torch.float64)
    target = block(x, prev).detach()
    saved = copy.deepcopy(block.state_dict())
    report = select_reciprocal_gain(block, x, prev, target, max_power=8)
    assert report['teacher_nmse'] < report['initial_teacher_nmse']
    assert report['weights_after']['dw']['zero_masks'] < report['weights_before']['dw']['zero_masks']
    for skip in ('skip.s0', 'skip.s1'):
        assert report['weights_after'][skip] == report['weights_before'][skip]
        assert report['weights_after'][skip]['scale'] == 256
    assert report['product_range_gain'] == 1
    assert report['floating_max_abs_difference'] == 0
    for name, value in saved.items():
        torch.testing.assert_close(block.state_dict()[name], value, atol=0, rtol=0)
    assert m.export_metadata()['weighted_scale_budget'] == dict(
        skip_bits=8, dw_bits=12, pw1_bits=6, pw2_bits=2, total_bits=28)


@pytest.mark.parametrize('gate_gain', [1/16., 1.])
def test_composed_optimizer_coordinates_match_reference_after_adamw_step(gate_gain):
    reference = model()
    with torch.no_grad():
        reference.blocks[0].bn3.weight.fill_(1)
    transformed = copy.deepcopy(reference)
    parent = {'blocks': [{'block': 0, 'dw_gain': .125, 'gate_gain': .25}]}
    selection = [{'block': 0, 'dw_gain': 16., 'gate_gain': gate_gain}]
    rescale_product_branch(transformed.blocks[0], .125, .25)
    rescale_product_branch(transformed.blocks[0], 16., gate_gain)
    merged = compose_equalization(parent, selection)
    assert merged['blocks'] == [{'block': 0, 'dw_gain': 2., 'gate_gain': .25*gate_gain}]
    x = torch.randn(2, 3, 112, 112, dtype=torch.float64)
    for m, info in ((reference, None), (transformed, merged)):
        groups = optimizer_groups(m, 1e-5, info)
        optimizer = torch.optim.AdamW(groups, lr=1e-5)
        m(x).square().mean().backward()
        clip_coordinate_grad_norm_(groups, .01)
        optimizer.step()
    torch.testing.assert_close(transformed(x), reference(x), atol=1e-10, rtol=1e-10)


def test_reciprocal_bounds_and_invalid_embedding_diagnostics():
    assert reciprocal_candidates(4)[-1] == (16., 1/16.)
    with pytest.raises(ValueError):
        reciprocal_candidates(17)
    output = torch.tensor([[1., 0.], [0., 0.], [float('nan'), 0.]])
    report = embedding_comparison(output, torch.ones_like(output))
    assert report['invalid_images'] == 2
    assert report['mean_cosine_to_teacher_on_valid'] == pytest.approx(2**-.5)


def test_joint_equalization_includes_identity_and_reciprocal_candidates():
    candidates = equalization_candidates(4, [-4, 4, 4])
    assert len(candidates) == 15
    assert (1., 1.) in candidates
    assert (16., 1.) in candidates
    assert (16., 1/256.) in candidates
    assert set(reciprocal_candidates(4)).issubset(candidates)
    for powers in ([], [5], [-5], [True], [0.5]):
        with pytest.raises(ValueError):
            equalization_candidates(4, powers)


def test_joint_selection_tracks_identity_baseline_and_product_range():
    m = model()
    block = m.blocks[0]
    with torch.no_grad():
        block.bn3.weight.fill_(1)
    x = torch.randn(2, 8, 8, 8, dtype=torch.float64)
    previous = torch.randn_like(x)
    target = block(x, previous).detach()
    report = select_reciprocal_gain(block, x, previous, target, max_power=3,
                                   product_powers=[-2, 2])
    identity = next(row for row in report['candidates']
                    if row['dw_gain'] == row['gate_gain'] == 1.)
    assert report['initial_teacher_nmse'] == identity['teacher_nmse']
    assert report['teacher_nmse'] <= identity['teacher_nmse']
    assert report['product_range_gain'] in (.25, 1., 4.)
    assert report['floating_max_abs_difference'] == 0


@pytest.mark.parametrize('magnitude,factor', [(1e30, 8.), (1e38, 1e8)])
def test_coordinate_clip_handles_large_finite_fp32_gradients(magnitude, factor):
    p = torch.nn.Parameter(torch.ones(2))
    p.grad = torch.full_like(p, magnitude)
    assert not torch.isfinite(p.grad.norm())
    groups = [{'params': [p], 'lr_multiplier': factor}]
    norm = clip_coordinate_grad_norm_(groups, max_norm=5.)
    assert torch.isfinite(norm)
    assert norm.dtype == torch.float64
    assert float(p.grad.double().norm()*factor) == pytest.approx(5., rel=1e-6)


@pytest.mark.parametrize('invalid', [float('inf'), float('nan')])
def test_coordinate_clip_never_modifies_truly_nonfinite_gradients(invalid):
    p, q = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(1))
    p.grad, q.grad = torch.tensor([1., invalid]), torch.tensor([2.])
    groups = [{'params': [p, q]}]
    saved = p.grad.clone()
    assert not torch.isfinite(clip_coordinate_grad_norm_(groups, error_if_nonfinite=False))
    torch.testing.assert_close(p.grad, saved, equal_nan=True)
    torch.testing.assert_close(q.grad, torch.tensor([2.]))
    with pytest.raises(FloatingPointError):
        clip_coordinate_grad_norm_(groups)
