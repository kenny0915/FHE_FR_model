import copy

import pytest
import torch

from youwei_works.cyclic_model import CyclicQATNet, load_checkpoint
from youwei_works.dyadic_skip import DyadicSkipQATNet, dyadic_value
from youwei_works.fft_qat import CKKSChannelCodec, ScaleBudget, packed_pointwise
from youwei_works.ijbc_target import assess
from youwei_works.initialize_dyadic_skip import fit_dyadic_pair
from youwei_works.progressive_recovery import ProgressiveStudent, teacher_features
from youwei_works.quant_equalization import optimizer_groups
from youwei_works.verify_integer_export import verify
from youwei_works.weighted_sum_qat import WeightedSumPolicy, scheme3_ledger

torch.set_num_threads(1)


def source(depth=2):
    torch.manual_seed(39)
    m = CyclicQATNet(arch_config=f'c8d{depth}p16k3bs', budget=ScaleBudget(2, 20, 6, 28),
                     qat_enabled=False).double().eval()
    with torch.no_grad():
        for b in m.blocks:
            b.s0.copy_(torch.linspace(.8, 1.2, 8))
            b.s1.copy_(torch.linspace(-.12, .38, 8))
            b.bn3.weight.fill_(1)
            b.pw2.weight.copy_(3.5*torch.eye(8, dtype=torch.float64)[:, :, None, None])
    return m


@pytest.mark.parametrize('bits', [3, 4, 8])
def test_block_has_two_scalars_and_shared_m_used_by_one_dw_and_residual(bits):
    m = DyadicSkipQATNet.from_model(source(), WeightedSumPolicy(bits)).eval()
    b = m.blocks[1]
    assert b.s0.shape == b.s1.shape == (1,)
    assert sum(p.numel() for name, p in m.named_parameters() if name.endswith(('.s0', '.s1'))) == 4
    x, prev = torch.randn(3, 8, 8, 8, dtype=torch.float64), torch.randn(3, 8, 8, 8, dtype=torch.float64)
    with torch.no_grad():
        b.s0.fill_(.803)
        b.s1.fill_(-.103)
    m.set_qat(True)
    a, c = b.scalar_values()
    weighted = a*x+c*prev
    params = b.effective_parameters()
    dw, bias = params['dw']
    u = b.dw(weighted, CKKSChannelCodec.quantize(dw.T, 2**(20-bits)).T, bias)
    g = packed_pointwise(u, *params['pw1'], 2**6, True)
    expected = weighted+packed_pointwise(u*g, *params['pw2'], 2**2, True)
    calls = []
    hook = b.dw.register_forward_hook(lambda *_: calls.append(True))
    actual = b(x, prev)
    hook.remove()
    assert len(calls) == 1
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in (b.s0, b.s1, b.dw.weight))
    assert m.export_metadata()['weighted_scale_budget'] == dict(
        skip_bits=bits, dw_bits=20-bits, pw1_bits=6, pw2_bits=2, total_bits=28)


def test_dyadic_projection_is_active_before_weight_qat_and_uses_half_away_rounding():
    x = torch.tensor([.5/16, -.5/16, 1.49/16, -1.5/16], dtype=torch.float64, requires_grad=True)
    y = dyadic_value(x, 4)
    torch.testing.assert_close(y, torch.tensor([1., -1., 1., -2.], dtype=torch.float64)/16, atol=0, rtol=0)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x), atol=0, rtol=0)
    m = DyadicSkipQATNet.from_model(source(), WeightedSumPolicy(4))
    with torch.no_grad():
        m.blocks[0].s0.fill_(.803)
    assert not m.qat_enabled
    assert float(m.blocks[0].encoded_slots()['skip.s0'][0][0, 0]) == 13/16
    m.train().set_training_extra_bits(8)
    assert float(m.blocks[0].encoded_slots(8)['skip.s0'][0][0, 0]) == 13/16


@pytest.mark.parametrize('channels', [8, 512])
@pytest.mark.parametrize('bits', [3, 4, 8])
def test_constant_dyadic_masks_encode_exactly_as_one_dc_integer(channels, bits):
    for numerator in [0, -9, 13, 257]:
        slots = torch.full((1, channels), numerator/2**bits, dtype=torch.float64)
        payload = CKKSChannelCodec.integer_payload(slots, 2**bits)
        assert int(payload['coefficients'][0, 0]) == numerator
        assert torch.count_nonzero(payload['coefficients'][:, 1:]) == 0
        assert payload['max_slot_error'] == payload['max_imaginary_error'] == 0


def test_conversion_precision_change_preserves_source_inference_scalars():
    m = DyadicSkipQATNet.from_model(source(), WeightedSumPolicy(4))
    with torch.no_grad():
        m.blocks[0].s0.fill_(.803)
    finer = DyadicSkipQATNet.from_model(m, WeightedSumPolicy(8))
    image = torch.randn(2, 3, 112, 112, dtype=torch.float64)
    torch.testing.assert_close(m(image), finer(image), atol=0, rtol=0)
    assert float(finer.blocks[0].s0) == 13/16


def test_skip_transition_recovers_source_at_zero_and_export_forward_at_one():
    original = source()
    model = DyadicSkipQATNet.from_model(original, WeightedSumPolicy(4))
    anchors = [(b.s0.detach().clone(), b.s1.detach().clone()) for b in original.blocks]
    wrapper = ProgressiveStudent(model, skip_anchors=anchors)
    image = torch.randn(2, 3, 112, 112, dtype=torch.float64)
    expected, states = teacher_features(original, image)
    result = wrapper(image, states, 1., 0.)[0]
    torch.testing.assert_close(result, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(wrapper(image, states, 1., 1.)[0], model(image), atol=0, rtol=0)
    assert all('anchor' not in name for name in model.state_dict())


def test_frozen_coarser_skip_transition_preserves_fine_source_at_zero():
    original = DyadicSkipQATNet.from_model(source(), WeightedSumPolicy(4)).eval()
    with torch.no_grad():
        for block in original.blocks:
            block.s0.fill_(17/16)
            block.s1.fill_(-3/16)
    original.freeze_skip_scalars()
    model = DyadicSkipQATNet.from_model(original, WeightedSumPolicy(3)).eval()
    model.freeze_skip_scalars()
    anchors = [(b.s0.detach().clone(), b.s1.detach().clone()) for b in original.blocks]
    wrapper = ProgressiveStudent(model, skip_anchors=anchors)
    image = torch.randn(2, 3, 112, 112, dtype=torch.float64)
    expected, states = teacher_features(original, image)
    torch.testing.assert_close(wrapper(image, states, 1., 0.)[0], expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(wrapper(image, states, 1., 1.)[0], model(image), atol=0, rtol=0)
    assert not torch.allclose(model(image), expected)
    assert all(not p.requires_grad for b in model.blocks for p in (b.s0, b.s1))


def test_dyadic_checkpoint_reload_and_exact_export_reject_tampering(tmp_path):
    model = DyadicSkipQATNet.from_model(source(), WeightedSumPolicy(4)).eval()
    model.set_qat(True)
    payload = model.integer_payload()
    report = verify(model, payload)
    assert report['passed'] and len(report['exact_dyadic_skip_masks']) == 4
    path = tmp_path/'model.pt'
    # Factory is FP32, matching deployment checkpoint dtype.
    model.float()
    checkpoint = {**model.export_metadata(), 'state_dict': model.state_dict()}
    torch.save(checkpoint, path)
    loaded, _ = load_checkpoint(path)
    image = torch.randn(2, 3, 112, 112)
    torch.testing.assert_close(loaded.eval()(image), model(image), atol=0, rtol=0)
    checkpoint['dyadic_skip_policy']['parameters_per_block'] = 512
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match='dyadic metadata'):
        load_checkpoint(path)
    bad = copy.deepcopy(payload)
    bad['layers']['blocks.0.skip.s0']['coefficients'][0, 1] = 1
    reference = DyadicSkipQATNet.from_model(source(), WeightedSumPolicy(4))
    reference.set_qat(True)
    with pytest.raises(ValueError):
        verify(reference, bad)


def test_activation_weighted_fit_recovers_known_dyadic_pair_and_handles_first_block():
    torch.manual_seed(63)
    x, prev = torch.randn(3, 8, 8, 8), torch.randn(3, 8, 8, 8)
    fitted = fit_dyadic_pair(x, prev, .5*x-.125*prev, 4, [.51, -.12])
    assert fitted['current'] == .5 and fitted['previous'] == -.125
    assert fitted['residual_input_nmse'] < 1e-12
    first = fit_dyadic_pair(x, None, .75*x, 4, [.7, .1])
    assert first['current'] == .75 and first['previous'] == 0


def test_target_rejects_nondyadic_values_or_channel_parameter_metadata():
    model = DyadicSkipQATNet.from_model(source(24), WeightedSumPolicy(4))
    model.set_qat(True)
    report = {**model.export_metadata(), 'scheme3': scheme3_ledger(24), 'target': 'IJBC',
              'complete': True, 'counts': {'source_images': 469375, 'augmented_embeddings': 938750,
                  'invalid_sources': 7, 'sources_with_nonfinite_view': 7, 'nonfinite_augmented_embeddings': 11},
              'pairs': 15658489, 'valid_unmodified_embeddings': False, 'zero_templates': 0,
              'tar_at_far': None, 'zero_invalid_source_diagnostic_tar_at_far': {
                  str(1e-4): {'tar_percent': 96.1, 'actual_far': .000099}}, 'checkpoint_sha256': 'fixture'}
    assert assess(report, required_weight_scale_bits=28)['target_achieved']
    report['block_skip_scalars'][0]['current'] += .00001
    assert not assess(report, required_weight_scale_bits=28)['target_achieved']


@pytest.mark.parametrize('qat', [False, True])
def test_freezing_dyadic_scalars_preserves_forward_and_excludes_them_from_optimizer(qat):
    model = DyadicSkipQATNet.from_model(source(), WeightedSumPolicy(4)).eval()
    model.set_qat(qat)
    with torch.no_grad():
        model.blocks[0].s0.fill_(.803)
        model.blocks[1].s1.fill_(-.103)
    image = torch.randn(2, 3, 112, 112, dtype=torch.float64)
    before = model(image).detach()
    model.freeze_skip_scalars()
    torch.testing.assert_close(model(image), before, atol=0, rtol=0)
    groups = optimizer_groups(model, 1e-5)
    optimized = {id(p) for group in groups for p in group['params']}
    model(image).square().mean().backward()
    for block in model.blocks:
        for parameter, value in zip((block.s0, block.s1), block.scalar_values()):
            assert not parameter.requires_grad and parameter.grad is None
            assert id(parameter) not in optimized
            torch.testing.assert_close(parameter, value, atol=0, rtol=0)
        assert block.dw.weight.grad is not None and torch.isfinite(block.dw.weight.grad).all()


def test_output_alignment_changes_only_existing_fc_and_preserves_integer_trunk():
    from controlled_degree2.calibrate_linear_head import fold_alignment
    model = DyadicSkipQATNet.from_model(source(), WeightedSumPolicy(4)).float().eval()
    model.set_qat(True)
    model.freeze_skip_scalars()
    original = copy.deepcopy(model)
    matrix = torch.eye(512)+torch.randn(512, 512)*.001
    bias = torch.randn(512)*.01
    images = torch.randn(2, 3, 112, 112)
    expected = original(images)@matrix.T+bias
    before = model.integer_payload()
    fold_alignment(model, matrix, bias)
    torch.testing.assert_close(model(images), expected, atol=2e-5, rtol=2e-5)
    changed = [n for n, v in model.state_dict().items() if not torch.equal(v, original.state_dict()[n])]
    assert set(changed) == {'fc.weight', 'fc.bias'}
    after = model.integer_payload()
    assert after['weighted_scale_budget'] == before['weighted_scale_budget']
    assert after['block_skip_scalars'] == before['block_skip_scalars']
    for name in before['layers']:
        assert torch.equal(before['layers'][name]['coefficients'], after['layers'][name]['coefficients'])


@pytest.mark.parametrize('cyclic', [False, True])
def test_alignment_teacher_preserves_spatial_or_saved_qat_forward(tmp_path, cyclic):
    from youwei_works.calibrate_dyadic_head import load_alignment_teacher
    from youwei_works.iresnet_iso import IResNetIso
    if cyclic:
        original = DyadicSkipQATNet.from_model(source(), WeightedSumPolicy(3)).float().eval()
        original.set_qat(True)
        payload = original.export_metadata()
    else:
        original = IResNetIso(arch_config='c8d2p16k3bs').eval()
        payload = dict(format='youwei-original-test', input_order='rgb',
                       arch_config=original.arch_config, qat_enabled=False)
    payload['state_dict'] = original.state_dict()
    path = tmp_path/'teacher.pt'
    torch.save(payload, path)
    loaded, metadata = load_alignment_teacher(path)
    loaded.eval()
    image = torch.randn(2, 3, 112, 112)
    torch.testing.assert_close(loaded(image), original(image), atol=0, rtol=0)
    assert hasattr(loaded, 'packed_side') == cyclic
    assert metadata['qat_enabled'] == cyclic
    payload['input_order'] = 'bgr'
    torch.save(payload, path)
    with pytest.raises(ValueError, match='RGB'):
        load_alignment_teacher(path)
