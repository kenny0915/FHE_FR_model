from dataclasses import replace

import pytest
import torch

from youwei_works.cyclic_model import CyclicQATNet, load_checkpoint
from youwei_works.fft_qat import CKKSChannelCodec, ScaleBudget, packed_pointwise
from youwei_works.folded_qat import FoldedPolicy, FoldedQATNet, message_roundtrip
from youwei_works.ijbc_target import assess
from youwei_works.verify_integer_export import verify
from youwei_works.weighted_sum_qat import WeightedSumPolicy, WeightedSumQATNet, scheme3_ledger


def make_model(policy=WeightedSumPolicy()):
    source = CyclicQATNet(arch_config='c8d2p16k3bs', budget=ScaleBudget(2, 20, 6, 28))
    with torch.no_grad():
        for block in source.blocks:
            block.s0.copy_(torch.linspace(.81, 1.21, 8))
            block.s1.copy_(torch.linspace(.22, .43, 8))
            block.pw2.weight.copy_(3.5*torch.eye(8)[:, :, None, None])
    folded = FoldedQATNet.from_model(source, FoldedPolicy(20, 17, True, 0))
    return WeightedSumQATNet.from_model(folded, policy)


@pytest.mark.parametrize('proxy', [False, True])
def test_weighted_sum_is_shared_by_one_dw_and_residual(proxy):
    model = make_model(WeightedSumPolicy(8, proxy)).train()
    block = model.blocks[1]
    x, prev = torch.randn(2, 8, 8, 8), torch.randn(2, 8, 8, 8)
    w = [CKKSChannelCodec.quantize(s[None, :], 2**8).reshape(1, 8, 1, 1) for s in (block.s0, block.s1)]
    m = x*w[0] + prev*w[1]
    params = block.effective_parameters()
    dw, bias = params['dw']
    u = block.dw(m, CKKSChannelCodec.quantize(dw.T, 2**12).T, bias)
    pw1, pw1_bias = params['pw1']
    g = packed_pointwise(u, pw1, None if proxy else pw1_bias, 2**6, model.qat_enabled)
    scales = block.nominal_scales
    if proxy:
        g = message_roundtrip(g, 2**scales['pw1_log_scale'])
        g = g + pw1_bias[None, :, None, None]
        u = message_roundtrip(u, 2**scales['parallel_dw_log_scale'])
    product = u*g
    if proxy:
        product = message_roundtrip(product, 2**scales['activation_log_scale'])
    expected = m + packed_pointwise(product, *params['pw2'], 2**2, model.qat_enabled)
    called = []
    hook = block.dw.register_forward_hook(lambda *_: called.append(True))
    result = block(x, prev)
    hook.remove()
    assert len(called) == 1
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    result.square().mean().backward()
    assert all(w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0
               for w in (block.s0, block.s1, block.dw.weight))


def test_warmup_is_training_only_and_integer_export_roundtrips(tmp_path):
    model = make_model()
    image = torch.randn(1, 3, 112, 112)
    model.set_training_extra_bits(8)
    expected = model.eval()(image)
    exported = model.integer_payload()
    assert len(exported['layers']) == 10
    assert exported['layers']['blocks.0.dw']['scale'] == 2**12
    assert exported['layers']['blocks.0.skip.s0']['scale'] == 2**8
    model.train()
    assert not torch.equal(model(image), expected)
    assert model.integer_payload()['layers']['blocks.0.dw']['scale'] == 2**12
    path = tmp_path/'student.pt'
    checkpoint = {**model.export_metadata(), 'state_dict': model.state_dict()}
    torch.save(checkpoint, path)
    loaded, _ = load_checkpoint(path)
    torch.testing.assert_close(loaded.eval()(image), expected, atol=0, rtol=0)
    assert verify(loaded, exported)['passed']
    checkpoint['weighted_sum_policy'] = {'skip_bits': 7, 'rescale_proxy': False}
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match='weighted-sum metadata'):
        load_checkpoint(path)
    assert replace(loaded.weighted_sum_policy, skip_bits=7).dw_bits == 13


def test_scheme3_levels_and_cutpoints():
    ledger = scheme3_ledger(24)
    assert ledger['cut_after_residual_blocks'] == [1, 4, 7, 10, 13, 16, 19, 22]
    assert [r['dw_pw1_level'] for r in ledger['period']] == [9, 7, 5]
    assert [r['pw2_level'] for r in ledger['period']] == [7, 5, 3]
    assert ledger['period'][-1]['residual_log_scale'] == pytest.approx(65.696192863)


def test_ijbc_target_checks_serial_dw_budget_and_cut_location():
    report = {**make_model().export_metadata(), 'scheme3': scheme3_ledger(24),
              'target': 'IJBC', 'complete': True, 'counts': {
                  'source_images': 469375, 'augmented_embeddings': 938750, 'invalid_sources': 0,
                  'sources_with_nonfinite_view': 0, 'nonfinite_augmented_embeddings': 0},
              'pairs': 15658489, 'valid_unmodified_embeddings': True, 'zero_templates': 0,
              'tar_at_far': {str(1e-4): {'tar_percent': 96.1, 'actual_far': 0.000099}},
              'checkpoint_sha256': 'fixture'}
    assert assess(report, required_weight_scale_bits=28)['target_achieved']
    report['scheme3']['bts_operands'] = ['current_residual']
    assert not assess(report, required_weight_scale_bits=28)['target_achieved']
