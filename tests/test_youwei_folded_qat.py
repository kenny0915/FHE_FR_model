import copy

import pytest
import torch

from youwei_works.cyclic_model import CyclicQATNet, load_checkpoint
from youwei_works.fft_qat import CKKSChannelCodec, ScaleBudget
from youwei_works.folded_qat import FoldedPolicy, FoldedQATNet, message_roundtrip
from youwei_works.verify_integer_export import verify

torch.set_num_threads(1)


def make_model(proxy=0, source=True):
    torch.manual_seed(48)
    original = CyclicQATNet(arch_config='c8d2p16k3bs',
                            budget=ScaleBudget(pw2_bits=2, dw_bits=20, pw1_bits=6, total_bits=28),
                            qat_enabled=True).eval()
    with torch.no_grad():
        for block in original.blocks:
            block.s0.uniform_(.6, .9)
            block.s1.uniform_(.1, .3)
            block.bn1.bias.uniform_(-.1, .1)
            # At PW2 scale 4, unscaled random initialization would quantize the
            # entire residual branch to zero. Use nonzero lattice coefficients.
            block.pw2.weight.mul_(128)
            block.bn3.weight.fill_(1)
    folded = FoldedQATNet.from_model(original, FoldedPolicy(20, 17, source, proxy)).eval()
    return original, folded


def test_folded_float_equivalence_preserves_skip_and_bias_once():
    original, folded = make_model()
    original.set_qat(False)
    folded.set_qat(False)
    original.double()
    folded.double()
    image = torch.randn(2, 3, 112, 112, dtype=torch.float64)
    torch.testing.assert_close(folded(image), original(image), atol=1e-9, rtol=1e-10)


@pytest.mark.parametrize('source', [True, False])
def test_independent_mask_rounding_matches_explicit_formula_and_skip_gradients(source):
    _, model = make_model(source=source)
    block = model.blocks[0]
    x, prev = torch.randn(2, 8, 8, 8), torch.randn(2, 8, 8, 8)
    params = block.effective_parameters()
    dw, bias = params['dw']
    if source:
        dw = CKKSChannelCodec.quantize(dw.T, 2**20).T
    u = sum(block.dw(value, CKKSChannelCodec.quantize((dw*s[:, None]).T, 2**20).T,
                     bias if i == 0 else None)
            for i, (value, s) in enumerate(((x, block.s0), (prev, block.s1))))
    from youwei_works.fft_qat import packed_pointwise
    g = packed_pointwise(u, *params['pw1'], 2**6)
    skip = sum(value*CKKSChannelCodec.quantize(s[None, :], 2**17).flatten()[None, :, None, None]
               for value, s in ((x, block.s0), (prev, block.s1)))
    expected = skip+packed_pointwise(u*g, *params['pw2'], 2**2)
    actual = block(x, prev)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    grads = torch.autograd.grad(actual.square().mean(), (block.dw.weight, block.s0, block.s1))
    assert all(torch.isfinite(g).all() and g.abs().max() > 0 for g in grads)


@pytest.mark.parametrize('proxy', [0, 28])
def test_folded_checkpoint_reload_and_full_integer_export(tmp_path, proxy):
    _, model = make_model(proxy)
    path = tmp_path/'folded.pt'
    torch.save({**model.export_metadata(), 'state_dict': model.state_dict()}, path)
    restored, _ = load_checkpoint(path)
    assert restored.folded_policy == model.folded_policy
    assert restored.export_metadata()['weighted_scale_budget'] == dict(
        skip_bits=17, dw_bits=3, pw1_bits=6, pw2_bits=2, total_bits=28)
    assert restored.export_metadata()['folded_linear_scale_product'] == 2**28
    image = torch.randn(2, 3, 112, 112)
    torch.testing.assert_close(restored(image), model(image), atol=0, rtol=0)
    payload = restored.integer_payload()
    assert len(payload['layers']) == 12
    assert verify(restored, payload)['passed']
    damaged = copy.deepcopy(payload)
    damaged['layers']['blocks.0.dw.s1']['coefficients'][0, 0] += 1
    with pytest.raises(ValueError, match='mismatch'):
        verify(restored, damaged)
    incompatible = {**model.export_metadata(), 'state_dict': model.state_dict()}
    incompatible['folded_policy']['rescale_proxy_bits'] = 25 if proxy == 0 else 0
    torch.save(incompatible, path)
    with pytest.raises(ValueError, match='folded metadata'):
        load_checkpoint(path)


def test_message_proxy_uses_channel_fastest_codec_and_ste():
    x = torch.randn(2, 8, 8, 8, dtype=torch.float64, requires_grad=True)
    actual = message_roundtrip(x, 2**20)
    packed = x.permute(0, 2, 3, 1).reshape(2, -1)
    expected = CKKSChannelCodec.quantize(packed, 2**20).reshape(2, 8, 8, 8).permute(0, 3, 1, 2)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0], torch.ones_like(x))
    with pytest.raises(ValueError, match='include'):
        FoldedPolicy(dw_bits=3, skip_bits=17)
