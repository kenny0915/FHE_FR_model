import copy
from dataclasses import asdict

import pytest
import torch
from torch import nn

from youwei_works.fft_qat import (
    CKKSChannelCodec, ScaleBudget,
    signed_pointwise_diagonals, packed_pointwise,
)
from youwei_works.cyclic_model import CyclicDepthwise, CyclicQATNet, load_checkpoint, map_2d_kernel
from youwei_works.iresnet_iso import IResNetIso


torch.set_num_threads(1)


def test_scale_budget_is_cross_block_and_exact():
    b = ScaleBudget()
    ledger = b.ledger(24)
    assert len(ledger['segments']) == 23
    assert ledger['segments'][0]['layers'] == ['blocks.0.pw2', 'blocks.1.dw', 'blocks.1.pw1']
    assert all(s['scale_product'] == 2**32 for s in ledger['segments'])
    assert b.scale('pw2') * b.scale('dw') * b.scale('pw1') == 2**32
    with pytest.raises(ValueError, match='sum'):
        ScaleBudget(pw2_bits=32)
    with pytest.raises(ValueError, match='integers'):
        ScaleBudget(pw1_bits=10.0)


@pytest.mark.parametrize('side,kernel', [(7, 5), (3, 7), (4, 3), (8, 5)])
def test_cyclic_fft_matches_independent_tap_correlation(side, kernel):
    torch.manual_seed(10)
    x = torch.randn(2, 3, side, side, dtype=torch.float64)
    w = torch.randn(3, 1, kernel, kernel, dtype=torch.float64)
    expected = torch.zeros_like(x.flatten(2))
    for row in range(kernel):
        for col in range(kernel):
            offset = (row - kernel//2) * side + col - kernel//2
            expected += w[:, 0, row, col][None, :, None] * torch.roll(x.flatten(2), -offset, -1)
    dw = CyclicDepthwise(3, side).double()
    dw.load_state_dict({'weight': w}, strict=True)
    torch.testing.assert_close(dw(x).flatten(2), expected)
    assert dw.weight.shape == (3, side**2)


def test_cyclic_wrap_crosses_row_boundary_and_kernel_gradient():
    x = torch.arange(9, dtype=torch.float64).view(1, 1, 3, 3).requires_grad_()
    w = torch.zeros(1, 1, 3, 3, dtype=torch.float64)
    w[0, 0, 1, 2] = 1
    dw = CyclicDepthwise(1, 3).double()
    dw.load_state_dict({'weight': w})
    y = dw(x)
    assert y[0, 0, 0, 2].item() == pytest.approx(3)
    assert y[0, 0, 2, 2].item() == pytest.approx(0)
    y.square().sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(dw.weight.grad).all()


def test_periodic_codec_integer_roundtrip_and_ste():
    torch.manual_seed(9)
    x = torch.randn(11, 8, dtype=torch.float64, requires_grad=True)
    scale = 2**10
    payload = CKKSChannelCodec.integer_payload(x, scale)
    assert payload['coefficients'].dtype == torch.int64
    q = CKKSChannelCodec.quantize(x, scale)
    decoded = CKKSChannelCodec.decode(payload['coefficients'].double()/scale)
    torch.testing.assert_close(q, decoded)
    encoded_again = CKKSChannelCodec.encode(q) * scale
    torch.testing.assert_close(encoded_again, payload['coefficients'].double(), atol=1e-10, rtol=0)
    probe = torch.randn_like(x)
    (q * probe).sum().backward()
    torch.testing.assert_close(x.grad, probe)
    assert CKKSChannelCodec.quantize(x, scale, False) is x
    with pytest.raises(ValueError):
        CKKSChannelCodec.integer_payload(torch.full((4,), float('nan')), scale)



def tiny_baseline():
    torch.manual_seed(42)
    return IResNetIso(arch_config='c8d2p16k3bs')


def test_bn_gate_folding_matches_original_blocks_with_cyclic_dw():
    baseline = tiny_baseline().eval()
    for m in baseline.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.running_mean.normal_(0, .1)
            m.running_var.uniform_(.8, 1.3)
    student = CyclicQATNet(arch_config=baseline.arch_config, qat_enabled=False)
    student.load_state_dict(baseline.state_dict(), strict=True)
    # Independent original block code, with ONLY its DW swapped to cyclic.
    for block in baseline.blocks:
        dw = CyclicDepthwise(8, 8)
        dw.load_state_dict(block.dw.state_dict())
        block.dw = dw
    student.eval()
    x = torch.randn(2, 3, 112, 112)
    h = torch.nn.functional.pad(baseline.prelu(baseline.bn1(baseline.conv1(x))), (0, 1, 0, 1))
    prev = None
    for block in baseline.blocks:
        h, prev = block(h, prev), h
    h = h[:, :, :7, :7].contiguous()
    expected = baseline.features(baseline.fc(baseline.dropout(baseline.bn2(h).flatten(1))))
    torch.testing.assert_close(student(x), expected, atol=2e-5, rtol=2e-5)
    student.train()
    assert all(not m.training for m in student.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))


def test_strict_checkpoint_conversion_qat_gradient_and_reload(tmp_path):
    baseline = tiny_baseline().eval()
    source = tmp_path / 'source.pt'
    torch.save({'state_dict': baseline.state_dict(), 'arch_config': baseline.arch_config,
                'input_order': 'rgb'}, source)
    model, _ = load_checkpoint(source, qat_enabled=True)
    before = model.blocks[0].dw.weight.detach().clone()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    x = torch.randn(2, 3, 112, 112)
    y = model(x)
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name
    opt.step()
    assert not torch.equal(before, model.blocks[0].dw.weight)
    model.eval()
    saved = tmp_path / 'qat.pt'
    torch.save({**model.export_metadata(), 'state_dict': model.state_dict()}, saved)
    restored, _ = load_checkpoint(saved)
    restored.eval()
    torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)
    exported = model.integer_payload()
    assert len(exported['layers']) == 6
    for layer in exported['layers'].values():
        assert layer['coefficients'].dtype == torch.int64
    bad = copy.deepcopy(baseline.state_dict())
    bad.pop('blocks.1.s1')
    with pytest.raises(RuntimeError, match='Missing key'):
        model.load_state_dict(bad, strict=True)


def test_unsupported_architecture_rejected():
    with pytest.raises(ValueError, match='supports'):
        CyclicQATNet(arch_config='c8d2p16')




def test_signed_pw_qat_matches_global_slot_rotations_with_padding_leakage():
    torch.manual_seed(37)
    c = 8
    x = torch.randn(2, c, 8, 8, dtype=torch.float64)
    x[:, :, 7, :] = 0
    x[:, :, :, 7] = 0
    w = torch.randn(c, c, 1, 1, dtype=torch.float64)
    bias = torch.randn(c, dtype=torch.float64)
    diagonals = signed_pointwise_diagonals(w)
    q = CKKSChannelCodec.quantize(diagonals, 32)
    packed = x.flatten(2).transpose(1, 2).reshape(2, -1)
    expected = torch.zeros_like(packed)
    for row, d in enumerate(range(1-c, c)):
        expected += torch.roll(packed, -d, -1)*q[row].repeat(64)
    expected = expected.reshape(2, 64, c).transpose(1, 2).reshape_as(x)
    expected += bias[None, :, None, None]
    got = packed_pointwise(x, w, bias, 32)
    torch.testing.assert_close(got, expected, atol=1e-12, rtol=1e-12)
    # Padding is live and leakage is included, rather than zeroed after each PW.
    assert got[:, :, 7, :].abs().max() > 0
    # Before quantization the signed-mask operator is exactly pointwise conv.
    torch.testing.assert_close(packed_pointwise(x, w, bias, 32, False),
                               torch.nn.functional.conv2d(x, w, bias))


def test_sparse_subring_matches_independent_full_ring_canonical_embedding():
    import numpy as np
    c, n = 512, 65536
    vector = np.random.default_rng(4).normal(size=c)
    full_values = np.zeros(n, dtype=np.complex128)
    p = 1
    for j in range(n//2):
        k = (p-1)//2
        full_values[k] = vector[j % c]
        full_values[n-1-k] = vector[j % c]
        p = p*5 % (2*n)
    full_coeffs = (np.fft.fft(full_values)/n*np.exp(-1j*np.pi*np.arange(n)/n)).real
    compressed = CKKSChannelCodec.encode(torch.from_numpy(vector)).numpy()
    expected = np.zeros(n)
    expected[::64] = compressed
    np.testing.assert_allclose(full_coeffs, expected, atol=1e-15, rtol=1e-12)


def test_qat_commutes_with_triple_hoisting_plaintext_prerotation():
    x = torch.randn(5, 512, dtype=torch.float64)
    for shift in (-512, -64, -1, 1, 64, 512):
        torch.testing.assert_close(CKKSChannelCodec.quantize(torch.roll(x, shift, -1), 2048),
                                   torch.roll(CKKSChannelCodec.quantize(x, 2048), shift, -1),
                                   atol=1e-12, rtol=1e-12)


def test_lattigo_rounding_half_integers_away_from_zero():
    for sign in (-1, 1):
        slots = torch.full((512,), sign*.5/2048, dtype=torch.float64)
        result = CKKSChannelCodec.integer_payload(slots, 2048)
        assert result['coefficients'][0] == sign
        assert torch.count_nonzero(result['coefficients']) == 1
        torch.testing.assert_close(CKKSChannelCodec.quantize(slots, 2048),
                                   torch.full_like(slots, sign/2048))


@pytest.mark.parametrize('custom', [ScaleBudget(pw2_bits=12, dw_bits=11, pw1_bits=9),
                                  ScaleBudget(pw2_bits=4, dw_bits=15, pw1_bits=9, total_bits=28)])
def test_external_factory_state_load_preserves_mode_and_nondefault_budget(custom):
    from youwei_works.cyclic_model import iresnet50
    original = CyclicQATNet(arch_config='c8d2p16k3bs', budget=custom, qat_enabled=False).eval()
    external = iresnet50(arch_config=original.arch_config).eval()
    external.load_state_dict(original.state_dict(), strict=True)
    assert external.budget == custom
    assert external.qat_enabled is False
    x = torch.randn(2, 3, 112, 112)
    torch.testing.assert_close(external(x), original(x), atol=0, rtol=0)
    assert all(b.budget == custom for b in external.blocks)


def test_28_bit_qat_checkpoint_reload_and_integer_export(tmp_path):
    from youwei_works.verify_integer_export import verify
    budget = ScaleBudget(pw2_bits=4, dw_bits=15, pw1_bits=9, total_bits=28)
    model = CyclicQATNet(arch_config='c8d2p16k3bs', budget=budget, qat_enabled=True).eval()
    images = torch.randn(2, 3, 112, 112)
    path = tmp_path/'qat28.pt'
    torch.save({**model.export_metadata(), 'state_dict': model.state_dict()}, path)
    restored, _ = load_checkpoint(path)
    assert restored.budget == budget and restored.qat_enabled
    assert all(row['scale_product'] == 2**28 for row in restored.budget.ledger(2)['segments'])
    torch.testing.assert_close(restored(images), model(images), atol=0, rtol=0)
    assert verify(restored, restored.integer_payload())['passed']
    with pytest.raises(ValueError, match='silently'):
        load_checkpoint(path, budget=ScaleBudget())




def test_checkpoint_rejects_conflicting_scale_metadata(tmp_path):
    model = CyclicQATNet(arch_config='c8d2p16k3bs', qat_enabled=True)
    metadata = model.export_metadata()
    metadata['budget'] = asdict(ScaleBudget(pw2_bits=12, dw_bits=11, pw1_bits=9))
    path = tmp_path/'conflicting.pt'
    torch.save({**metadata, 'state_dict': model.state_dict()}, path)
    with pytest.raises(ValueError, match='disagrees'):
        load_checkpoint(path)
