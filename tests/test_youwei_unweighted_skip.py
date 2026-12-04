import copy

import pytest
import torch

from youwei_works.cyclic_model import CyclicQATNet, load_checkpoint
from youwei_works.fft_qat import ScaleBudget
from youwei_works.initialize_unweighted import fit_affine_block
from youwei_works.progressive_recovery import ProgressiveStudent, teacher_features
from youwei_works.unweighted_skip import UnweightedQATNet
from youwei_works.verify_integer_export import verify

torch.set_num_threads(1)


def models(qat=False):
    torch.manual_seed(65)
    original = CyclicQATNet(arch_config='c8d2p16k3bs',
                            budget=ScaleBudget(pw2_bits=2, dw_bits=20, pw1_bits=6, total_bits=28),
                            qat_enabled=qat).eval()
    with torch.no_grad():
        for block in original.blocks:
            block.s0.fill_(1)
            block.s1.fill_(1)
    return original, UnweightedQATNet.from_model(original).eval()


@pytest.mark.parametrize('qat', [False, True])
def test_conversion_is_direct_sum_without_any_skip_parameters(qat):
    original, converted = models(qat)
    assert not any(name.endswith(('.s0', '.s1')) for name in converted.state_dict())
    assert not any(name.endswith(('.s0', '.s1')) for name, _ in converted.named_parameters())
    images = torch.randn(2, 3, 112, 112)
    torch.testing.assert_close(converted(images), original(images), atol=0, rtol=0)
    with torch.no_grad():
        original.blocks[0].s0.fill_(2)
    assert not torch.equal(converted(images), original(images))


@pytest.mark.parametrize('qat', [False, True])
def test_strict_reload_keeps_unweighted_graph_and_three_layer_28bit_budget(tmp_path, qat):
    _, model = models(qat)
    path = tmp_path/'unweighted.pt'
    torch.save({**model.export_metadata(), 'state_dict': model.state_dict()}, path)
    restored, _ = load_checkpoint(path)
    assert isinstance(restored, UnweightedQATNet) and restored.qat_enabled == qat
    assert restored.export_metadata()['skip_mode'] == 'current_plus_previous'
    assert restored.export_metadata()['skip_plaintext_multiplications'] == 0
    assert all(item['scale_product'] == 2**28 for item in restored.budget.ledger(2)['segments'])
    x = torch.randn(2, 3, 112, 112)
    torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)
    from youwei_works.unweighted_skip import iresnet50
    external = iresnet50(arch_config=model.arch_config).eval()
    external.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(external(x), model(x), atol=0, rtol=0)
    assert external.export_metadata()['arch_module'].endswith('unweighted_skip.py')
    if qat:
        payload = restored.integer_payload()
        assert len(payload['layers']) == 6
        assert not any('skip' in key for key in payload['layers'])
        assert verify(restored, payload)['passed']
    bad = {**model.export_metadata(), 'state_dict': model.state_dict()}
    bad['skip_mode'] = 'weighted'
    torch.save(bad, path)
    with pytest.raises(ValueError, match='unweighted skip metadata'):
        load_checkpoint(path)


def test_affine_training_initialization_fits_existing_branch_and_keeps_bn_stats():
    _, model = models()
    model.double()
    block = model.blocks[0]
    x, prev = torch.randn(10, 8, 8, 8, dtype=torch.float64), torch.randn(10, 8, 8, 8, dtype=torch.float64)
    target = .45*(x+prev)+.12
    bn_before = {key: value.clone() for key, value in block.state_dict().items()
                 if key.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
    report = fit_affine_block(block, x, prev, target, ridge=1e-6)
    assert report['affine_nmse'] < 1e-8 < report['initial_nmse']
    torch.testing.assert_close(block(x, prev), target, atol=5e-6, rtol=1e-5)
    for key, value in bn_before.items():
        torch.testing.assert_close(block.state_dict()[key], value, atol=0, rtol=0)
    block(x, prev).square().mean().backward()
    assert block.pw1.weight.grad is not None and block.pw1.weight.grad.abs().max() > 0
    assert block.dw.weight.grad is not None and block.dw.weight.grad.abs().max() > 0


def test_teacher_forcing_is_training_only_and_pure_endpoint_matches_model():
    teacher, student = models()
    x = torch.randn(2, 3, 112, 112)
    target, states = teacher_features(teacher, x)
    wrapper = ProgressiveStudent(student)
    for mix in (0., .5, 1.):
        output, losses, peaks = wrapper(x, states, mix)
        assert torch.isfinite(output).all() and torch.isfinite(losses).all() and torch.isfinite(peaks).all()
    torch.testing.assert_close(output, student(x), atol=0, rtol=0)
    loss = losses.mean()+(output-target).square().mean()
    loss.backward()
    assert all(value.grad is not None and torch.isfinite(value.grad).all()
               for name, value in student.named_parameters() if name.startswith('blocks.'))


def test_training_only_skip_transition_starts_at_teacher_and_ends_at_direct_add():
    teacher, student = models()
    with torch.no_grad():
        for i, block in enumerate(teacher.blocks):
            block.s0.uniform_(.7, .9)
            block.s1.uniform_(-.1, .2)
            block.bn3.weight.fill_(.2)
            student.blocks[i].bn3.weight.fill_(.2)
    anchors = [(block.s0.detach(), block.s1.detach()) for block in teacher.blocks]
    wrapper = ProgressiveStudent(student, skip_anchors=anchors)
    x = torch.randn(2, 3, 112, 112)
    target, states = teacher_features(teacher, x)
    weighted, _, _ = wrapper(x, states, 1., 0.)
    torch.testing.assert_close(weighted, target, atol=0, rtol=0)
    direct, _, _ = wrapper(x, states, 1., 1.)
    torch.testing.assert_close(direct, student(x), atol=0, rtol=0)
    assert not any('anchor' in key or key.endswith(('.s0', '.s1')) for key in student.state_dict())
    assert '_skip_anchors' in wrapper.state_dict()
    output, losses, _ = wrapper(x, states, 1., .5)
    (output.square().mean()+losses.mean()).backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in student.parameters()
               if parameter.grad is not None)
    with pytest.raises(ValueError, match='transition'):
        ProgressiveStudent(student)(x, states, 1., .5)
