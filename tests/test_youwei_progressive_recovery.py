import copy
import sys
import pytest
import torch
from youwei_works.cyclic_model import CyclicQATNet, load_checkpoint
from youwei_works.iresnet_iso import IResNetIso
from youwei_works.progressive_recovery import ProgressiveStudent, teacher_features, mixing_fraction
from youwei_works.quant_equalization import (
    rescale_product_branch, optimizer_groups, set_float_scale_budget, clip_coordinate_grad_norm_,
    rebase_qat_scale_budget,
)
from youwei_works.fft_qat import ScaleBudget
from youwei_works.verify_integer_export import verify
from youwei_works.train_progressive_recovery import arguments, distillation_loss
from youwei_works.search_quant_equalization import gain_candidates


torch.set_num_threads(1)


def models():
    torch.manual_seed(53)
    teacher = IResNetIso(arch_config='c8d3p16k3bs').eval()
    with torch.no_grad():
        for block in teacher.blocks:
            block.s1.uniform_(-.2, .2)
    student = CyclicQATNet(arch_config=teacher.arch_config, qat_enabled=False).eval()
    student.load_state_dict(teacher.state_dict(), strict=True)
    return teacher, student


def test_teacher_capture_and_pure_student_endpoint_match_normal_forwards():
    teacher, student = models()
    images = torch.randn(2, 3, 112, 112)
    target, states = teacher_features(teacher, images)
    with torch.no_grad():
        torch.testing.assert_close(target, teacher(images), atol=0, rtol=0)
        output, losses, peaks = ProgressiveStudent(student)(images, states, 1.)
        torch.testing.assert_close(output, student(images), atol=0, rtol=0)
    assert len(states) == 4
    assert torch.isfinite(losses).all() and torch.isfinite(peaks).all()


def test_local_teacher_forcing_stops_cross_block_error_accumulation():
    teacher, student = models()
    images = torch.randn(2, 3, 112, 112)
    _, states = teacher_features(teacher, images)
    recovery = ProgressiveStudent(student)
    before, _, _ = recovery(images, states, 0.)
    with torch.no_grad():
        student.blocks[0].dw.weight.mul_(3.)
    after, _, _ = recovery(images, states, 0.)
    torch.testing.assert_close(after, before, atol=0, rtol=0)


def test_all_trunk_parameters_receive_gradients_and_export_needs_no_teacher(tmp_path):
    teacher, student = models()
    images = torch.randn(2, 3, 112, 112)
    target, states = teacher_features(teacher, images)
    recovery = ProgressiveStudent(student).train()
    output, losses, _ = recovery(images, states, .5)
    loss = losses.mean()+(output-target).square().mean()
    loss.backward()
    for name, value in student.named_parameters():
        if name.startswith('blocks.'):
            assert value.grad is not None and torch.isfinite(value.grad).all(), name
        else:
            assert not value.requires_grad and value.grad is None, name
    optimizer = torch.optim.AdamW((p for p in student.parameters() if p.requires_grad), lr=1e-4)
    optimizer.step()
    student.eval()
    path = tmp_path/'cyclic.pt'
    torch.save({**student.export_metadata(), 'state_dict': student.state_dict()}, path)
    restored, _ = load_checkpoint(path)
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(images), student(images), atol=0, rtol=0)
    assert all(not name.startswith('teacher') for name in restored.state_dict())


def test_teacher_mixing_schedule_finishes_at_pure_student():
    assert mixing_fraction(0, 1000, 4000) == 0
    assert mixing_fraction(1000, 1000, 4000) == 0
    assert mixing_fraction(3000, 1000, 4000) == .5
    assert mixing_fraction(5000, 1000, 4000) == 1
    assert mixing_fraction(10000, 1000, 4000) == 1


def test_continuation_can_start_pure_student_without_five_set_early_stop(tmp_path, monkeypatch):
    argv = ['train', '--teacher', 'teacher.pt', '--adaface-repo', 'author', '--data-root', 'data',
            '--validation', 'val', '--reference', 'reference.json', '--output', str(tmp_path/'new'),
            '--steps', '20', '--local-steps', '0', '--ramp-steps', '1',
            '--initial-mix', '1', '--no-early-stop', '--embedding-weight', '1', '--screen-student-batches']
    monkeypatch.setattr(sys, 'argv', argv)
    args = arguments()
    assert args.initial_mix == 1 and args.no_early_stop and args.embedding_weight == 1
    assert args.screen_student_batches
    assert args.identity_prototypes is None and args.prototype_weight == 0
    monkeypatch.setattr(sys, 'argv', argv+['--identity-prototypes', 'prototypes.pt', '--prototype-weight', '.02'])
    assert arguments().prototype_weight == .02
    for flags in (['--identity-prototypes', 'prototypes.pt'], ['--prototype-weight', '.02'],
                  ['--prototype-scale', '0'], ['--prototype-margin', '1'], ['--prototype-weight', 'nan']):
        monkeypatch.setattr(sys, 'argv', argv+flags)
        with pytest.raises(SystemExit):
            arguments()
    assert args.lowres_prob == args.photo_prob == 0
    monkeypatch.setattr(sys, 'argv', argv+['--lowres-prob', '.05', '--photo-prob', '.05'])
    augmented = arguments()
    assert augmented.lowres_prob == augmented.photo_prob == .05
    for flags in (['--lowres-prob', '-.1'], ['--photo-prob', '1.1'], ['--lowres-prob', 'nan']):
        monkeypatch.setattr(sys, 'argv', argv+flags)
        with pytest.raises(SystemExit):
            arguments()
    monkeypatch.setattr(sys, 'argv', argv+['--initial-mix', '1.01'])
    with pytest.raises(SystemExit):
        arguments()


def test_loss_preflight_detects_unsafe_batch_without_building_gradients():
    teacher, student = models()
    wrapper = ProgressiveStudent(student).train()
    images = torch.randn(2, 3, 112, 112)
    target, states = teacher_features(teacher, images)
    with torch.no_grad():
        output, errors, peaks = wrapper(images, states, 1.)
        loss, _, _ = distillation_loss(output, target, errors, 1., 1.)
        assert torch.isfinite(loss) and torch.isfinite(peaks).all()
        output[0, 0] = float('nan')
        assert not torch.isfinite(distillation_loss(output, target, errors, 1., 1.)[0])
    assert all(p.grad is None for p in student.parameters())
    output, errors, _ = wrapper(images, states, 1.)
    distillation_loss(output, target, errors, 1., 1.)[0].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in student.parameters() if p.requires_grad)


def test_short_smoke_keeps_valid_full_recovery_schedule(tmp_path, monkeypatch):
    argv = ['train', '--teacher', 'teacher.pt', '--adaface-repo', 'author', '--data-root', 'data',
            '--validation', 'val', '--reference', 'reference.json', '--output', str(tmp_path/'new'),
            '--steps', '6000', '--local-steps', '1000', '--ramp-steps', '3000',
            '--skip-transition-steps', '1000', '--smoke-updates', '2']
    monkeypatch.setattr(sys, 'argv', argv)
    args = arguments()
    assert args.steps == 6000 and args.smoke_updates == 2 and args.skip_transition_steps == 1000
    assert mixing_fraction(1, args.local_steps, args.ramp_steps) == 0
    for invalid in ('-1', '6000', '6001'):
        monkeypatch.setattr(sys, 'argv', argv+['--smoke-updates', invalid])
        with pytest.raises(SystemExit): arguments()


def test_embedding_norm_loss_cannot_be_hidden_by_perfect_cosine_alignment():
    target = torch.eye(3)
    output = (2*target).requires_grad_()
    features = torch.zeros(2)
    low, cosine, nmse = distillation_loss(output, target, features, 1., 1., .1)
    high, _, _ = distillation_loss(output, target, features, 1., 1., 1.)
    torch.testing.assert_close(cosine, torch.tensor(0.))
    torch.testing.assert_close(nmse, torch.tensor(1.))
    torch.testing.assert_close(high, 10*low)
    high.backward()
    assert torch.isfinite(output.grad).all() and output.grad.abs().sum() > 0


def test_float_cyclic_teacher_capture_preserves_all_64_positions():
    _, teacher = models()
    images = torch.randn(2, 3, 112, 112)
    target, states = teacher_features(teacher, images)
    assert all(state.shape[-2:] == (8, 8) for state in states)
    with torch.no_grad():
        torch.testing.assert_close(target, teacher(images), rtol=0, atol=0)
    # Trunk padding stays live; the cyclic teacher is never cropped to 7x7
    # between blocks or padded a second time by the training wrapper.
    assert states[-1][:, :, 7, :].abs().max() > 0


def test_qat_block_distillation_has_finite_gradients_and_quantized_export(tmp_path):
    _, teacher = models()
    student = CyclicQATNet(arch_config=teacher.arch_config, qat_enabled=True)
    student.load_state_dict(teacher.state_dict(), strict=True)
    student.set_qat(True)
    images = torch.randn(2, 3, 112, 112)
    target, states = teacher_features(teacher, images)
    wrapper = ProgressiveStudent(student, allow_qat=True).eval()
    output, losses, _ = wrapper(images, states, 1.)
    with torch.no_grad():
        torch.testing.assert_close(output, student(images), atol=0, rtol=0)
    (losses.mean()+(output-target).square().mean()).backward()
    for name, value in student.named_parameters():
        if value.requires_grad:
            assert value.grad is not None and torch.isfinite(value.grad).all(), name
    path = tmp_path/'qat.pt'
    torch.save({**student.export_metadata(), 'state_dict': student.state_dict()}, path)
    restored, _ = load_checkpoint(path)
    assert restored.qat_enabled and all(block.qat_enabled for block in restored.blocks)
    assert len(restored.integer_payload()['layers']) == 9


def test_qat_can_distill_original_spatial_teacher_without_inference_masks():
    teacher, student = models()
    student.set_qat(True)
    for block in student.blocks:
        rescale_product_branch(block, .125, .25)
    images = torch.randn(2, 3, 112, 112)
    target, states = teacher_features(teacher, images)
    assert all(state.shape[-2:] == (7, 7) for state in states)
    wrapper = ProgressiveStudent(student, allow_qat=True).eval()
    embedding, errors, _ = wrapper(images, states, 1.)
    with torch.no_grad():
        torch.testing.assert_close(embedding, student(images), atol=0, rtol=0)
    (errors.mean()+(embedding-target).square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in student.parameters() if p.requires_grad)


def test_optional_readout_adaptation_trains_head_but_preserves_stem_and_bn_statistics():
    teacher, student = models()
    student.set_qat(True)
    for block in student.blocks:
        rescale_product_branch(block, .125, .25)
    wrapper = ProgressiveStudent(student, allow_qat=True, train_head=True).train()
    before = {k: v.clone() for k, v in student.state_dict().items() if 'running_' in k}
    images = torch.randn(2, 3, 112, 112)
    target, states = teacher_features(teacher, images)
    embedding, errors, _ = wrapper(images, states, 1.)
    distillation_loss(embedding, target, errors, 1., 1.)[0].backward()
    for name in ('bn2', 'fc', 'features'):
        assert all(p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all()
                   for p in getattr(student, name).parameters())
    for name in ('conv1', 'bn1'):
        assert all(not p.requires_grad and p.grad is None for p in getattr(student, name).parameters())
    for key, value in before.items():
        torch.testing.assert_close(student.state_dict()[key], value, atol=0, rtol=0)


def test_product_branch_equalization_preserves_float_forward():
    _, model = models()
    images = torch.randn(2, 3, 112, 112)
    with torch.no_grad():
        expected = model(images)
    for block in model.blocks:
        rescale_product_branch(block, .125, 2.)
    with torch.no_grad():
        torch.testing.assert_close(model(images), expected, atol=2e-5, rtol=2e-5)
    assert model.qat_enabled is False


def test_expanded_equalization_grid_retains_old_candidates_and_bounds_weight_gain():
    candidates = set(gain_candidates())
    old = {(2.**p, b) for p in range(-4, 3) for b in (.25, .5, 1., 2., 4.)
           if 2.**p*b <= 4}
    assert old <= candidates
    assert (.0625, .125) in candidates
    assert all(1/256 <= a*b <= 4 for a, b in candidates)
    assert all(a*b >= 1/64 for a, b in gain_candidates(64))
    with pytest.raises(ValueError):
        gain_candidates(float('inf'))
    assert (2**-8, 2**-5) in gain_candidates(8192, -10, -8)


@pytest.mark.parametrize('budget', [ScaleBudget(pw2_bits=6, dw_bits=16, pw1_bits=10),
                                  ScaleBudget(pw2_bits=4, dw_bits=15, pw1_bits=9, total_bits=28)])
def test_explicit_float_budget_calibration_preserves_function_and_persists_all_layer_bits(tmp_path, budget):
    _, model = models()
    images = torch.randn(2, 3, 112, 112)
    with torch.no_grad():
        expected = model(images)
    set_float_scale_budget(model, budget)
    assert all(block.budget == budget for block in model.blocks)
    with torch.no_grad():
        torch.testing.assert_close(model(images), expected, atol=0, rtol=0)
    path = tmp_path/'explicit-budget.pt'
    torch.save({**model.export_metadata(), 'state_dict': model.state_dict()}, path)
    restored, _ = load_checkpoint(path)
    assert restored.budget == budget
    assert restored.export_metadata()['scale_ledger']['segments'][0]['scale_product'] == 2**budget.total_bits
    restored.set_qat(True)
    with pytest.raises(ValueError, match='floating model'):
        set_float_scale_budget(restored, budget)


def test_bilinear_qat_rebase_preserves_integer_coefficients_outputs_and_gradients(tmp_path):
    torch.manual_seed(51)
    old_budget = ScaleBudget(pw2_bits=6, dw_bits=16, pw1_bits=10)
    model = CyclicQATNet(arch_config='c8d2p16k3bs', budget=old_budget, qat_enabled=True).eval()
    # Nontrivial affine parameters ensure folded biases and gates are covered.
    with torch.no_grad():
        for block in model.blocks:
            for bn in (block.bn1, block.bn2, block.bn3):
                bn.bias.uniform_(-.1, .1)
                bn.weight.uniform_(.5, 1.5)
                bn.running_mean.uniform_(-.1, .1)
                bn.running_var.uniform_(.5, 1.5)
    images = torch.randn(2, 3, 112, 112, requires_grad=True)
    before = model(images)
    grad_before = torch.autograd.grad(before.square().sum(), images)[0]
    previous = model.integer_payload()
    new_budget = ScaleBudget(pw2_bits=2, dw_bits=20, pw1_bits=6, total_bits=28)
    report = rebase_qat_scale_budget(model, new_budget)
    after = model(images)
    grad_after = torch.autograd.grad(after.square().sum(), images)[0]
    torch.testing.assert_close(after, before, atol=0, rtol=0)
    torch.testing.assert_close(grad_after, grad_before, atol=0, rtol=0)
    current = model.integer_payload()
    for key, layer in current['layers'].items():
        assert torch.equal(layer['coefficients'], previous['layers'][key]['coefficients'])
    assert verify(model, current)['passed']
    assert report['dw_gain'] == 1/16 and report['gate_gain'] == 1
    path = tmp_path/'rebased.pt'
    torch.save({**model.export_metadata(), 'state_dict': model.state_dict()}, path)
    restored, _ = load_checkpoint(path)
    torch.testing.assert_close(restored(images), before, atol=0, rtol=0)
    with pytest.raises(ValueError, match='invariant'):
        rebase_qat_scale_budget(model, ScaleBudget(pw2_bits=4, dw_bits=15, pw1_bits=9, total_bits=28))


def test_coordinate_scaled_adamw_step_preserves_function_equivalence():
    _, original = models()
    original.double()
    rescaled = copy.deepcopy(original)
    info = {'blocks': []}
    for i, block in enumerate(rescaled.blocks):
        rescale_product_branch(block, .125, .25)
        info['blocks'].append({'block': i, 'dw_gain': .125, 'gate_gain': .25})
    opt_a = torch.optim.AdamW(optimizer_groups(original, 1e-4), lr=1e-4)
    opt_b = torch.optim.AdamW(optimizer_groups(rescaled, 1e-4, info), lr=1e-4)
    images = torch.randn(2, 3, 112, 112, dtype=torch.float64)
    target = torch.randn(2, 512, dtype=torch.float64)
    norms = []
    for model, optimizer in ((original, opt_a), (rescaled, opt_b)):
        (model(images)-target).square().mean().backward()
        norms.append(clip_coordinate_grad_norm_(optimizer.param_groups, .01))
        optimizer.step()
    assert norms[0] > .01
    torch.testing.assert_close(norms[0], norms[1], atol=1e-10, rtol=1e-10)
    with torch.no_grad():
        torch.testing.assert_close(rescaled(images), original(images), atol=1e-10, rtol=1e-10)


def test_integer_export_verifier_rejects_corrupt_coefficients():
    _, model = models()
    model.set_qat(True)
    payload = model.integer_payload()
    report = verify(model, payload)
    assert report['passed'] and len(report['layers']) == 9
    payload['layers']['blocks.0.pw1']['coefficients'][0, 0] += 1
    with pytest.raises(ValueError, match='coefficient mismatch'):
        verify(model, payload)
