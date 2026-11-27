import torch
from youwei_works.cyclic_model import CyclicQATNet, load_checkpoint
from youwei_works.iresnet_iso import IResNetIso
from youwei_works.progressive_recovery import ProgressiveStudent, teacher_features, mixing_fraction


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
