"""Training-only teacher forcing and block distillation for pure cyclic64 exports."""
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def teacher_features(model, images):
    if model.bilinear != 's':
        raise ValueError('progressive recovery requires the original bs teacher')
    x = model.prelu(model.bn1(model.conv1(images)))
    states, prev = [x], None
    for block in model.blocks:
        x, prev = block(x, prev), x
        states.append(x)
    embedding = model.features(model.fc(model.dropout(model.bn2(x).flatten(1))))
    return embedding, states


def mixing_fraction(step, local_steps, ramp_steps):
    if step <= local_steps:
        return 0.
    return min(1., (step-local_steps)/max(1, ramp_steps))


class ProgressiveStudent(nn.Module):
    def __init__(self, student, freeze_endpoints=True):
        super().__init__()
        if student.qat_enabled:
            raise ValueError('progressive recovery is floating point only')
        self.student = student
        if freeze_endpoints:
            for name in ('conv1', 'bn1', 'prelu', 'bn2', 'fc', 'features'):
                getattr(student, name).requires_grad_(False)

    def forward(self, images, states, mix):
        if not 0 <= mix <= 1 or len(states) != len(self.student.blocks)+1:
            raise ValueError('invalid teacher mixing fraction or state count')
        student = self.student
        pad = (0, student.packed_side-student.real_side, 0, student.packed_side-student.real_side)
        x = F.pad(student.prelu(student.bn1(student.conv1(images))), pad)
        prev = torch.zeros_like(x)
        losses, peaks = [], []
        for i, block in enumerate(student.blocks):
            teacher_x = F.pad(states[i], pad)
            teacher_prev = torch.zeros_like(x) if i == 0 else F.pad(states[i-1], pad)
            inp = mix*x+(1-mix)*teacher_x
            previous = mix*prev+(1-mix)*teacher_prev
            out = block(inp, previous)
            target = F.pad(states[i+1], pad)
            # Padding is a loss target only. Forward keeps all 64 positions live.
            loss = (out-target).square().mean()/target.square().mean().clamp_min(1e-6)
            losses.append(loss)
            peaks.append(out.detach().abs().amax())
            x, prev = out, x
        x = x[:, :, :student.real_side, :student.real_side].contiguous()
        embedding = student.features(student.fc(student.dropout(student.bn2(x).flatten(1))))
        return embedding, torch.stack(losses), torch.stack(peaks)
