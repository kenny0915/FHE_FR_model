"""Training-only teacher forcing and block distillation for pure cyclic64 exports."""
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def teacher_features(model, images):
    if model.bilinear != 's':
        raise ValueError('progressive recovery requires the original bs teacher')
    x = model.prelu(model.bn1(model.conv1(images)))
    cyclic = hasattr(model, 'packed_side')
    if cyclic:
        x = F.pad(x, (0, model.packed_side-model.real_side, 0, model.packed_side-model.real_side))
    states, prev = [x], None
    for block in model.blocks:
        x, prev = block(x, prev), x
        states.append(x)
    if cyclic:
        x = x[:, :, :model.real_side, :model.real_side].contiguous()
    embedding = model.features(model.fc(model.dropout(model.bn2(x).flatten(1))))
    return embedding, states


def mixing_fraction(step, local_steps, ramp_steps):
    if step <= local_steps:
        return 0.
    return min(1., (step-local_steps)/max(1, ramp_steps))


class ProgressiveStudent(nn.Module):
    def __init__(self, student, freeze_endpoints=True, allow_qat=False, train_head=False,
                 skip_anchors=None, feature_state_gains=None):
        super().__init__()
        if student.qat_enabled and not allow_qat:
            raise ValueError('QAT requires an explicit allow_qat=True training wrapper')
        self.student = student
        if feature_state_gains is not None:
            feature_state_gains = torch.as_tensor(feature_state_gains)
            if (feature_state_gains.shape != (len(student.blocks)+1, student.channels)
                    or not torch.isfinite(feature_state_gains).all() or (feature_state_gains <= 0).any()):
                raise ValueError('feature-loss channel gains must match every positive teacher state scale')
        self.register_buffer('_feature_state_gains', feature_state_gains)
        if skip_anchors is not None:
            metadata = student.export_metadata()
            scalar_skip = metadata.get('skip_mode') == 'block_dyadic_weighted_sum_then_dw'
            if len(skip_anchors) != len(student.blocks) or not (scalar_skip or metadata.get('skip_parameters') is False):
                raise ValueError('skip transition requires one anchor pair per unweighted or block-dyadic block')
            self.register_buffer('_skip_anchors', torch.stack([torch.stack(pair) for pair in skip_anchors]))
        else:
            self.register_buffer('_skip_anchors', None)
        if freeze_endpoints:
            for name in ('conv1', 'bn1', 'prelu', 'bn2', 'fc', 'features'):
                getattr(student, name).requires_grad_(False)
        if train_head:
            # Adapt the existing linear readout to the changed trunk features.
            # Population BN statistics and the inference graph remain fixed.
            for name in ('bn2', 'fc', 'features'):
                getattr(student, name).requires_grad_(True)

    def forward(self, images, states, mix, skip_mix=1.):
        if not 0 <= mix <= 1 or len(states) != len(self.student.blocks)+1:
            raise ValueError('invalid teacher mixing fraction or state count')
        if not 0 <= skip_mix <= 1 or (skip_mix != 1 and self._skip_anchors is None):
            raise ValueError('skip transition requires fixed training anchors and a fraction in [0,1]')
        student = self.student
        pad = (0, student.packed_side-student.real_side, 0, student.packed_side-student.real_side)
        def pack(state):
            if state.shape[-2:] == (student.packed_side, student.packed_side):
                return state
            if state.shape[-2:] == (student.real_side, student.real_side):
                return F.pad(state, pad)
            raise ValueError('teacher state must use the real or packed spatial grid')
        x = F.pad(student.prelu(student.bn1(student.conv1(images))), pad)
        prev = torch.zeros_like(x)
        losses, peaks = [], []
        for i, block in enumerate(student.blocks):
            teacher_x = pack(states[i])
            teacher_prev = torch.zeros_like(x) if i == 0 else pack(states[i-1])
            inp = mix*x+(1-mix)*teacher_x
            previous = mix*prev+(1-mix)*teacher_prev
            if skip_mix < 1:
                weights = self._skip_anchors[i]
                weighted = weights[0][None, :, None, None]*inp+weights[1][None, :, None, None]*previous
                destination = (block.skip_input(inp, previous) if hasattr(block, 'scalar_values')
                               else inp+previous)
                block_input = (1-skip_mix)*weighted+skip_mix*destination
                out = block.forward_input(block_input)
            else:
                out = block(inp, previous)
            target = pack(states[i+1])
            # Padding is a loss target only. Forward keeps all 64 positions live.
            metric_out, metric_target = out, target
            if self._feature_state_gains is not None:
                gain = self._feature_state_gains[i+1][None, :, None, None]
                metric_out, metric_target = out/gain, target/gain
            loss = (metric_out-metric_target).square().mean()/metric_target.square().mean().clamp_min(1e-6)
            losses.append(loss)
            peaks.append(out.detach().abs().amax())
            x, prev = out, x
        x = x[:, :, :student.real_side, :student.real_side].contiguous()
        embedding = student.features(student.fc(student.dropout(student.bn2(x).flatten(1))))
        return embedding, torch.stack(losses), torch.stack(peaks)
