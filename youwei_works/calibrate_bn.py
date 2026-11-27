"""Sequential population-BN calibration for the changed cyclic topology.

Uses training images only. No clipping, masking or extra inference operations
are added: calibrated statistics are still folded into the existing linears.
"""
import torch
from torch.nn import functional as F


@torch.no_grad()
def scale_residual_gates(model, factor):
    if not 0 < factor <= 1:
        raise ValueError('residual gate factor must be in (0,1]')
    if model.qat_enabled:
        raise ValueError('gate initialization is for floating-point cyclic recovery')
    if factor == 1:
        return
    for block in model.blocks:
        block.gate.copy_(torch.logit(block.gate.sigmoid()*factor))


@torch.no_grad()
def calibrate_cyclic_bn(model, images):
    if model.qat_enabled:
        raise ValueError('calibrate the floating-point cyclic model before QAT')
    if len(images) < 2:
        raise ValueError('BN calibration requires at least two training images')
    model.eval()
    report = {'images': len(images), 'source': 'training data only', 'blocks': []}

    def population(raw, bn):
        if not torch.isfinite(raw).all():
            raise FloatingPointError('non-finite input during sequential BN calibration')
        var, mean = torch.var_mean(raw.double(), dim=(0, 2, 3), unbiased=False)
        bn.running_mean.copy_(mean.to(bn.running_mean))
        bn.running_var.copy_(var.to(bn.running_var))
        return F.batch_norm(raw, bn.running_mean, bn.running_var,
                            bn.weight, bn.bias, training=False, eps=bn.eps)

    x = model.prelu(model.bn1(model.conv1(images)))
    x = F.pad(x, (0, model.packed_side-model.real_side, 0, model.packed_side-model.real_side))
    prev = torch.zeros_like(x)
    for i, block in enumerate(model.blocks):
        inp = block.s0[None, :, None, None]*x+block.s1[None, :, None, None]*prev
        u = population(block.dw(inp), block.bn1)
        g = population(F.conv2d(u, block.pw1.weight), block.bn2)
        branch = population(F.conv2d(u*g, block.pw2.weight), block.bn3)
        out = inp+block.gate.sigmoid()*branch
        if not torch.isfinite(out).all():
            raise FloatingPointError(f'non-finite block {i} after BN calibration')
        report['blocks'].append({'block': i, 'max_abs': float(out.abs().max())})
        x, prev = out, x
    return report
