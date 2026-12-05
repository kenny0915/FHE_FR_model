"""Function-preserving parameter rescaling before CKKS weight quantization."""
import torch
from youwei_works.fft_qat import ScaleBudget


@torch.no_grad()
def set_float_scale_budget(model, budget):
    """Explicit calibration-only budget change; floating function stays unchanged."""
    if model.qat_enabled or not isinstance(budget, ScaleBudget):
        raise ValueError('set a validated scale budget only on a floating model before calibration')
    model.budget = budget
    model._scale_bits.copy_(model._scale_bits.new_tensor(
        [budget.pw2_bits, budget.dw_bits, budget.pw1_bits]))
    for block in model.blocks:
        block.budget = budget


@torch.no_grad()
def rescale_product_branch(block, dw_gain, gate_gain):
    """u'=a*u, g'=b*g, PW2'=PW2/(a*b); branch output is unchanged in FP.

    Only existing plaintext parameters change. No inference operation, mask or
    polynomial degree is added. The internal product range scales by a*b.
    """
    if dw_gain <= 0 or gate_gain <= 0:
        raise ValueError('equalization gains must be positive')
    block.bn1.weight.mul_(dw_gain)
    block.bn1.bias.mul_(dw_gain)
    block.pw1.weight.div_(dw_gain)
    block.bn2.weight.mul_(gate_gain)
    block.bn2.bias.mul_(gate_gain)
    block.pw2.weight.div_(dw_gain*gate_gain)


@torch.no_grad()
def rebase_qat_scale_budget(model, budget):
    """Reparameterize the existing bilinear QAT graph without changing its lattice.

    DW occurs twice in u*PW1(u). Consequently 2*DW_bits+PW1_bits+PW2_bits,
    rather than the sum of three bits, is invariant under this exact rescaling.
    This is a weight-encoding identity, not a ciphertext scale/rescale proof.
    """
    if not model.qat_enabled or not isinstance(budget, ScaleBudget):
        raise ValueError('rebasing requires an enabled QAT model and validated budget')
    old = model.budget
    if 2*old.dw_bits+old.pw1_bits+old.pw2_bits != 2*budget.dw_bits+budget.pw1_bits+budget.pw2_bits:
        raise ValueError('the bilinear weight-scale invariant must be preserved')
    dw_gain = 2.**(old.dw_bits-budget.dw_bits)
    gate_gain = dw_gain*2.**(old.pw1_bits-budget.pw1_bits)
    for block in model.blocks:
        rescale_product_branch(block, dw_gain, gate_gain)
    model.set_qat(False)
    set_float_scale_budget(model, budget)
    model.set_qat(True)
    return {'source_budget': old.ledger(len(model.blocks))['bits'],
            'destination_budget': budget.ledger(len(model.blocks))['bits'],
            'dw_gain': dw_gain, 'gate_gain': gate_gain,
            'pw1_weight_gain': gate_gain/dw_gain,
            'pw2_weight_gain': 1/(dw_gain*gate_gain),
            'bilinear_weight_scale_bits': old.total_bits+old.dw_bits,
            'additional_training_steps': 0,
            'scope': 'weight-encoding lattice identity; no ciphertext execution'}


def optimizer_groups(model, lr, equalization=None, weight_decay=1e-5):
    """Keep AdamW updates consistent with the rescaled parameter coordinates.

    For theta'=c*theta: LR'=c*LR, eps'=eps/c, decay'=decay/c.
    A shared LR would over-update shrunken BN affine parameters.
    """
    blocks = {row['block']: row for row in (equalization or {}).get('blocks', [])}
    grouped = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        factor = 1.
        parts = name.split('.')
        if len(parts) >= 4 and parts[0] == 'blocks' and int(parts[1]) in blocks:
            row = blocks[int(parts[1])]
            a, b = row['dw_gain'], row['gate_gain']
            suffix = '.'.join(parts[2:])
            if suffix in ('bn1.weight', 'bn1.bias'):
                factor = a
            elif suffix == 'pw1.weight':
                factor = 1/a
            elif suffix in ('bn2.weight', 'bn2.bias'):
                factor = b
            elif suffix == 'pw2.weight':
                factor = 1/(a*b)
        grouped.setdefault(factor, []).append(parameter)
    return [{'params': parameters, 'lr': lr*factor, 'lr_multiplier': factor,
             'eps': 1e-8/factor, 'weight_decay': weight_decay/factor}
            for factor, parameters in grouped.items()]


@torch.no_grad()
def clip_coordinate_grad_norm_(groups, max_norm=5., error_if_nonfinite=True):
    """Clip using original coordinates, accumulating the norm in FP64.

    grad(theta)=c*grad(theta'). Large finite FP32 gradients can overflow a
    FP32 squared-norm sum. With error_if_nonfinite=False, a truly nonfinite
    norm is returned without modifying any gradients, for synchronized skips.
    """
    gradients, norms = [], []
    for group in groups:
        factor = group.get('lr_multiplier', 1.)
        for parameter in group['params']:
            if parameter.grad is not None:
                gradients.append(parameter.grad)
                norms.append(parameter.grad.double().norm(2)*factor)
    if not norms:
        return torch.tensor(0.)
    norm = torch.stack(norms).norm(2)
    if not torch.isfinite(norm):
        if error_if_nonfinite:
            raise FloatingPointError('non-finite gradient in original parameter coordinates')
        return norm
    coefficient = (max_norm/(norm+1e-6)).clamp(max=1.)
    for gradient in gradients:
        # A scalar coefficient below FP32's minimum must not become zero before
        # multiplication with a large gradient. Round only the clipped result.
        gradient.copy_(gradient.double()*coefficient)
    return norm
