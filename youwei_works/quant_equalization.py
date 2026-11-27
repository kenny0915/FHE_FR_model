"""Function-preserving parameter rescaling before CKKS weight quantization."""
import torch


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
