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
