"""One cyclic DW with two shared dyadic skip scalars per block.

Dyadic rounding is applied to plaintext model parameters, even in floating
DW/PW recovery. The encrypted path only multiplies by constant masks.
"""
from pathlib import Path

import torch
from torch import nn

from youwei_works.fft_qat import CKKSChannelCodec
from youwei_works.weighted_sum_qat import (
    WeightedSumPolicy, WeightedSumQATBlock, WeightedSumQATNet,
)


DYADIC_SKIP_FORMAT = 'youwei-cyclic-dyadic-skip-qat-v1'
DYADIC_SKIP_MODE = 'block_dyadic_weighted_sum_then_dw'


def dyadic_value(parameter, bits):
    """Half-away-from-zero scalar projection with a straight-through gradient."""
    scaled = parameter.double()*2**bits
    rounded = CKKSChannelCodec.round_coefficients(scaled)/2**bits
    return parameter+(rounded.to(parameter.dtype)-parameter).detach()


class DyadicSkipBlock(WeightedSumQATBlock):
    def __init__(self, original, policy, nominal_scales):
        super().__init__(original, policy, nominal_scales)
        self.s0 = nn.Parameter(original.s0.detach().mean().reshape(1).clone())
        self.s1 = nn.Parameter(original.s1.detach().mean().reshape(1).clone())

    def scalar_values(self):
        return tuple(dyadic_value(s, self.policy.skip_bits) for s in (self.s0, self.s1))

    def encoded_slots(self, extra_bits=0):
        masks = super().encoded_slots(extra_bits)
        channels = self.dw.weight.shape[0]
        for name, scalar in zip(('skip.s0', 'skip.s1'), self.scalar_values()):
            masks[name] = (scalar.reshape(1, 1).expand(1, channels),
                           2**(self.policy.skip_bits+extra_bits), None)
        return masks

    def skip_input(self, x, prev=None, masks=None):
        # A constant dyadic mask encodes exactly as its integer DC coefficient.
        # Its decoded values are identical, so no FFT fake-quantization is
        # needed for the two scalar multiplications in the runtime forward.
        prev = torch.zeros_like(x) if prev is None else prev
        if masks is None:
            a, b = self.scalar_values()
        else:
            a, b = (masks[name][0][0, 0] for name in ('skip.s0', 'skip.s1'))
        return x*a+prev*b


class DyadicSkipQATNet(WeightedSumQATNet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.blocks = nn.Sequential(*(DyadicSkipBlock(block, self.weighted_sum_policy,
                                                      block.nominal_scales)
                                      for block in self.blocks))

    @classmethod
    def from_model(cls, original, policy):
        if original.export_metadata().get('skip_parameters') is False:
            raise ValueError('dyadic conversion requires a checkpoint with source skip weights')
        model = cls(arch_config=original.arch_config, budget=original.budget,
                    qat_enabled=original.qat_enabled, weighted_sum_policy=policy)
        parameter = next(original.parameters())
        model.to(device=parameter.device, dtype=parameter.dtype)
        state = {k: v for k, v in original.state_dict().items()
                 if k not in ('_folded_spec', '_weighted_sum_spec')}
        for i, block in enumerate(original.blocks):
            # When explicitly changing denominator precision, start from the
            # source inference scalars, not its latent continuous parameters.
            scalars = (block.scalar_values() if isinstance(original, cls)
                       and policy != original.weighted_sum_policy else (block.s0, block.s1))
            for name, value in zip(('s0', 's1'), scalars):
                state[f'blocks.{i}.{name}'] = value.detach().mean().reshape(1).clone()
        model.load_state_dict({**state, '_weighted_sum_spec': model._weighted_sum_spec}, strict=True)
        return model

    def export_metadata(self):
        result = super().export_metadata()
        bits = self.weighted_sum_policy.skip_bits
        values = []
        for i, block in enumerate(self.blocks):
            a, b = (float(s.detach()) for s in block.scalar_values())
            values.append({'block': i, 'current': a, 'previous': b,
                           'current_numerator': round(a*2**bits),
                           'previous_numerator': round(b*2**bits)})
        result.update(format=DYADIC_SKIP_FORMAT, arch_module=str(Path(__file__).resolve()),
                      skip_mode=DYADIC_SKIP_MODE,
                      dyadic_skip_policy={'parameters_per_block': 2, 'denominator_bits': bits,
                                           'rounding': 'half-away-from-zero',
                                           'active_during_floating_recovery': True},
                      block_skip_scalars=values,
                      quantized='two constant dyadic skip masks, one DW, PW1 and PW2; FP biases/stem/head')
        return result

    @torch.no_grad()
    def freeze_skip_scalars(self):
        """Snap latent parameters to their inference dyadics and freeze them.

        This preserves the current forward exactly. Subsequent updates adapt
        DW/PW/head to one fixed set of masks instead of moving grid boundaries.
        """
        for block in self.blocks:
            for parameter, value in zip((block.s0, block.s1), block.scalar_values()):
                parameter.copy_(value)
                parameter.grad = None
                parameter.requires_grad_(False)


@torch.no_grad()
def verify_dyadic_export(model, payload):
    from youwei_works.folded_qat import verify_encoded_export
    report = verify_encoded_export(model, payload,
                                  ('weighted_sum_policy', 'weighted_scale_budget', 'scheme3',
                                   'skip_mode', 'dyadic_skip_policy', 'block_skip_scalars'),
                                  label='block-dyadic')
    exact = {}
    for i, block in enumerate(model.blocks):
        for name, scalar in zip(('skip.s0', 'skip.s1'), block.scalar_values()):
            key = f'blocks.{i}.{name}'
            item = payload['layers'][key]
            coefficients = item['coefficients']
            expected = int(float(scalar.detach())*item['scale'])
            if (coefficients.shape != (1, 2*model.channels)
                    or int(coefficients[0, 0]) != expected
                    or torch.count_nonzero(coefficients[:, 1:]).item()):
                raise ValueError(f'dyadic mask is not the exact constant polynomial: {key}')
            exact[key] = {'numerator': expected, 'scale': item['scale'],
                          'nonzero_off_dc': 0, 'encoding_error': 0.}
    report['exact_dyadic_skip_masks'] = exact
    return report


def iresnet50(pretrained=False, progress=True, **kwargs):
    if pretrained:
        raise ValueError('load a supplied checkpoint explicitly')
    return DyadicSkipQATNet(**kwargs)
