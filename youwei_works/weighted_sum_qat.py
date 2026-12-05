"""Scheme 3 QAT with a quantized weighted sum followed by one cyclic DW."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from youwei_works.cyclic_model import CyclicQATBlock, CyclicQATNet
from youwei_works.fft_qat import CKKSChannelCodec, signed_diagonals_to_matrices, signed_pointwise_diagonals
from youwei_works.folded_qat import encoded_integer_layers, message_roundtrip


WEIGHTED_SUM_FORMAT = 'youwei-cyclic-weighted-sum-qat-v1'


@dataclass(frozen=True)
class WeightedSumPolicy:
    skip_bits: int = 8
    rescale_proxy: bool = False

    def __post_init__(self):
        if type(self.skip_bits) is not int or not 0 < self.skip_bits < 20:
            raise ValueError('skip bits must leave a positive part of the 20-bit skip/DW budget')
        if type(self.rescale_proxy) is not bool:
            raise ValueError('rescale_proxy must be boolean')

    @property
    def dw_bits(self):
        return 20 - self.skip_bits


def scheme3_ledger(depth):
    """Nominal message scales from the measured residual-after-add HE schedule."""
    profile = json.loads((Path(__file__).parent/'he_sam4'/'profile.json').read_text())
    q = profile['q']
    if any(q[level].bit_length() != 28 for level in range(4, 10)):
        raise ValueError('scheme 3 needs the six SAM4 28-bit compute primes')
    period = []
    state = 34.5
    for level, boost in ((9, 6), (7, 1), (5, 0)):
        shared_q, product_q = math.log2(q[level]), math.log2(q[level-1])
        pw1 = state + 26 - shared_q
        parallel_dw = state + 20 + boost - shared_q
        activation = pw1 + parallel_dw - product_q
        period.append({'dw_pw1_level': level, 'product_level': level-1, 'pw2_level': level-2,
                       'pw1_log_scale': pw1, 'parallel_dw_log_scale': parallel_dw,
                       'activation_log_scale': activation, 'residual_log_scale': activation + 2})
        state = activation + 2
    return {'cut_after_residual_blocks': list(range(1, depth, 3)),
            'bts_operands': ['current_residual', 'previous_residual'],
            'sam4_profile_sha256': hashlib.sha256(
                json.dumps(profile, sort_keys=True, separators=(',', ':')).encode('ascii')).hexdigest(),
            's2c_input_level': 3, 'post_bts_compute_level': 9,
            'post_bts_log_scale': 34.5, 'bts_message_ratio_log2': 8,
            'period': period}


def pointwise_from_slots(x, slots, scale, bias, enabled):
    centre, following, previous = signed_diagonals_to_matrices(CKKSChannelCodec.quantize(slots, scale, enabled))
    flat = x.flatten(2)
    return (F.conv2d(x, centre, bias)
            + F.conv2d(flat.roll(-1, dims=-1).reshape_as(x), following)
            + F.conv2d(flat.roll(1, dims=-1).reshape_as(x), previous))


class WeightedSumQATBlock(CyclicQATBlock):
    def __init__(self, original, policy, nominal_scales):
        nn.Module.__init__(self)
        self.budget, self.qat_enabled = original.budget, original.qat_enabled
        self.policy, self.nominal_scales = policy, nominal_scales
        self.training_extra_bits = 0
        for name in ('dw', 'pw1', 'pw2', 'bn1', 'bn2', 'bn3', 'gate', 's0', 's1'):
            setattr(self, name, getattr(original, name))

    def encoded_slots(self, extra_bits=0):
        params = self.effective_parameters()
        dw, bias = params['dw']
        skip_scale = 2**(self.policy.skip_bits + extra_bits)
        masks = {'skip.s0': (self.s0[None, :], skip_scale, None),
                 'skip.s1': (self.s1[None, :], skip_scale, None),
                 'dw': (dw.T, 2**(self.policy.dw_bits + extra_bits), bias)}
        for name in ('pw1', 'pw2'):
            weight, bias = params[name]
            masks[name] = (signed_pointwise_diagonals(weight), self.budget.scale(name), bias)
        return masks

    def forward(self, x, prev=None):
        prev = torch.zeros_like(x) if prev is None else prev
        extra_bits = self.training_extra_bits if self.training else 0
        masks = self.encoded_slots(extra_bits)
        return self.forward_input(self.skip_input(x, prev, masks), masks)

    def skip_input(self, x, prev=None, masks=None):
        prev = torch.zeros_like(x) if prev is None else prev
        if masks is None:
            masks = self.encoded_slots(self.training_extra_bits if self.training else 0)
        def skip_weight(name):
            slots, scale, _ = masks[name]
            return CKKSChannelCodec.quantize(slots, scale, self.qat_enabled).reshape(1, -1, 1, 1)

        return x*skip_weight('skip.s0') + prev*skip_weight('skip.s1')

    def forward_input(self, m, masks=None):
        extra_bits = self.training_extra_bits if self.training else 0
        if masks is None:
            masks = self.encoded_slots(extra_bits)
        slots, scale, bias = masks['dw']
        u = self.dw(m, CKKSChannelCodec.quantize(slots, scale, self.qat_enabled).T, bias)
        proxy = self.qat_enabled and self.policy.rescale_proxy and extra_bits == 0
        pw1, pw1_scale, pw1_bias = masks['pw1']
        g = pointwise_from_slots(u, pw1, pw1_scale, None if proxy else pw1_bias, self.qat_enabled)
        if proxy:
            g = message_roundtrip(g, 2**self.nominal_scales['pw1_log_scale'])
            g = g + pw1_bias[None, :, None, None]
            u = message_roundtrip(u, 2**self.nominal_scales['parallel_dw_log_scale'])
        product = u*g
        if proxy:
            product = message_roundtrip(product, 2**self.nominal_scales['activation_log_scale'])
        return m + pointwise_from_slots(product, *masks['pw2'], self.qat_enabled)


class WeightedSumQATNet(CyclicQATNet):
    def __init__(self, *args, weighted_sum_policy=None, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.budget.dw_bits, self.budget.pw1_bits, self.budget.pw2_bits, self.budget.total_bits) != (20, 6, 2, 28):
            raise ValueError('scheme 3 needs the saved 20/6/2 budget, with 20 split between skip and DW')
        policy = (weighted_sum_policy if isinstance(weighted_sum_policy, WeightedSumPolicy)
                  else WeightedSumPolicy(**(weighted_sum_policy or {})))
        self.weighted_sum_policy = policy
        self.he_schedule = scheme3_ledger(len(self.blocks))
        self.blocks = nn.Sequential(*(WeightedSumQATBlock(block, policy, self.he_schedule['period'][(i+1) % 3])
                                      for i, block in enumerate(self.blocks)))
        self.register_buffer('_weighted_sum_spec', torch.tensor([policy.skip_bits, int(policy.rescale_proxy)]))

    @classmethod
    def from_model(cls, original, policy):
        if original.export_metadata().get('skip_parameters') is False:
            raise ValueError('initial checkpoint must supply learned s0/s1 weights')
        model = cls(arch_config=original.arch_config, budget=original.budget,
                    qat_enabled=original.qat_enabled, weighted_sum_policy=policy)
        state = {k: v for k, v in original.state_dict().items()
                 if k not in ('_folded_spec', '_weighted_sum_spec')}
        model.load_state_dict({**state, '_weighted_sum_spec': model._weighted_sum_spec}, strict=True)
        return model

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        skip_bits, proxy = self._weighted_sum_spec.detach().cpu().tolist()
        if proxy not in (0, 1):
            raise ValueError('invalid saved scheme 3 proxy flag')
        self.weighted_sum_policy = WeightedSumPolicy(skip_bits, bool(proxy))
        for block in self.blocks:
            block.policy = self.weighted_sum_policy
        return result

    def set_training_extra_bits(self, bits):
        if type(bits) is not int or not 0 <= bits <= 16:
            raise ValueError('training extra bits must be an integer in [0,16]')
        for block in self.blocks:
            block.training_extra_bits = bits

    def export_metadata(self):
        policy = self.weighted_sum_policy
        scales = {'skip_bits': policy.skip_bits, 'dw_bits': policy.dw_bits,
                  'pw1_bits': 6, 'pw2_bits': 2, 'total_bits': 28}
        result = super().export_metadata()
        result.update(format=WEIGHTED_SUM_FORMAT, arch_module=str(Path(__file__).resolve()),
                      skip_mode='weighted_sum_then_dw', skip_parameters=True,
                      weighted_sum_policy=asdict(policy), weighted_scale_budget=scales,
                      scheme3=self.he_schedule,
                      quantized='two s masks, one BN-folded DW, PW1 and gate/BN-folded PW2 masks',
                      rescale_simulation=('scheme3 message rounding at PW1, parallel DW and product'
                                          if policy.rescale_proxy else 'disabled'))
        result['scale_ledger'] = {
            'definition': 'each of the two parallel skip masks contributes the same skip scale once',
            'bits': scales, 'shared_order': ['previous_pw2', 'weighted_sum', 'dw', 'pw1'],
            'scale_product': 2**28, 'cut_after_residual_blocks': self.he_schedule['cut_after_residual_blocks'],
        }
        return result

    @torch.no_grad()
    def integer_payload(self):
        return {**self.export_metadata(), 'layers': encoded_integer_layers(self),
                'deployment_status': 'single DW masks and scheme 3 scale ledger; true HE still requires verification'}


def iresnet50(pretrained=False, progress=True, **kwargs):
    if pretrained:
        raise ValueError('load a supplied checkpoint explicitly')
    return WeightedSumQATNet(**kwargs)
