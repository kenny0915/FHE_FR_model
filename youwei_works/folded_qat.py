"""Trainable two-input folded DW masks and quantized weighted residual skips.

Optional message-coefficient rounding is a cleartext rescale surrogate. It is
not an RNS ciphertext rescale, key-switch or bootstrapping simulation.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn

from youwei_works.cyclic_model import CyclicQATBlock, CyclicQATNet
from youwei_works.fft_qat import CKKSChannelCodec, packed_pointwise, signed_pointwise_diagonals


@dataclass(frozen=True)
class FoldedPolicy:
    dw_bits: int = 20
    skip_bits: int = 17
    source_quantized: bool = True
    rescale_proxy_bits: int = 0

    def __post_init__(self):
        if any(type(v) is not int or not 0 <= v <= 40
               for v in (self.dw_bits, self.skip_bits, self.rescale_proxy_bits)):
            raise ValueError('folded/proxy scale bits must be integers in [0,40]')
        if type(self.source_quantized) is not bool:
            raise ValueError('source_quantized must be boolean')
        if self.skip_bits > self.dw_bits:
            raise ValueError('folded DW scale must include the skip scale')


def message_roundtrip(x, scale):
    """Channel-fastest real-message coefficient rounding; not ciphertext rescale."""
    b, c, h, w = x.shape
    slots = x.permute(0, 2, 3, 1).reshape(b, h*w*c)
    rounded = CKKSChannelCodec.quantize(slots, scale)
    return rounded.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()


class FoldedQATBlock(CyclicQATBlock):
    def __init__(self, original, policy, index):
        nn.Module.__init__(self)
        self.budget, self.qat_enabled = original.budget, original.qat_enabled
        self.policy, self.index = policy, index
        for name in ('dw', 'pw1', 'pw2', 'bn1', 'bn2', 'bn3', 'gate', 's0', 's1'):
            setattr(self, name, getattr(original, name))

    def encoded_slots(self):
        params = self.effective_parameters()
        dw, bias = params['dw']
        if self.policy.source_quantized:
            dw = CKKSChannelCodec.quantize(dw.T, self.budget.scale('dw'), self.qat_enabled).T
        result = {}
        for branch, skip in enumerate((self.s0, self.s1)):
            result[f'dw.s{branch}'] = ((dw*skip[:, None]).T, 2**self.policy.dw_bits,
                                      bias if branch == 0 else torch.zeros_like(bias))
            result[f'skip.s{branch}'] = (skip[None, :], 2**self.policy.skip_bits, None)
        for name in ('pw1', 'pw2'):
            weight, bias = params[name]
            result[name] = (signed_pointwise_diagonals(weight), self.budget.scale(name), bias)
        return result

    def forward(self, x, prev=None):
        prev = torch.zeros_like(x) if prev is None else prev
        encoded = self.encoded_slots()
        skip = []
        u = None
        for branch, value in enumerate((x, prev)):
            slots, scale, bias = encoded[f'dw.s{branch}']
            weight = CKKSChannelCodec.quantize(slots, scale, self.qat_enabled).T
            part = self.dw(value, weight, bias)
            u = part if u is None else u+part
            slots, scale, _ = encoded[f'skip.s{branch}']
            affine = CKKSChannelCodec.quantize(slots, scale, self.qat_enabled).flatten()
            skip.append(value*affine[None, :, None, None])
        params = self.effective_parameters()
        g = packed_pointwise(u, *params['pw1'], self.budget.scale('pw1'), self.qat_enabled)
        proxy = self.policy.rescale_proxy_bits if self.qat_enabled else 0
        if proxy:
            # W12 operation positions: PW1 and parallel U rescale, then product
            # rescale. A BTS cut outputs U at scale 2^39. Constant-scale message
            # rounding deliberately does not claim to reproduce the RNS errors.
            g = message_roundtrip(g, 2**proxy)
            u = message_roundtrip(u, 2**(39 if self.index >= 1 and (self.index-1) % 3 == 0 else proxy))
        product = u*g
        if proxy:
            product = message_roundtrip(product, 2**proxy)
            skip = [message_roundtrip(value, 2**proxy) for value in skip]
        return skip[0]+skip[1]+packed_pointwise(product, *params['pw2'],
                                               self.budget.scale('pw2'), self.qat_enabled)


class FoldedQATNet(CyclicQATNet):
    def __init__(self, *args, folded_policy=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.folded_policy = (folded_policy if isinstance(folded_policy, FoldedPolicy)
                              else FoldedPolicy(**(folded_policy or {})))
        self.blocks = nn.Sequential(*(FoldedQATBlock(block, self.folded_policy, i)
                                      for i, block in enumerate(self.blocks)))
        self.register_buffer('_folded_spec', torch.tensor(
            [self.folded_policy.dw_bits, self.folded_policy.skip_bits,
             int(self.folded_policy.source_quantized), self.folded_policy.rescale_proxy_bits],
            dtype=torch.int64))

    @classmethod
    def from_model(cls, original, policy):
        if isinstance(original, cls):
            raise ValueError('choose the saved folded policy when resuming a folded checkpoint')
        model = cls(arch_config=original.arch_config, budget=original.budget,
                    qat_enabled=original.qat_enabled, folded_policy=policy)
        model.load_state_dict({**original.state_dict(), '_folded_spec': model._folded_spec}, strict=True)
        return model

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        bits = self._folded_spec.detach().cpu().tolist()
        if bits[2] not in (0, 1):
            raise ValueError('invalid persisted folded source flag')
        self.folded_policy = FoldedPolicy(bits[0], bits[1], bool(bits[2]), bits[3])
        for block in self.blocks:
            block.policy = self.folded_policy
        return result

    def export_metadata(self):
        result = super().export_metadata()
        result.update(format='youwei-cyclic-folded-qat-v1', folded_policy=asdict(self.folded_policy),
                      weighted_scale_budget={'skip_bits': self.folded_policy.skip_bits,
                                             'dw_bits': self.folded_policy.dw_bits-self.folded_policy.skip_bits,
                                             'pw1_bits': self.budget.pw1_bits,
                                             'pw2_bits': self.budget.pw2_bits,
                                             'total_bits': self.folded_policy.dw_bits+self.budget.pw1_bits+self.budget.pw2_bits},
                      folded_linear_scale_product=2**(self.folded_policy.dw_bits+
                                                       self.budget.pw1_bits+self.budget.pw2_bits),
                      quantized='two independent folded DW masks, PW1/PW2 masks, two residual skip masks',
                      rescale_simulation=('cleartext message-coefficient rounding surrogate at W12 operation positions; '
                                          'constant scales, not an RNS/ciphertext/BTS simulation'
                                          if self.folded_policy.rescale_proxy_bits else 'disabled'))
        return result

    @torch.no_grad()
    def integer_payload(self):
        return {**self.export_metadata(), 'layers': encoded_integer_layers(self),
                'deployment_status': 'folded weight masks only; executor dynamic scales and true RNS/BTS need validation'}


@torch.no_grad()
def encoded_integer_layers(model):
    layers = {}
    for i, block in enumerate(model.blocks):
        for name, (slots, scale, bias) in block.encoded_slots().items():
            item = CKKSChannelCodec.integer_payload(slots, scale)
            if bias is not None:
                item['bias_fp'] = bias.detach().cpu()
            item['layout'] = ('signed_diagonal,channel' if name in ('pw1', 'pw2')
                              else 'offset,channel' if name.startswith('dw') else '1,channel')
            layers[f'blocks.{i}.{name}'] = item
    return layers


def verify_folded_export(model, payload):
    return verify_encoded_export(model, payload, ('folded_policy',), label='folded')


@torch.no_grad()
def verify_encoded_export(model, payload, policy_keys, *, label):
    if not model.qat_enabled or not payload.get('qat_enabled'):
        raise ValueError('integer verification requires QAT')
    metadata = model.export_metadata()
    for key in ('codec', 'budget', 'arch_config', 'format', *policy_keys):
        if payload.get(key) != metadata.get(key):
            raise ValueError(f'export metadata mismatch: {key}')
    expected = {f'blocks.{i}.{name}': (slots, scale, bias)
                for i, block in enumerate(model.blocks)
                for name, (slots, scale, bias) in block.encoded_slots().items()}
    if set(expected) != set(payload['layers']):
        raise ValueError(f'export layer set does not match {label} model')
    report = {'passed': True, 'coefficients_checked': 0, 'layers': {}}
    for key, (slots, scale, bias) in expected.items():
        item = payload['layers'][key]
        integers = item['coefficients']
        reference = CKKSChannelCodec.round_coefficients(CKKSChannelCodec.encode(slots)*scale).to(torch.int64).cpu()
        if (integers.dtype != torch.int64 or not torch.equal(integers, reference)
                or item['scale'] != scale or item['ring_degree'] != 65536
                or item['coefficient_stride'] != 65536//(2*slots.shape[-1])):
            raise ValueError(f'{label} integer mismatch: {key}')
        runtime = CKKSChannelCodec.quantize(slots, scale)
        decoded = CKKSChannelCodec.decode(integers.to(slots.device).double()/scale).to(slots.dtype)
        torch.testing.assert_close(decoded, runtime, atol=0, rtol=0)
        if bias is not None:
            torch.testing.assert_close(item['bias_fp'], bias.cpu(), atol=0, rtol=0)
        report['coefficients_checked'] += integers.numel()
        report['layers'][key] = {'runtime_weight_difference': 0., 'scale': scale,
                                 'max_abs_integer': int(integers.abs().max())}
    return report
