"""2D DW checkpoint -> 1D cyclic DW, with BN/gate-folded CKKS weight QAT.

Only the supplied bs architecture is supported. Population BN statistics stay
frozen during fine-tuning. Original parameter names are preserved; a strict
load converts DW kernels explicitly rather than ignoring missing parameters.
"""
from dataclasses import asdict
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from youwei_works.iresnet_iso import IResNetIso, parse_config
from youwei_works.fft_qat import CKKSChannelCodec, ScaleBudget, signed_pointwise_diagonals, packed_pointwise


def map_2d_kernel(weight, side):
    """Correlation tap (dr,dc) -> convolution tap j=-(dr*side+dc) mod side^2.

    Coincident offsets are added. Row-end wrap is intentional: NOT a 2D torus.
    """
    if weight.ndim != 4 or weight.shape[1] != 1 or weight.shape[2] != weight.shape[3]:
        raise ValueError('expected square depthwise [C,1,k,k] weights')
    k = weight.shape[-1]
    if side < 1 or k % 2 != 1:
        raise ValueError('side must be positive and kernel must be odd')
    offsets = torch.arange(k, device=weight.device)-k//2
    indices = (-(offsets[:, None]*side+offsets[None, :])).remainder(side*side)
    return weight.new_zeros(weight.shape[0], side*side).scatter_add(
        1, indices.flatten().expand(weight.shape[0], -1), weight[:, 0].flatten(1))


class CyclicDepthwise(nn.Module):
    def __init__(self, channels, side):
        super().__init__()
        self.side = side
        self.weight = nn.Parameter(torch.zeros(channels, side*side))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix+'weight'
        if key in state_dict and state_dict[key].ndim == 4:
            state_dict[key] = map_2d_kernel(state_dict[key], self.side)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x, weight=None, bias=None):
        if x.ndim != 4 or x.shape[1] != self.weight.shape[0] or x.shape[-2:] != (self.side, self.side):
            raise ValueError('cyclic DW requires [B,C,side,side] with configured dimensions')
        weight = self.weight if weight is None else weight
        flat = x.flatten(2)
        # Spatial FFT implements convolution. The encoder FFT is separate and
        # operates on channel slots BEFORE this convolution.
        spectrum = torch.fft.rfft(flat, dim=-1)
        kernel = torch.fft.rfft(weight, dim=-1)
        y = torch.fft.irfft(spectrum*kernel.unsqueeze(0), n=flat.shape[-1], dim=-1)
        if bias is not None:
            y = y+bias.view(1, -1, 1)
        return y.reshape_as(x)


def fold_bn(weight, bn, gate=1.0):
    if not isinstance(bn, nn.BatchNorm2d) or bn.running_mean is None:
        raise ValueError('QAT requires BatchNorm2d population statistics')
    alpha = bn.weight*torch.rsqrt(bn.running_var+bn.eps)
    gain = alpha*gate
    bias = (bn.bias-bn.running_mean*alpha)*gate
    return weight*gain.reshape((-1,)+(1,)*(weight.ndim-1)), bias


class CyclicQATBlock(nn.Module):
    def __init__(self, original, side, budget):
        super().__init__()
        self.budget, self.qat_enabled = budget, False
        self.dw = CyclicDepthwise(original.channels, side)
        with torch.no_grad():
            self.dw.weight.copy_(map_2d_kernel(original.dw.weight, side))
        for name in ('pw1', 'pw2', 'bn1', 'bn2', 'bn3', 'gate', 's0', 's1'):
            setattr(self, name, getattr(original, name))

    def effective_parameters(self):
        dw, b1 = fold_bn(self.dw.weight, self.bn1)
        pw1, b2 = fold_bn(self.pw1.weight, self.bn2)
        # sigmoid sees only a plaintext parameter and is folded before QAT.
        pw2, b3 = fold_bn(self.pw2.weight, self.bn3, self.gate.sigmoid())
        return {'dw': (dw, b1), 'pw1': (pw1, b2), 'pw2': (pw2, b3)}

    def forward(self, x, prev=None):
        prev = torch.zeros_like(x) if prev is None else prev
        inp = self.s0.view(1, -1, 1, 1)*x+self.s1.view(1, -1, 1, 1)*prev
        params = self.effective_parameters()
        dw, b1 = params['dw']
        dw = CKKSChannelCodec.quantize(dw.T, self.budget.scale('dw'), self.qat_enabled).T
        u = self.dw(inp, dw, b1)
        pw1, b2 = params['pw1']
        g = packed_pointwise(u, pw1, b2, self.budget.scale('pw1'), self.qat_enabled)
        pw2, b3 = params['pw2']
        return inp+packed_pointwise(u*g, pw2, b3, self.budget.scale('pw2'), self.qat_enabled)


class CyclicQATNet(IResNetIso):
    def __init__(self, arch_config='c512d24p16k5bs', budget=None, qat_enabled=True, **kwargs):
        cfg = parse_config(arch_config)
        if cfg['bilinear'] != 's' or cfg['norm'] != 'bn' or cfg['bil_width']:
            raise ValueError('cyclic QAT currently supports square-width bs blocks with BatchNorm only')
        CKKSChannelCodec.constants(cfg['channels'], torch.device('cpu'))
        super().__init__(arch_config=arch_config, **kwargs)
        self.budget = budget if isinstance(budget, ScaleBudget) else ScaleBudget(**(budget or {}))
        self.real_side = self.side
        self.packed_side = 8
        if self.real_side != 7:
            raise ValueError('this packing requires 7x7 real features in an 8x8 grid')
        self.blocks = nn.Sequential(*(CyclicQATBlock(b, self.packed_side, self.budget) for b in self.blocks))
        self.register_buffer('_scale_bits', torch.tensor([self.budget.pw2_bits, self.budget.dw_bits, self.budget.pw1_bits], dtype=torch.int64))
        self.register_buffer('_qat_flag', torch.tensor(bool(qat_enabled)))
        self.set_qat(qat_enabled)
        self.train(self.training)

    def forward(self, x):
        x = self.prelu(self.bn1(self.conv1(x)))
        x = F.pad(x, (0, self.packed_side-self.real_side, 0, self.packed_side-self.real_side))
        prev = None
        for block in self.blocks:
            x, prev = block(x, prev), x
        # All 64 positions remain live in the trunk; crop only at the linear head.
        x = x[:, :, :self.real_side, :self.real_side].contiguous()
        x = self.dropout(torch.flatten(self.bn2(x), 1))
        return self.features(self.fc(x))

    def set_qat(self, enabled):
        self.qat_enabled = bool(enabled)
        self._qat_flag.fill_(self.qat_enabled)
        for block in self.blocks:
            block.qat_enabled = self.qat_enabled

    def train(self, mode=True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state_dict = state_dict.copy()
        baseline = state_dict.get('blocks.0.dw.weight')
        if baseline is not None and baseline.ndim == 4:
            # Original source checkpoints predate these two metadata buffers.
            state_dict.setdefault('_scale_bits', self._scale_bits.clone())
            state_dict.setdefault('_qat_flag', self._qat_flag.clone())
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        bits = self._scale_bits.detach().cpu().tolist()
        self.budget = ScaleBudget(pw2_bits=bits[0], dw_bits=bits[1], pw1_bits=bits[2],
                                 total_bits=sum(bits))
        for block in self.blocks:
            block.budget = self.budget
        self.set_qat(bool(self._qat_flag))
        return result

    def export_metadata(self):
        return {
            'format': 'youwei-cyclic-qat-v1', 'arch_config': self.arch_config,
            'arch_module': str(Path(__file__).resolve()), 'arch_fn': 'iresnet50',
            'input_order': 'rgb', 'act': 'bilinear-s', 'qat_enabled': self.qat_enabled,
            'budget': asdict(self.budget), 'codec': CKKSChannelCodec.name,
            'ring_degree': 65536, 'slots': 32768,
            'packing': 'slot=spatial*C+channel; channel vector repeated over spatial slots',
            'slot_roots': 'exp(i*pi*5^j/N), exponents modulo 2N',
            'dw_definition': 'row-major 8x8 padded grid, length 64; y[t]=sum_j h[j]*x[(t-j)%64]',
            'quantized': 'BN/gate-folded trunk weights; FP biases, skip, stem and head',
            'scale_ledger': self.budget.ledger(self.depth),
        }

    @torch.no_grad()
    def integer_payload(self):
        layers = {}
        for i, block in enumerate(self.blocks):
            for name, (weight, bias) in block.effective_parameters().items():
                slots = weight.T if name == 'dw' else signed_pointwise_diagonals(weight)
                payload = CKKSChannelCodec.integer_payload(slots, self.budget.scale(name))
                payload['bias_fp'] = bias.detach().cpu()
                payload['layout'] = 'offset,channel' if name == 'dw' else 'signed_diagonal[-C+1:C-1],output_channel; G=0'
                layers[f'blocks.{i}.{name}'] = payload
        return {**self.export_metadata(), 'layers': layers,
                'deployment_status': 'periodic masks; target encoder verified separately; bias/skip scale alignment required'}


def load_checkpoint(path, *, budget=None, qat_enabled=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('input_order') != 'rgb':
        raise ValueError('checkpoint must declare RGB input order')
    folded = checkpoint.get('format') == 'youwei-cyclic-folded-qat-v1'
    unweighted = checkpoint.get('format') == 'youwei-cyclic-unweighted-qat-v1'
    weighted_sum = checkpoint.get('format') == 'youwei-cyclic-weighted-sum-qat-v1'
    dyadic_skip = checkpoint.get('format') == 'youwei-cyclic-dyadic-skip-qat-v1'
    encoded_skip = checkpoint.get('format') == 'youwei-cyclic-encoded-skip-qat-v1'
    is_qat = checkpoint.get('format') == 'youwei-cyclic-qat-v1' or folded or unweighted or weighted_sum or dyadic_skip or encoded_skip
    if is_qat and checkpoint.get('codec') != CKKSChannelCodec.name:
        raise ValueError('checkpoint encoder differs from this QAT implementation')
    if is_qat and budget is not None and asdict(budget) != checkpoint['budget']:
        raise ValueError('cannot change a saved QAT scale budget silently')
    model_class, extra = CyclicQATNet, {}
    if encoded_skip:
        from youwei_works.encoded_skip_qat import EncodedSkipQATNet
        model_class, extra = EncodedSkipQATNet, {'encoding_policy': checkpoint['encoding_policy']}
    if folded:
        from youwei_works.folded_qat import FoldedQATNet
        model_class, extra = FoldedQATNet, {'folded_policy': checkpoint['folded_policy']}
    if unweighted:
        from youwei_works.unweighted_skip import UnweightedQATNet
        if checkpoint.get('skip_mode') != 'current_plus_previous' or checkpoint.get('skip_parameters') is not False:
            raise ValueError('invalid unweighted skip metadata')
        model_class = UnweightedQATNet
    if weighted_sum:
        from youwei_works.weighted_sum_qat import WeightedSumQATNet
        model_class, extra = WeightedSumQATNet, {'weighted_sum_policy': checkpoint['weighted_sum_policy']}
    if dyadic_skip:
        from youwei_works.dyadic_skip import DyadicSkipQATNet
        model_class, extra = DyadicSkipQATNet, {'weighted_sum_policy': checkpoint['weighted_sum_policy']}
    model = model_class(arch_config=checkpoint['arch_config'], **extra,
                         budget=checkpoint.get('budget', budget),
                         qat_enabled=checkpoint.get('qat_enabled', False)
                         if qat_enabled is None else qat_enabled)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    if is_qat and (asdict(model.budget) != checkpoint['budget']
                   or model.qat_enabled != checkpoint['qat_enabled']):
        raise ValueError('checkpoint metadata disagrees with persistent scale/mode buffers')
    if folded and model.export_metadata()['folded_policy'] != checkpoint['folded_policy']:
        raise ValueError('checkpoint folded metadata disagrees with persistent buffers')
    if encoded_skip:
        metadata = model.export_metadata()
        for key in ('encoding_policy', 'weighted_scale_budget', 'skip_mode', 'encoding_scope', 'scale_ledger'):
            if metadata[key] != checkpoint.get(key):
                raise ValueError(f'checkpoint encoded-skip metadata disagrees with model: {key}')
    if weighted_sum or dyadic_skip:
        metadata = model.export_metadata()
        for key in ('weighted_sum_policy', 'weighted_scale_budget', 'skip_mode', 'skip_parameters', 'scheme3'):
            if metadata[key] != checkpoint.get(key):
                raise ValueError(f'checkpoint weighted-sum metadata disagrees with model: {key}')
        if dyadic_skip:
            for key in ('dyadic_skip_policy', 'block_skip_scalars'):
                if metadata[key] != checkpoint.get(key):
                    raise ValueError(f'checkpoint dyadic metadata disagrees with model: {key}')
    if qat_enabled is not None:
        model.set_qat(qat_enabled)
    return model, checkpoint


def iresnet50(pretrained=False, progress=True, **kwargs):
    if pretrained:
        raise ValueError('load a supplied checkpoint explicitly')
    return CyclicQATNet(**kwargs)
