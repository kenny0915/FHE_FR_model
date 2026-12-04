"""Fixed current+previous skip, with no learned skip parameters or masks."""
from pathlib import Path

from torch import nn

from youwei_works.cyclic_model import CyclicQATBlock, CyclicQATNet
from youwei_works.fft_qat import CKKSChannelCodec, packed_pointwise


class UnweightedBlock(CyclicQATBlock):
    def __init__(self, original):
        nn.Module.__init__(self)
        self.budget, self.qat_enabled = original.budget, original.qat_enabled
        for name in ('dw', 'pw1', 'pw2', 'bn1', 'bn2', 'bn3', 'gate'):
            setattr(self, name, getattr(original, name))

    def forward(self, x, prev=None):
        inp = x if prev is None else x+prev
        return self.forward_input(inp)

    def forward_input(self, inp):
        """Existing branch; training-only skip homotopy may supply its input."""
        params = self.effective_parameters()
        dw, bias = params['dw']
        dw = CKKSChannelCodec.quantize(dw.T, self.budget.scale('dw'), self.qat_enabled).T
        u = self.dw(inp, dw, bias)
        g = packed_pointwise(u, *params['pw1'], self.budget.scale('pw1'), self.qat_enabled)
        return inp+packed_pointwise(u*g, *params['pw2'], self.budget.scale('pw2'), self.qat_enabled)


class UnweightedQATNet(CyclicQATNet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.blocks = nn.Sequential(*(UnweightedBlock(block) for block in self.blocks))

    @classmethod
    def from_model(cls, original):
        if isinstance(original, cls):
            raise ValueError('model already uses unweighted skips')
        model = cls(arch_config=original.arch_config, budget=original.budget,
                    qat_enabled=original.qat_enabled)
        state = {name: value for name, value in original.state_dict().items()
                 if not name.endswith(('.s0', '.s1')) and name != '_folded_spec'}
        model.load_state_dict(state, strict=True)
        return model

    def export_metadata(self):
        result = super().export_metadata()
        result.update(format='youwei-cyclic-unweighted-qat-v1',
                      arch_module=str(Path(__file__).resolve()), arch_fn='iresnet50',
                      skip_mode='current_plus_previous',
                      skip_parameters=False, skip_plaintext_multiplications=0,
                      quantized='BN/gate-folded DW/PW weights; floating biases, stem/head; direct skip adds')
        result['scale_ledger']['unbudgeted'] = [value for value in result['scale_ledger']['unbudgeted']
                                               if value != 's0/s1 skip affines']
        return result


def iresnet50(pretrained=False, progress=True, **kwargs):
    if pretrained:
        raise ValueError('load a supplied checkpoint explicitly')
    return UnweightedQATNet(**kwargs)
