"""32-bit four-factor weight encoding, including vector skips and trunk biases.

No ciphertext rescale/BTS simulation. Bias scale is an explicit message-scale
assumption, separate from the multiplicative weight-scale product.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import torch
from torch import nn
from youwei_works.cyclic_model import CyclicQATBlock, CyclicQATNet
from youwei_works.fft_qat import CKKSChannelCodec, ScaleBudget, signed_pointwise_diagonals
from youwei_works.weighted_sum_qat import pointwise_from_slots
from youwei_works.folded_qat import encoded_integer_layers, verify_encoded_export

FORMAT = 'youwei-cyclic-encoded-skip-qat-v1'


@dataclass(frozen=True)
class EncodingPolicy:
    skip_bits: int = 8
    dw_bits: int = 16
    pw1_bits: int = 6
    pw2_bits: int = 2
    bias_bits: int = 32
    folded_dw: bool = False

    def __post_init__(self):
        if any(type(v) is not int or not 1 <= v <= 40 for k, v in asdict(self).items() if k != 'folded_dw'):
            raise ValueError('encoding scale bits must be integers in [1,40]')
        if sum(getattr(self, n+'_bits') for n in ('skip','dw','pw1','pw2')) != 32:
            raise ValueError('skip+DW+PW1+PW2 must share exactly32 bits')
        if type(self.folded_dw) is not bool:
            raise ValueError('folded_dw must be boolean')

    def budget(self):
        return ScaleBudget(self.pw2_bits, self.skip_bits+self.dw_bits, self.pw1_bits, 32)


class EncodedSkipBlock(CyclicQATBlock):
    def __init__(self, original, policy):
        nn.Module.__init__(self)
        self.budget, self.qat_enabled = original.budget, original.qat_enabled
        self.policy = policy
        for name in ('dw','pw1','pw2','bn1','bn2','bn3','gate','s0','s1'):
            setattr(self, name, getattr(original, name))

    def encoded_slots(self):
        p = self.policy
        params = self.effective_parameters()
        dw, _ = params['dw']
        result = {f'skip.s{i}': (s[None, :], 2**p.skip_bits, None)
                  for i, s in enumerate((self.s0, self.s1))}
        if p.folded_dw:
            for i, s in enumerate((self.s0,self.s1)):
                result[f'dw.s{i}'] = ((dw*s[:, None]).T, 2**(p.skip_bits+p.dw_bits), None)
        else:
            result['dw'] = (dw.T, 2**p.dw_bits, None)
        for name in ('pw1','pw2'):
            result[name] = (signed_pointwise_diagonals(params[name][0]), 2**getattr(p,name+'_bits'), None)
        for name, (_, bias) in params.items():
            result[f'bias.{name}'] = (bias[None,:], 2**p.bias_bits, None)
        return result

    def forward(self, x, prev=None):
        prev = torch.zeros_like(x) if prev is None else prev
        masks = self.encoded_slots()
        def q(name):
            slots, scale, _ = masks[name]
            return CKKSChannelCodec.quantize(slots, scale, self.qat_enabled)
        m = x*q('skip.s0').view(1,-1,1,1)+prev*q('skip.s1').view(1,-1,1,1)
        bias = {n:q('bias.'+n).flatten() for n in ('dw','pw1','pw2')}
        if self.policy.folded_dw:
            u = self.dw(x,q('dw.s0').T)+self.dw(prev,q('dw.s1').T)+bias['dw'][None,:,None,None]
        else:
            u = self.dw(m,q('dw').T,bias['dw'])
        g = pointwise_from_slots(u, *masks['pw1'][:2], bias['pw1'], self.qat_enabled)
        return m+pointwise_from_slots(u*g,*masks['pw2'][:2],bias['pw2'],self.qat_enabled)


class EncodedSkipQATNet(CyclicQATNet):
    def __init__(self, *args, encoding_policy=None, **kwargs):
        policy = encoding_policy if isinstance(encoding_policy,EncodingPolicy) else EncodingPolicy(**(encoding_policy or {}))
        if 'budget' not in kwargs: kwargs['budget'] = policy.budget()
        super().__init__(*args,**kwargs)
        if self.budget != policy.budget(): raise ValueError('saved budget and encoding policy differ')
        self.encoding_policy = policy
        self.blocks = nn.Sequential(*(EncodedSkipBlock(b,policy) for b in self.blocks))
        self.register_buffer('_encoding_spec',torch.tensor([policy.skip_bits,policy.dw_bits,policy.pw1_bits,
                                                           policy.pw2_bits,policy.bias_bits,int(policy.folded_dw)]))

    @classmethod
    def from_model(cls, original, policy):
        model = cls(arch_config=original.arch_config,encoding_policy=policy,qat_enabled=original.qat_enabled)
        state = {k:v for k,v in original.state_dict().items() if k not in
                 ('_scale_bits','_folded_spec','_weighted_sum_spec','_encoding_spec')}
        if state['blocks.0.s0'].shape != model.blocks[0].s0.shape:
            raise ValueError('source must supply full per-channel skip weights')
        state.update(_scale_bits=model._scale_bits,_encoding_spec=model._encoding_spec)
        model.load_state_dict(state,strict=True)
        return model

    def load_state_dict(self,state_dict,strict=True,assign=False):
        result = super().load_state_dict(state_dict,strict=strict,assign=assign)
        s,d,p1,p2,b,f = self._encoding_spec.cpu().tolist()
        if f not in (0,1): raise ValueError('invalid encoded-skip mode buffer')
        self.encoding_policy = EncodingPolicy(s,d,p1,p2,b,bool(f))
        if self.budget != self.encoding_policy.budget(): raise ValueError('persistent encoding scales differ')
        for block in self.blocks: block.policy = self.encoding_policy
        return result

    def export_metadata(self):
        result = super().export_metadata();p=self.encoding_policy
        scales={n+'_bits':getattr(p,n+'_bits') for n in ('skip','dw','pw1','pw2')};scales['total_bits']=32
        result.update(format=FORMAT,arch_module=str(Path(__file__).resolve()),encoding_policy=asdict(p),
                      skip_mode='encoded_vector_skip_folded_dw' if p.folded_dw else 'encoded_vector_skip_then_dw',
                      skip_parameters=True,weighted_scale_budget=scales,
                      quantized='all trunk linear weights, both vector skips, and three folded BN/gate biases',
                      encoding_scope={'covered':['trunk.dw','trunk.pw1','trunk.pw2','trunk.s0','trunk.s1','trunk.biases'],
                                      'not_covered':['stem folded linear masks/bias','head folded linear masks/bias',
                                                     'packing/rotation masks in boundary executor','ciphertext scale alignment/rescale/BTS'],
                                      'bias_message_scale_bits':p.bias_bits,'bias_message_scale_is_assumption':True},
                      rescale_simulation='disabled')
        result['scale_ledger']={'definition':'four multiplicative weight scales; parallel skip branches count once; bias addition scale is separate',
                                'bits':scales,'scale_product':2**32,'dw_calls_per_block':2 if p.folded_dw else 1,
                                'bias_plaintext_scale':2**p.bias_bits,'ciphertext_schedule_verified':False}
        return result

    @torch.no_grad()
    def integer_payload(self):
        return {**self.export_metadata(),'layers':encoded_integer_layers(self),
                'deployment_status':'trunk encoding only; stem/head packing and actual ciphertext schedule require validation'}


def verify_export(model,payload):
    return verify_encoded_export(model,payload,('encoding_policy','weighted_scale_budget','encoding_scope'),label='encoded-skip32')
