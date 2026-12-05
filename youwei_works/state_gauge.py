"""Offline channel-state gauges; inference remains the ordinary dyadic model.

For x_t'=R_t*x_t, folding R into existing BN/PW/head parameters preserves the
floating vector-skip function. Only replacement of transformed vector skips
by shared scalars is approximate. No extra encrypted operation is introduced.
"""
import torch

from youwei_works.quant_equalization import optimizer_groups


FORMAT = 'youwei-channel-state-gauge-v1'


def validate_gains(model, gains):
    gains = torch.as_tensor(gains, device=next(model.parameters()).device,
                            dtype=next(model.parameters()).dtype)
    if (gains.shape != (len(model.blocks)+1, model.channels) or not torch.isfinite(gains).all()
            or (gains <= 0).any() or not torch.equal(gains[0], torch.ones_like(gains[0]))):
        raise ValueError('positive finite channel gains for every state, with identity stem, required')
    return gains


def saved_gains(model, payload):
    metadata = payload.get('state_equalization')
    if metadata is None:
        return None
    if metadata.get('format') != FORMAT:
        raise ValueError('unsupported channel-state equalization format')
    return validate_gains(model, metadata['gains'])


def gauge_teacher_states(states, gains):
    if gains is None:
        return states
    if len(states) != len(gains) or any(state.shape[1] != gains.shape[1] for state in states):
        raise ValueError('teacher states do not match channel-state gauge')
    return [state*gain[None, :, None, None] for state, gain in zip(states, gains)]


@torch.no_grad()
def apply_channel_state_gauge_(model, gains):
    """Exactly reparameterize an FP vector-skip model before scalar fitting."""
    if model.qat_enabled:
        raise ValueError('floating gauge equivalence requires weight QAT disabled')
    gains = validate_gains(model, gains)
    for i, block in enumerate(model.blocks):
        if block.s0.numel() != model.channels or block.s1.numel() != model.channels:
            raise ValueError('gauge initialization requires source channel-vector skips')
        out, current, previous = gains[i+1], gains[i], gains[max(0, i-1)]
        block.s0.mul_(out/current)
        block.s1.mul_(out/previous)
        block.bn1.running_mean.mul_(out)
        block.bn1.bias.mul_(out)
        block.pw1.weight.div_(out[None, :, None, None])
        block.bn2.weight.div_(out)
        block.bn2.bias.div_(out)
        block.bn3.weight.mul_(out)
        block.bn3.bias.mul_(out)
    model.bn2.running_mean.mul_(gains[-1])
    model.bn2.weight.div_(gains[-1])
    return model


def parameter_factors(model, gains):
    gains = validate_gains(model, gains)
    factors = {'bn2.weight': gains[-1].reciprocal()}
    for i in range(len(model.blocks)):
        r = gains[i+1]
        for suffix in ('bn1.bias', 'bn3.weight', 'bn3.bias'):
            factors[f'blocks.{i}.{suffix}'] = r
        for suffix in ('bn2.weight', 'bn2.bias'):
            factors[f'blocks.{i}.{suffix}'] = r.reciprocal()
        factors[f'blocks.{i}.pw1.weight'] = r.reciprocal()[None, :, None, None]
    return factors


class StateGaugeAdamW:
    """Keep AdamW in the original parameter coordinates behind materialized R.

    Changed tensors use shadow canonical masters and an anchored affine map.
    The model stays an ordinary DyadicSkipQATNet, ready for normal inference.
    Anchors avoid repeated divide/multiply drift and preserve zero-LR steps.
    Existing uniform DW/PW equalization factors compose with the channel gauge.
    """
    def __init__(self, model, lr, equalization, gains):
        self.model = model
        factors = parameter_factors(model, gains)
        names = {id(p): name for name, p in model.named_parameters()}
        groups = optimizer_groups(model, lr, equalization)
        self.entries = []
        for group in groups:
            replaced = []
            for parameter in group['params']:
                name = names[id(parameter)]
                factor = factors.get(name)
                master = parameter
                entry = dict(name=name, model=parameter, factor=factor,
                             uniform_factor=group['lr_multiplier'])
                if factor is not None:
                    master = torch.nn.Parameter((parameter.detach().double()/factor.double()).to(parameter.dtype))
                    entry.update(model_anchor=parameter.detach().clone(), master_anchor=master.detach().clone())
                entry['master'] = master
                self.entries.append(entry)
                replaced.append(master)
            group['params'] = replaced
        self.inner = torch.optim.AdamW(groups, lr=lr)

    @property
    def param_groups(self):
        return self.inner.param_groups

    def zero_grad(self, set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)
        self.inner.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def clip_coordinate_grad_norm_(self, max_norm=5., error_if_nonfinite=True):
        gradients, norms = [], []
        for entry in self.entries:
            gradient = entry['model'].grad
            if gradient is None:
                continue
            canonical = gradient.double()
            if entry['factor'] is not None:
                canonical = canonical*entry['factor'].double()
            norms.append(canonical.norm()*entry['uniform_factor'])
            gradients.append((entry, canonical))
        norm = torch.stack(norms).norm() if norms else next(self.model.parameters()).new_tensor(0.).double()
        if not torch.isfinite(norm):
            if error_if_nonfinite:
                raise FloatingPointError('non-finite gradient in channel-gauge original coordinates')
            return norm
        coefficient = (max_norm/(norm+1e-6)).clamp(max=1.)
        for entry, gradient in gradients:
            clipped = (gradient*coefficient).to(entry['master'].dtype)
            if entry['factor'] is None:
                entry['model'].grad.copy_(clipped)
            else:
                entry['master'].grad = clipped
        return norm

    @torch.no_grad()
    def step(self):
        self.inner.step()
        for entry in self.entries:
            if entry['factor'] is None:
                continue
            updated = entry['model_anchor'].double()+(entry['master'].double()-entry['master_anchor'].double())*entry['factor'].double()
            entry['model'].copy_(updated.to(entry['model'].dtype))

    def state_dict(self):
        result = self.inner.state_dict()
        result['state_gauge_masters'] = {
            entry['name']: {key: entry[key].detach().cpu().clone()
                            for key in ('master', 'model_anchor', 'master_anchor')}
            for entry in self.entries if entry['factor'] is not None}
        return result
