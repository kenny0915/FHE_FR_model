"""Isotropic depthwise-block network (ConvMixer-style layout, school block inside).

    input 3 x 112 x 112
      conv1   patch embedding: PxP conv, stride P, 3 -> C      (112/P x 112/P from here on)
      bn1, prelu
      blocks  D identical IsoBlocks - the channel count and the resolution never change
      bn2 -> flatten -> dropout -> fc (C*h*h -> 512) -> features

    IsoBlock = school/iresnet_dw.py's DWBlock at stride 1, same attribute names:
      dw    7x7 depthwise, C -> C
      bn1
      pw1   1x1, C -> r*C   (expand)
      bn2
      prelu <- the ONE activation of the block
      pw2   1x1, r*C -> C   (shrink)
      bn3
      + skip

Why this shape: in the FEnc^2 packing a layer's rotation count goes roughly as
(channels x feature-map side), so the iresnet pyramid (channels x2, side /2 per
stage) costs the same per layer everywhere. Keeping one resolution removes the
stage transitions (no stride inside the trunk, no downsample branch, no AAC),
gives every block the same packing, and leaves one or two ciphertexts per
bootstrapping boundary instead of 8 / 4 / 2 / 1.

The patch conv is a plain strided conv here so that every tool feeds the usual
3x112x112 image. It is exactly a 1x1 conv on the space-to-depth rearrangement
of the input (3*P*P channels at 112/P), and the rearrangement can be done by
whoever encrypts - that is how the FHE side will see it.

`arch_config` is a string  c<C>d<D>[p<P>][r<R>][k<K>][g<G>][s<S>][e<E>][a<G|Z>]:
    c256d24        256 channels, 24 blocks (patch 8 -> 14x14, expand 4, kernel 7)  <- 'baseline'
    c256d24p16     the same on 7x7
    c128d48        128 channels, 48 blocks
    c512d24p16g8s1 512 channels on 7x7, pw1 / pw2 grouped (8 groups), fixed re-ordering with shift 1

Grouped variant (g > 1) - only pw1, pw2 and the channel order between them change:
      pw1   1x1, C -> r*C, groups = g    group q reads input channels [q*C/g, (q+1)*C/g)
      bn2, prelu
      perm  a FIXED re-ordering of the r*C hidden channels (a buffer, never trained)
      pw2   1x1, r*C -> C, groups = g
    After the re-ordering, pw2's group j (r*C/g consecutive channels) is made of r
    pieces of C/g channels; piece k is the k-th piece of pw1's group (j + s*k) % g.
    So one block lets an output group see r of the g input groups. The depthwise
    conv and the skip never mix channels, so the shift s decides whether the groups
    ever all meet: g=8 with s=2 only ever reaches groups of the same parity (two
    256-channel networks that never talk); s=1 reaches 4 / 7 / 8 of 8 groups after
    1 / 2 / 3 blocks. `mixing_reach()` below computes this for any (g, s, r).
    g = 1 (the default) is exactly the old block: same modules, same state dict.
    l<N> (only with g > 1) keeps the LAST N blocks dense too (union with e<E>'s):
    c512d24p16g8s1l6 = blocks 0-17 grouped, 18-23 dense - the same 6 dense blocks
    and rotation count as e4, moved to where the x^2 student's activations grow.
    c512d24p16g8s1e6l3 = dense 5, 11, 17 (e6) + 21, 22, 23 (l3) - again 6 dense.
    x<i.j...> lists dense blocks explicitly: c512d24p16g8s1x3.4.11.12.19.20 = three PAIRS
    of dense blocks, 6 dense, e4's rotation count, but 3 merge points instead of 6.
    e<E> (only with g > 1) keeps one block in every E dense: blocks E-1, 2E-1, ... have
    ordinary (groups = 1) pw1 / pw2 and no re-ordering, the others are grouped.
    c512d24p16g8s1e4 = 18 grouped + 6 dense blocks (3, 7, 11, 15, 19, 23). A dense
    block connects every channel to every channel, so all groups meet there.
Pair activation (aG / aZ, dense 1x1 only) - no PReLU anywhere in the network:
      stem   ChanQuad: c0 + c1 x + c2 x^2 per channel
      block  PairQuad on the r*C hidden channels, in the place of the PReLU (after bn2,
             before pw2; the attribute is still called `prelu` so that hooks and tools
             find it). Hidden channel c is paired with c + r*C/2 - FIXED, never learned:
               aG   y_a, y_b = two general quadratics in (a, b), 12 numbers per pair
               aZ   y_a + i y_b = c2 z^2 + c1 z + c0 with z = a + i b, 6 numbers per pair
      With g<G> the grouped blocks pair, inside every pw2 group, piece k with piece
      k + r/2 (pair_index() below; blocks kept dense by e<E> use c <-> c + r*C/2).
      A checkpoint of such a network is a plain state dict; school/train_pairquad.py
      writes it and the usual tools load it with ARCH_CONFIG=c512d24p16aG (or aZ).
Activations of the default network are nn.PReLU on purpose: the repo's tools find them by type and
swap them for polynomials (see school/iresnet_dw.py). The factory is also
exported as `iresnet50`, the name the tools default to.
"""

import math
import os
import re

import torch
from torch import nn
import torch.nn.functional as F

__all__ = ['iresnet_iso', 'iresnet50', 'IsoBlock', 'IResNetIso', 'ChanQuad', 'PairQuad', 'pair_index', 'parse_config', 'build_perm',
           'mixing_reach', 'grouping_spec', 'init_from_dense', 'conv_macs']

BASELINE = 'c256d24p8r4k7'
# tools/eval_backbone.load_external tries 'baseline' and then these names until a
# state dict loads strictly, so a checkpoint of any listed shape is recognised
# without being told. Add a line here when you train a new shape.
_ACTIVATION_PRESETS = {
    'c256d24': None, 'c256d32': None, 'c192d32': None, 'c128d48': None,
    'c256d24p16': None, 'c384d24p16': None, 'c512d24p16': None, 'c512d12p16': None,
    'c512d24p16g4s1': None, 'c512d24p16g8s1': None, 'c512d24p16g8s2': None,
    'c512d24p16g8s1e4': None, 'c512d24p16g8s1e6': None, 'c512d24p16g8s1e12': None,
    'c512d24p16g8s1l6': None, 'c512d24p16g8s1e6l3': None, 'c512d24p16g8s1x3.4.11.12.19.20': None,
    'c512d24p16g8s1ie4': None, 'c512d24p16g8s1ie6': None, 'c512d24p16g8s1me4': None,
    'c512d24p16g4s1e4': None, 'c512d24p16g4s1e6': None, 'c512d24p16g4s1e12': None,
    'c512d24p16aG': None, 'c512d24p16aZ': None,
    'c512d24p16g8s1e4aZ': None, 'c512d24p16g8s1e4aG': None, 'c512d24p16g8s1e6aZ': None,
}
_CFG = re.compile(r'^c(\d+)d(\d+)(?:p(\d+))?(?:r(\d+))?(?:k(\d+))?(?:g(\d+))?(?:s(\d+))?(i|m)?(?:e(\d+))?(?:l(\d+))?(?:x(\d+(?:\.\d+)*))?(?:h(\d+(?:\.\d+)*))?(?:b([gbsxhq]))?(?:w(\d+))?(?:n([lp]))?(?:a([GZ]))?$')


def parse_config(arch_config):
    """-> dict(channels, depth, patch, expand, kernel, groups, shift, dense_every)."""
    key = BASELINE if arch_config in (None, 'baseline') else str(arch_config)
    m = _CFG.match(key)
    if not m:
        raise ValueError('arch_config {!r} is not c<C>d<D>[p<P>][r<R>][k<K>][g<G>][s<S>][e<E>][a<G|Z>]'.format(
            arch_config))
    c, d, p, r, k, g, sh, iv, ev, lv, xv, hv, bv, wv, nv, act = m.groups()
    cfg = {'channels': int(c), 'depth': int(d), 'patch': int(p or 8), 'expand': int(r or 4),
           'kernel': int(k or 7), 'groups': int(g or 1), 'shift': int(sh or 1), 'dense_every': int(ev or 0),
           'dense_last': int(lv or 0), 'interleave': iv == 'i', 'learned': iv == 'm',
           'dense_list': sorted({int(v) for v in xv.split('.')}) if xv else [],
           'narrow_list': sorted({int(v) for v in hv.split('.')}) if hv else [],   # h<i.j...>: these blocks use expand 2 (others cfg expand)
           'bilinear': bv,   # b<g|b>: Hadamard-product blocks (g: x * Bx, 1 projection; b: Ax * Bx), no PReLU anywhere
           'bil_width': int(wv) if wv else 0,   # w<W>: hidden width of the product (pw1: C -> W, u tiled to W, pw2: W -> C)
           'norm': {'l': 'ln', 'p': 'pn'}.get(nv, 'bn'),   # nl: per-image GroupNorm(1, C); np: PolyNeXt's position-wise BN;
                                                  #     school/ln_to_bn.py turns the trained net back into the BN form for deployment
           'act': act or 'prelu'}
    if cfg['groups'] < 1 or cfg['channels'] % cfg['groups']:
        raise ValueError('groups {} does not divide channels {}'.format(cfg['groups'], cfg['channels']))
    if cfg['groups'] == 1 and sh is not None:
        raise ValueError('s<S> needs g<G> > 1')
    if iv is not None and cfg['groups'] == 1:
        raise ValueError('i (interleaved grouping) / m (learned masks) need g<G> > 1')
    if ev is not None and (cfg['groups'] == 1 or cfg['dense_every'] < 2):
        raise ValueError('e<E> needs g<G> > 1 and E >= 2')
    if lv is not None and (cfg['groups'] == 1 or not 1 <= cfg['dense_last'] < cfg['depth']):
        raise ValueError('l<N> needs g<G> > 1 and 1 <= N < depth')
    if xv is not None and (cfg['groups'] == 1 or not all(0 <= i < cfg['depth'] for i in cfg['dense_list'])):
        raise ValueError('x<i.j...> needs g<G> > 1 and block indices < depth')
    if hv is not None and (cfg['expand'] <= 2 or not all(0 <= i < cfg['depth'] for i in cfg['narrow_list'])):
        raise ValueError('h<i.j...> (expand-2 blocks) needs expand > 2 and block indices < depth')
    if act is not None and cfg['groups'] > 1 and cfg['expand'] % 2:
        raise ValueError('a<G|Z> with g<G> needs an even expand (pieces k and k + expand/2 are paired)')
    if act is not None and (cfg['channels'] * cfg['expand']) % 2:
        raise ValueError('a<G|Z> needs an even number of hidden channels')
    if nv is not None and not bv:
        raise ValueError('n<l> (per-image norm) is only defined for the product blocks b<g|b|s>')
    if wv is not None and (not bv or cfg['bil_width'] < cfg['channels']):
        raise ValueError('w<W> needs b<g|b|s> and W >= channels')
    if 112 % cfg['patch']:
        raise ValueError('patch {} does not divide 112'.format(cfg['patch']))
    if cfg['kernel'] % 2 == 0:
        raise ValueError('kernel must be odd')
    return cfg


def build_perm(channels, expand, groups, shift):
    """Index tensor `perm` of length channels*expand: pw2's input = hidden[:, perm].

    pw1's group q owns hidden channels [q*H/g, (q+1)*H/g), H = channels*expand, cut
    into `expand` pieces of channels/g. pw2's group j takes, as its k-th piece, the
    k-th piece of pw1's group (j + shift*k) % g."""
    H = channels * expand
    per_group = H // groups
    piece = channels // groups
    perm = []
    for j in range(groups):
        for k in range(expand):
            base = ((j + shift * k) % groups) * per_group + k * piece
            perm.extend(range(base, base + piece))
    if sorted(perm) != list(range(H)):
        raise ValueError('perm is not a permutation (channels={}, expand={}, groups={}, shift={})'
                         .format(channels, expand, groups, shift))
    return torch.tensor(perm, dtype=torch.long)


def mixing_reach(groups, shift, expand, blocks):
    """How many of the `groups` input groups one output group can see after `blocks` blocks."""
    seen = {0}
    for _ in range(blocks):
        seen = {(j + shift * k) % groups for j in seen for k in range(expand)}
    return len(seen)


class ChanQuad(nn.Module):
    """c0 + c1 x + c2 x^2 per channel; coeffs[:, k] = c_k. Starts as the identity."""

    def __init__(self, channels):
        super().__init__()
        c = torch.zeros(channels, 3)
        c[:, 1] = 1.0
        self.coeffs = nn.Parameter(c)

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        v = (1, -1) + (1,) * (x.dim() - 2)
        c = self.coeffs
        return (c[:, 0].reshape(v) + c[:, 1].reshape(v) * x + c[:, 2].reshape(v) * (x * x)).to(dt)


def pair_index(channels, expand, groups, shift):
    """(ia, ib): which hidden channels a pair activation pairs up, as indices into the
    hidden tensor in pw1's order (where the activation sits). None = dense: c and c + H/2.

    The rule is "ciphertext k and ciphertext k + expand/2, same slot". For the dense
    block the hidden layer is cut into `expand` ciphertexts of `channels` channels in
    natural order, which gives c <-> c + H/2. For a grouped block the layout assumed
    by school/count_grouped_rot.py puts, in ciphertext k, piece k of every pw2 group:
    in pw2's input order (after `perm`) group j holds pieces k = 0..expand-1 of
    channels/groups channels each, so the pair is piece k <-> piece k + expand/2 of the
    SAME pw2 group (channel t <-> t + H/(2*groups) inside the group). `perm` maps that
    back to pw1's order."""
    if groups <= 1:
        return None
    H = channels * expand
    per_group, piece, half = H // groups, channels // groups, expand // 2
    perm = build_perm(channels, expand, groups, shift)
    post_a = torch.tensor([j * per_group + k * piece + i for j in range(groups)
                           for k in range(half) for i in range(piece)], dtype=torch.long)
    post_b = post_a + half * piece
    return perm[post_a], perm[post_b]


class PairQuad(nn.Module):
    """Two-variable quadratic on a FIXED pair of channels: c is paired with c + H/2.

    a = x[:, :H/2], b = x[:, H/2:]; y_a goes back to channel c, y_b to channel c + H/2.
    Only +, * of a and b, degree 2: one ciphertext-ciphertext multiplication deep.

    mode 'G'  ca, cb of shape (H/2, 6), coefficient order [a^2, b^2, ab, a, b, 1]:
                y_a = ca . (a^2, b^2, ab, a, b, 1)      y_b = cb . (same)
    mode 'Z'  cz of shape (H/2, 6) = [Re c2, Im c2, Re c1, Im c1, Re c0, Im c0]:
                y_a + i y_b = c2 z^2 + c1 z + c0,  z = a + i b
              (a subset of G; `as_general()` gives the equivalent ca, cb)
    A new module is the identity (G) / z + 0.05 z^2 (Z, the `init_z` default).

    `pairs` = (ia, ib) replaces the default pairing: pair p is (x[:, ia[p]], x[:, ib[p]])
    and its two outputs go back to those two channels (see `pair_index`). The indices
    are fixed, derived from the architecture, and are not part of the state dict."""

    ORDER = ('a2', 'b2', 'ab', 'a', 'b', '1')

    def __init__(self, hidden, mode='G', pairs=None):
        super().__init__()
        if hidden % 2 or mode not in ('G', 'Z'):
            raise ValueError('PairQuad needs an even channel count and mode G or Z')
        self.H, self.P, self.mode = int(hidden), int(hidden) // 2, mode
        if pairs is None:
            ia, ib = torch.arange(self.P), torch.arange(self.P) + self.P
            self.custom_pairs = False
        else:
            ia, ib = [torch.as_tensor(t, dtype=torch.long).reshape(-1).clone() for t in pairs]
            if sorted(torch.cat([ia, ib]).tolist()) != list(range(self.H)):
                raise ValueError('pairs must use every hidden channel exactly once')
            self.custom_pairs = True
        self.register_buffer('ia', ia, persistent=False)
        self.register_buffer('ib', ib, persistent=False)
        self.register_buffer('inv', torch.argsort(torch.cat([ia, ib])), persistent=False)
        if mode == 'G':
            self.ca = nn.Parameter(torch.zeros(self.P, 6))
            self.cb = nn.Parameter(torch.zeros(self.P, 6))
            with torch.no_grad():
                self.ca[:, 3] = 1.0
                self.cb[:, 4] = 1.0
        else:
            self.cz = nn.Parameter(torch.zeros(self.P, 6))
            self.init_z()

    @torch.no_grad()
    def init_from_quadratic(self, c0, c1, c2):
        """Become the per-channel quadratic c0 + c1 x + c2 x^2 (each of shape (H,) or a
        scalar): every cross coefficient is 0. Mode G only."""
        if self.mode != 'G':
            raise ValueError('init_from_quadratic is for mode G')
        P = self.P
        c0, c1, c2 = [torch.as_tensor(t).float().reshape(-1).expand(2 * P).clone() for t in (c0, c1, c2)]
        ia, ib = self.ia.cpu(), self.ib.cpu()
        self.ca.zero_()
        self.cb.zero_()
        self.ca[:, 0], self.ca[:, 3], self.ca[:, 5] = c2[ia], c1[ia], c0[ia]   # y_a = c2 a^2 + c1 a + c0
        self.cb[:, 1], self.cb[:, 4], self.cb[:, 5] = c2[ib], c1[ib], c0[ib]   # y_b = c2 b^2 + c1 b + c0

    @torch.no_grad()
    def init_z(self, c2=0.05, c1=1.0, c0=0.0):
        self.cz.zero_()
        self.cz[:, 0], self.cz[:, 2], self.cz[:, 4] = c2, c1, c0               # real parts; Im = 0

    def as_general(self):
        """(ca, cb) in the G coefficient order, whatever the mode."""
        if self.mode == 'G':
            return self.ca, self.cb
        r2, i2, r1, i1, r0, i0 = self.cz.unbind(-1)
        return (torch.stack([r2, -r2, -2 * i2, r1, -i1, r0], -1),
                torch.stack([i2, -i2, 2 * r2, i1, r1, i0], -1))

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        if self.custom_pairs:
            a, b = x.index_select(1, self.ia), x.index_select(1, self.ib)
        else:
            a, b = x.chunk(2, dim=1)
        ca, cb = self.as_general()
        v = (1, -1) + (1,) * (x.dim() - 2)
        a2, b2, ab = a * a, b * b, a * b

        def poly(c):
            return (c[:, 0].reshape(v) * a2 + c[:, 1].reshape(v) * b2 + c[:, 2].reshape(v) * ab
                    + c[:, 3].reshape(v) * a + c[:, 4].reshape(v) * b + c[:, 5].reshape(v))
        y = torch.cat([poly(ca), poly(cb)], dim=1)
        if self.custom_pairs:
            y = y.index_select(1, self.inv)
        return y.to(dt)

    def extra_repr(self):
        return 'pairs={} ({}), mode={}'.format(
            self.P, 'from the grouped layout' if self.custom_pairs else 'c <-> c+{}'.format(self.P),
            self.mode)


class MaskedConv1x1(nn.Conv2d):
    """A 1x1 conv with dense-shaped weights and a FIXED 0/1 mask (a buffer, saved with
    the weights). Used for structured-sparse 1x1s that are not plain grouped convs."""

    def __init__(self, cin, cout, mask):
        super().__init__(cin, cout, kernel_size=1, bias=False)
        self.register_buffer('mask', mask.float().reshape(cout, cin, 1, 1))

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask.to(self.weight.dtype))


def interleave_masks(channels, expand, groups, perm):
    """(mask_pw1 [H, C], mask_pw2 [C, H]) of an interleaved grouped block (IGC-style
    complementary grouping): each 1x1 is the contiguous grouped conv PLUS a strided one.
      pw1  hidden h (group q = h // (H/g)) reads input group q (contiguous, as the grouped
           conv) and every input c with c % g == q (one stride-g slice across all groups)
      pw2  output o (group j = o // (C/g)) reads hidden[perm[j*H/g:(j+1)*H/g]] (as the
           grouped conv after the re-ordering) and every hidden h with h % g == j
    so every block mixes all g groups directly, instead of leaving it to the next dense
    block. Both masks are in UNPERMUTED coordinates: the block applies no re-ordering."""
    C, g = channels, groups
    H = C * expand
    m1 = torch.zeros(H, C)
    h = torch.arange(H)
    q = h // (H // g)
    m1[h.unsqueeze(1), (q.unsqueeze(1) * (C // g) + torch.arange(C // g).unsqueeze(0))] = 1
    m1[(q.unsqueeze(1) == (torch.arange(C) % g).unsqueeze(0))] = 1
    m2 = torch.zeros(C, H)
    o = torch.arange(C)
    j = o // (C // g)
    m2[o.unsqueeze(1), perm.reshape(g, H // g)[j]] = 1
    m2[(j.unsqueeze(1) == (torch.arange(H) % g).unsqueeze(0))] = 1
    return m1, m2


class IsoBlock(nn.Module):
    def __init__(self, channels, expand=4, kernel=7, groups=1, shift=1, act='prelu', interleave=False,
                 learned=False):
        super().__init__()
        mid = int(channels * expand)
        self.mid_channels = mid
        self.groups, self.shift = int(groups), int(shift)
        self.interleave = bool(interleave) and self.groups > 1
        self.learned = bool(learned) and self.groups > 1
        self.dw = nn.Conv2d(channels, channels, kernel_size=kernel, padding=kernel // 2,
                            groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels, eps=1e-05)
        self.pw1 = nn.Conv2d(channels, mid, kernel_size=1, groups=self.groups, bias=False)
        self.bn2 = nn.BatchNorm2d(mid, eps=1e-05)
        # named `prelu` in every variant: hooks and tools address the activation by this name
        self.prelu = nn.PReLU(mid) if act == 'prelu' else PairQuad(
            mid, act, pair_index(channels, expand, self.groups, self.shift))
        self.pw2 = nn.Conv2d(mid, channels, kernel_size=1, groups=self.groups, bias=False)
        self.bn3 = nn.BatchNorm2d(channels, eps=1e-05)
        if self.groups > 1:
            # fixed, not a parameter; it is saved with the weights, so a checkpoint
            # carries its own re-ordering
            self.register_buffer('perm', build_perm(channels, expand, self.groups, self.shift))
        if self.interleave:
            m1, m2 = interleave_masks(channels, expand, self.groups, self.perm)
            self.pw1 = MaskedConv1x1(channels, mid, m1)
            self.pw2 = MaskedConv1x1(mid, channels, m2)
        if self.learned:
            # placeholder masks: the real ones are learned (school/train_isog.py --mask_k)
            # and arrive with the checkpoint's state dict
            self.pw1 = MaskedConv1x1(channels, mid, torch.ones(mid, channels))
            self.pw2 = MaskedConv1x1(mid, channels, torch.ones(channels, mid))

    def forward(self, x):
        out = self.bn1(self.dw(x))
        out = self.prelu(self.bn2(self.pw1(out)))
        if self.groups > 1 and not (self.interleave or self.learned):
            out = out.index_select(1, self.perm)
        out = self.bn3(self.pw2(out))
        return out + x


class PosNorm2d(nn.Module):
    """PolyNeXt Sec. 4.6 / C.5 'polynomial-compatible BatchNorm': statistics over (batch,
    channel) for EVERY spatial position, factorized affine (per-channel gamma/beta times a
    per-position scale/shift), running statistics at inference. Unlike per-channel BN it
    normalises the whole channel vector at each position (the LayerNorm role) while staying a
    fixed affine at deployment: one plaintext slot-wise multiply + add (no rotation, one level;
    it does not fold into the following 1x1 because the scale varies over positions)."""

    def __init__(self, channels, side, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(channels, 1, 1))     # per channel
        self.bias = nn.Parameter(torch.zeros(channels, 1, 1))
        self.pscale = nn.Parameter(torch.ones(1, side, side))      # per position (factorized)
        self.pshift = nn.Parameter(torch.zeros(1, side, side))
        self.register_buffer('running_mean', torch.zeros(side, side))
        self.register_buffer('running_var', torch.ones(side, side))

    def forward(self, x):
        if self.training:
            mean = x.mean(dim=(0, 1))                                # [H, W]
            var = x.var(dim=(0, 1), unbiased=False)
            with torch.no_grad():
                self.running_mean.mul_(1 - self.momentum).add_(mean.detach(), alpha=self.momentum)
                self.running_var.mul_(1 - self.momentum).add_(var.detach(), alpha=self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        y = (x - mean) * torch.rsqrt(var + self.eps)
        return y * (self.weight * self.pscale) + (self.bias + self.pshift)


def fwht(x):
    """Orthonormal fast Walsh-Hadamard transform over the channel axis of [B, C, H, W]
    (C a power of two). log2(C) butterfly stages: in slot packing each stage is one rotation by
    the stage's stride plus two plaintext masks, so the whole transform is 9 rotations at C=512."""
    B, C, H, W = x.shape
    assert C & (C - 1) == 0, 'fwht needs a power-of-two channel count'
    y = x
    h = 1
    while h < C:
        y = y.view(B, C // (2 * h), 2, h, H, W)
        a, b = y[:, :, 0], y[:, :, 1]
        y = torch.stack([a + b, a - b], dim=2).reshape(B, C, H, W)
        h *= 2
    return y / math.sqrt(C)


class IsoGLUBlock(nn.Module):
    """FHE-priced block (2026-10-25): the nonlinearity is a Hadamard PRODUCT of two linear
    views of the same tensor instead of an activation after a wide 1x1.

        dw kxk -> BN -> u                       (per-channel spatial mixing: k^2-1 rotations)
        g = BN(pw1 u)                            (one 512 -> 512 channel mixing: ~1 unit)
        h = a * g,  a = u (mode 'g') or BN(pwa u) (mode 'b', a second 512 -> 512)
        y = BN(pw2 h);  out = x + y              (one more 512 -> 512)

    Under cyclic packing a 512 -> 512 mixing costs ~44 rotations ("1 unit"); the r2 block
    (512 -> 1024 -> 512, x^2 in between) costs 3 units because the hidden layer spans two
    ciphertexts. Mode 'g' keeps 512 bilinear features u_c * (B u)_c for 2 units; mode 'b'
    is the 3-unit control with two independent projections. No PReLU anywhere (the stem's
    activation is dropped too), so the network is polynomial from the start and is trained
    by teacher distillation directly (school/train_iso.sbatch), no stage two. The product
    is one ct x ct multiplication (one level) per block. Rotation counters read pw1 / pw2.

    Mode 's' = mode 'g' plus PolyNeXt's two stabilisers (arXiv 2605.20839 §3.4-3.5): the
    residual branch is scaled by sigmoid(lambda) with lambda a parameter initialised so the
    gate decreases with depth (gate0 -> gate1 over the blocks), and each block reads the two
    previous outputs, s0 * x[i-1] + s1 * x[i-2] (per-channel, init 1 / 0). Both are plaintext
    scalings and one extra ciphertext add in FHE: free; sigmoid(lambda) folds into pw2.
    """

    def __init__(self, channels, kernel=7, mode='g', index=0, depth=24, gate0=0.3, gate1=0.05,
                 width=0, norm='bn', side=7):
        super().__init__()
        self.mode = mode
        self.norm = norm
        # 'ln': per-image normalisation over (C, H, W) - GroupNorm(1, C). Same parameters (gamma,
        # beta per channel) as BN, no running statistics. Training-only form: at deployment
        # school/ln_to_bn.py replaces each one by a BatchNorm2d in eval mode carrying the
        # population mean / variance, which folds into the convs like every other BN.
        def Norm(ch):
            if norm == 'ln':
                return nn.GroupNorm(1, ch, eps=1e-05)
            if norm == 'pn':
                return PosNorm2d(ch, side)
            return nn.BatchNorm2d(ch, eps=1e-05)
        self.groups, self.shift, self.expand = 1, 1, 1
        self.interleave = self.learned = False
        W = width or channels            # w<W>: wider product. pw1 C -> W (W/C units), u tiled to
        self.mid_channels = W            # W (a copy / one rotation per extra piece), pw2 W -> C
        self.channels = channels
        self.dw = nn.Conv2d(channels, channels, kernel_size=kernel, padding=kernel // 2,
                            groups=channels, bias=False)
        self.bn1 = Norm(channels)
        self.pw1 = nn.Conv2d(channels, W, kernel_size=1, bias=False)
        self.bn2 = Norm(W)
        if mode == 'b':
            self.pwa = nn.Conv2d(channels, W, kernel_size=1, bias=False)
            self.bna = Norm(W)
        self.pw2 = nn.Conv2d(W, channels, kernel_size=1, bias=False)
        self.bn3 = Norm(channels)
        if mode == 'h':
            # mode 'h' = mode 's' with the product taken in a HADAMARD-ROTATED basis (QuaRot /
            # SpinQuant / QuIP idea, YOUWEI 2026-10-26): h = (H u) * BN(pw1 u), pw2 absorbs H^T.
            # A single-channel spike s in u becomes ~s/sqrt(C) in every channel of H u, so the
            # product cannot square one channel's spike on its own: ||Hu * v|| <= ||Hu||_inf ||v||_2.
            # FHE cost: the Walsh-Hadamard transform of u is log2(C) butterfly stages = 9 rotations
            # + masks per block (not a 512x512 mixing); H on the v side folds into pw1, H^T into
            # pw2 (free). A random sign flip (QuIP) is a free plaintext multiply; kept as a buffer.
            self.register_buffer('hsign', torch.where(torch.rand(channels) < 0.5, -1.0, 1.0))
        if mode == 'x':
            # mode 'x' = mode 's' + the three things every working activation-free net has
            # (docs/accuracy_survey.md): a pre-cell norm on the multi-input skip (PolyNeXt),
            # a linear path inside the product  u*v + v  (MONet / PolyNeXt head), and a norm
            # AFTER the product (DTTN, xMLP, AESPA). All fold to per-channel affines / one add.
            self.bn0 = Norm(channels)
            self.bnp = Norm(W)
        if mode == 'q':
            # mode 'q' = mode 's' with FOUR rotation-free products summed per channel (YOUWEI
            # 2026-10-31, "一次變成四項"): h = p1*(u*v) + p2*(c*v) + p3*(u*c) + p4*(u*u), c the block
            # input (after the two-input skip), p_k learnable per channel. Every term is one ct x ct
            # at the same level as the original product, the p_k are plaintext scalings and the sum
            # is ciphertext adds: zero extra rotations, same multiplicative depth. Init p = (1,0,0,0)
            # so the block starts as exactly mode 's' (a bs / swap export loads and runs unchanged).
            self.pq = nn.Parameter(torch.zeros(4, W))
            with torch.no_grad():
                self.pq[0].fill_(1.0)
        if mode in ('s', 'x', 'h', 'q'):
            g = gate0 + (gate1 - gate0) * index / max(depth - 1, 1)
            self.gate = nn.Parameter(torch.tensor(float(math.log(g / (1.0 - g)))))   # sigmoid(gate) = g
            self.s0 = nn.Parameter(torch.ones(channels))
            self.s1 = nn.Parameter(torch.zeros(channels))

    def branch(self, u, cell=None):
        g = self.bn2(self.pw1(u))
        if self.mode == 'h':
            a = fwht(u * self.hsign.view(1, -1, 1, 1))     # H u, orthonormal
        elif self.mode in ('g', 's', 'x', 'q'):
            a = u
            if self.mid_channels != self.channels:          # tile u to the hidden width
                reps = -(-self.mid_channels // self.channels)
                a = u.repeat(1, reps, 1, 1)[:, : self.mid_channels]
            if self.mode == 'q':
                c = cell
                if self.mid_channels != self.channels:
                    c = cell.repeat(1, reps, 1, 1)[:, : self.mid_channels]
                p = self.pq.view(4, 1, -1, 1, 1)
                h = p[0] * (a * g) + p[1] * (c * g) + p[2] * (a * c) + p[3] * (a * a)
                return self.bn3(self.pw2(h))
        else:
            a = self.bna(self.pwa(u))
        if self.mode == 'x':
            return self.bn3(self.pw2(self.bnp(a * g + g)))
        if self.mode == 'h' and self.mid_channels != self.channels:
            raise RuntimeError('mode h needs the product width to equal the channel count')
        return self.bn3(self.pw2(a * g))

    def forward(self, x, prev=None):
        if self.mode in ('s', 'x', 'h', 'q'):
            # block 0 has no x[i-2]: feed zeros so s1 still takes part in the graph (DDP
            # refuses parameters that produce no gradient)
            prev = torch.zeros_like(x) if prev is None else prev
            inp = self.s0.view(1, -1, 1, 1) * x + self.s1.view(1, -1, 1, 1) * prev
            cell = self.bn0(inp) if self.mode == 'x' else inp
            return inp + torch.sigmoid(self.gate) * self.branch(self.bn1(self.dw(cell)), cell)
        return x + self.branch(self.bn1(self.dw(x)))


class IResNetIso(nn.Module):
    def __init__(self, dropout=0, num_features=512, fp16=False, arch_config='baseline'):
        super().__init__()
        self.fp16 = fp16                      # accepted for interface parity; unused
        cfg = parse_config(arch_config)
        self.arch_config = 'baseline' if arch_config is None else str(arch_config)
        self.channels, self.depth = cfg['channels'], cfg['depth']
        self.patch, self.expand, self.kernel = cfg['patch'], cfg['expand'], cfg['kernel']
        self.groups, self.shift = cfg['groups'], cfg['shift']
        self.dense_every = cfg['dense_every']
        self.act = cfg['act']
        E = self.dense_every
        # indices of the blocks that stay dense inside a grouped network
        self.dense_blocks = [i for i in range(self.depth) if E and i % E == E - 1]
        if cfg['dense_last']:
            # l<N>: the LAST N blocks dense as well (union with e<E>'s, if given)
            self.dense_blocks = sorted(set(self.dense_blocks)
                                       | set(range(self.depth - cfg['dense_last'], self.depth)))
        if cfg['dense_list']:
            # x<i.j...>: these blocks dense as well (explicit positions)
            self.dense_blocks = sorted(set(self.dense_blocks) | set(cfg['dense_list']))
        self.side = 112 // self.patch
        self.fc_scale = self.side * self.side
        C = self.channels
        self.conv1 = nn.Conv2d(3, C, kernel_size=self.patch, stride=self.patch, bias=False)
        self.bn1 = nn.BatchNorm2d(C, eps=1e-05)
        self.bilinear = cfg['bilinear']
        if self.bilinear:
            # polynomial from the first layer: no stem activation, product blocks throughout
            self.prelu = nn.Identity()
            self.blocks = nn.Sequential(*[IsoGLUBlock(C, self.kernel, self.bilinear, i, self.depth,
                                                      width=cfg['bil_width'], norm=cfg['norm'],
                                                      side=self.side)
                                          for i in range(self.depth)])
        else:
            self.prelu = nn.PReLU(C) if self.act == 'prelu' else ChanQuad(C)
            self.blocks = nn.Sequential(*[
                IsoBlock(C, 2 if i in cfg['narrow_list'] else self.expand, self.kernel,
                         1 if i in self.dense_blocks else self.groups,
                         self.shift, self.act, interleave=cfg['interleave'], learned=cfg['learned'])
                for i in range(self.depth)])
        self.bn2 = nn.BatchNorm2d(C, eps=1e-05)
        self.dropout = nn.Dropout(p=dropout, inplace=True)
        self.fc = nn.Linear(C * self.fc_scale, num_features)
        self.features = nn.BatchNorm1d(num_features, eps=1e-05)
        nn.init.constant_(self.features.weight, 1.0)
        self.features.weight.requires_grad = False

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='linear')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        # every block starts as its skip path alone (same reason as iresnet_dw.py)
        for m in self.modules():
            if isinstance(m, IsoBlock) or (isinstance(m, IsoGLUBlock) and m.mode not in ('s', 'x', 'h')):
                nn.init.constant_(m.bn3.weight, 0)      # mode 's': the sigmoid gate does this job

        if int(os.environ.get('RANK', '0')) == 0:
            n = sum(p.numel() for p in self.parameters())
            nb = sum(p.numel() for p in self.blocks.parameters())
            grp = ''
            if self.groups > 1:
                grp = ' groups={} shift={} (one output group sees {}/{} input groups after 1 block, ' \
                      '{}/{} after {} blocks)'.format(
                          self.groups, self.shift,
                          mixing_reach(self.groups, self.shift, self.expand, 1), self.groups,
                          mixing_reach(self.groups, self.shift, self.expand, self.depth), self.groups,
                          self.depth)
                if self.dense_blocks:
                    grp = ' groups={} shift={} in {} blocks; {} dense blocks ({}: {}) where ' \
                          'all groups meet'.format(self.groups, self.shift,
                                                   self.depth - len(self.dense_blocks),
                                                   len(self.dense_blocks),
                                                   ('1 in every {}'.format(E) if E else '')
                                                   + (' + ' if E and cfg['dense_last'] else '')
                                                   + ('the last {}'.format(cfg['dense_last'])
                                                      if cfg['dense_last'] else '')
                                                   + ('listed' if cfg['dense_list'] else ''),
                                                   self.dense_blocks)
            if self.bilinear:
                grp += ' bilinear={}{}{} (product blocks: {}; no activation anywhere, stem linear)'.format(
                    self.bilinear, ' width={}'.format(cfg['bil_width']) if cfg['bil_width'] else '',
                    ' norm=per-image (GroupNorm(1,C); deploy via school/ln_to_bn.py)' if cfg['norm'] == 'ln'
                    else ' norm=position-wise BN (PolyNeXt 4.6; per-position affine at deploy)' if cfg['norm'] == 'pn' else '', 'u * BN(pw1 u), 2 channel mixings per block' if self.bilinear == 'g'
                    else 'u * BN(pw1 u) with sigmoid residual gate + two-input skips, 2 mixings per block'
                    if self.bilinear == 's' else 'u * BN(pw1 u) + BN(pw1 u) with post-product BN, pre-cell '
                    'norm, sigmoid gate + two-input skips, 2 mixings per block'
                    if self.bilinear == 'x' else '(H u) * BN(pw1 u) in a Hadamard-rotated basis, sigmoid gate '
                    '+ two-input skips, 2 mixings + a 9-rotation Walsh-Hadamard per block'
                    if self.bilinear == 'h' else 'BN(pwa u) * BN(pw1 u), 3 channel mixings per block')
            elif self.act != 'prelu':
                grp += ' act=PairQuad-{} ({}; stem per-channel quadratic; no PReLU)'.format(
                    self.act, 'hidden channel c <-> c+{}'.format(C * self.expand // 2)
                    if self.groups == 1 else 'dense blocks c <-> c+{}, grouped blocks piece k <-> '
                    'k+{} of each pw2 group'.format(C * self.expand // 2, self.expand // 2))
            print('IResNetIso channels={} depth={} patch={} ({}x{}) expand={} kernel={}{} '
                  'params={:.1f}M (blocks {:.1f}M, fc {:.1f}M)'.format(
                      C, self.depth, self.patch, self.side, self.side, self.expand, self.kernel, grp,
                      n / 1e6, nb / 1e6, self.fc.weight.numel() / 1e6))

    def forward(self, x):
        x = self.prelu(self.bn1(self.conv1(x)))
        if self.bilinear in ('s', 'x', 'h', 'q'):
            prev = None
            for blk in self.blocks:
                x, prev = blk(x, prev), x
        else:
            x = self.blocks(x)
        x = self.bn2(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        x = self.features(x)
        return x


def grouping_spec(model):
    """What the FHE compiler needs to lay out the hidden channels: (C, expand, g, shift) and perm."""
    spec = {'arch_config': model.arch_config, 'channels': model.channels, 'expand': model.expand,
            'groups': model.groups, 'shift': model.shift, 'depth': model.depth,
            'dense_blocks': list(model.dense_blocks),   # these blocks have groups = 1 and no perm
            'patch': model.patch, 'side': model.side, 'kernel': model.kernel,
            'hidden_channels': model.channels * model.expand,
            'perm_rule': "pw2 input = hidden[:, perm]; piece k of pw2 group j = piece k of "
                         "pw1 group (j + shift*k) % groups; a piece is channels/groups channels",
            'mixing_reach': {str(n): mixing_reach(model.groups, model.shift, model.expand, n)
                             for n in (1, 2, 3, model.depth)} if model.groups > 1 else None}
    first = next((b for b in model.blocks if b.groups > 1), None)
    spec['perm'] = first.perm.tolist() if first is not None else None
    return spec


@torch.no_grad()
def init_from_dense(model, dense_state):
    """Start a grouped network from a dense one of the same (C, depth, patch, expand, kernel).

    Everything that has the same shape is copied (that includes the whole of a block
    kept dense by e<E>). Of each dense pw1 / pw2 only the
    entries the grouped conv keeps are taken, the rest is dropped:
      pw1  hidden unit h stays hidden unit h (so bn2 and prelu are copied as they
           are); it keeps the weights to the inputs of its own group h // (H/g).
      pw2  output o (group j = o // (C/g)) reads hidden[perm[j*H/g : (j+1)*H/g]],
           so its row is the dense row taken at exactly those hidden indices.
    Returns (copied, cut) = number of tensors copied whole / cut down."""
    own = model.state_dict()
    g, C, H = model.groups, model.channels, model.channels * model.expand
    new, copied, cut = {}, 0, 0
    for k, v in own.items():
        if k.endswith('.perm') or k.endswith('.mask'):
            continue
        if k not in dense_state:
            raise KeyError('the dense checkpoint has no {!r}'.format(k))
        d = dense_state[k]
        if d.shape == v.shape:
            new[k] = d.clone()
            copied += 1
        elif k.endswith('.pw1.weight'):
            w = d.reshape(H, C)
            rows = torch.arange(H)
            cols = (rows // (H // g)).unsqueeze(1) * (C // g) + torch.arange(C // g).unsqueeze(0)
            new[k] = w[rows.unsqueeze(1), cols].reshape(v.shape).clone()
            cut += 1
        elif k.endswith('.pw2.weight'):
            w = d.reshape(C, H)
            perm = own[k[:-len('pw2.weight')] + 'perm']
            rows = torch.arange(C)
            cols = perm.reshape(g, H // g)[rows // (C // g)]
            new[k] = w[rows.unsqueeze(1), cols].reshape(v.shape).clone()
            cut += 1
        else:
            raise RuntimeError('{}: dense {} vs grouped {}'.format(k, tuple(d.shape), tuple(v.shape)))
    model.load_state_dict(new, strict=False)
    return copied, cut


@torch.no_grad()
def conv_macs(model):
    """Multiply-accumulates of the conv and fc layers for one 112x112 image, by part."""
    out = {'stem': 0, 'dw': 0, 'pw1': 0, 'pw2': 0, 'fc': 0}
    hooks = []

    def hook(key):
        def f(m, _i, o):
            out[key] += m.weight.numel() * (o.shape[2] * o.shape[3] if o.dim() == 4 else 1)
        return f
    for n, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            key = 'stem' if n == 'conv1' else 'fc' if n == 'fc' else n.rsplit('.', 1)[-1]
            hooks.append(m.register_forward_hook(hook(key)))
    was = model.training
    model.eval()
    model(torch.zeros(1, 3, 112, 112))
    model.train(was)
    for h in hooks:
        h.remove()
    return out


def iresnet_iso(pretrained=False, progress=True, **kwargs):
    if pretrained:
        raise ValueError('no pretrained weights')
    return IResNetIso(**kwargs)


# the name the repo's tools default to (ARCH_FN=iresnet50)
iresnet50 = iresnet_iso


if __name__ == '__main__':
    # python school/iresnet_iso.py c512d24p16g8s1 [more configs] [--json out.json]
    #   prints parameters and MACs; --json also writes grouping_spec() of the LAST config
    import json
    import sys
    args = sys.argv[1:]
    out_json = None
    if '--json' in args:
        i = args.index('--json')
        out_json = args[i + 1]
        del args[i:i + 2]
    last = None
    for cfg in args or ['baseline']:
        net = iresnet_iso(arch_config=cfg)
        macs = conv_macs(net)
        parts = {k: sum(p.numel() for n, p in net.named_parameters() if n.endswith(k + '.weight'))
                 for k in ('pw1', 'pw2', 'dw')}
        print('  {}: params total {:.3f}M | pw1 {:.3f}M pw2 {:.3f}M dw {:.3f}M | MACs total {:.4f}G | '
              'pw1 {:.4f}G pw2 {:.4f}G dw {:.4f}G stem {:.4f}G fc {:.4f}G'.format(
                  cfg, sum(p.numel() for p in net.parameters()) / 1e6, parts['pw1'] / 1e6,
                  parts['pw2'] / 1e6, parts['dw'] / 1e6, sum(macs.values()) / 1e9, macs['pw1'] / 1e9,
                  macs['pw2'] / 1e9, macs['dw'] / 1e9, macs['stem'] / 1e9, macs['fc'] / 1e9))
        last = net
    if out_json:
        with open(out_json, 'w') as f:
            json.dump(grouping_spec(last), f)
        print('wrote', out_json)
