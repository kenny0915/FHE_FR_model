"""CKKS weight QAT for channel-fastest, spatially repeated plaintexts.

Ring degree 65536; slots j use roots exp(i*pi*5**j/N), modulo 2N.
A channel vector of C slots repeats in the spatial dimension. Its encoding is
exactly a degree-2C subring polynomial embedded with coefficient stride N/(2C).
The compressed transform avoids materializing 65536 coefficients per diagonal.
The target library's slot generator/order must still be checked against a
known encoder vector. This module does not implement RNS, encryption or rescale.
"""
from dataclasses import asdict, dataclass
import math

import torch


@dataclass(frozen=True)
class ScaleBudget:
    """Cross-block PW2[i] -> DW[i+1] -> PW1[i+1] weight scales."""
    pw2_bits: int = 11
    dw_bits: int = 11
    pw1_bits: int = 10
    total_bits: int = 32

    def __post_init__(self):
        if any(type(v) is not int or not 0 <= v <= 40 for v in asdict(self).values()):
            raise ValueError('scale bits must be integers in [0, 40]')
        if self.pw2_bits + self.dw_bits + self.pw1_bits != self.total_bits:
            raise ValueError('PW2 + next DW + next PW1 scale bits must sum to total_bits')
        if self.total_bits != 32:
            raise ValueError('this experiment requires the shared q = 2^32')

    def scale(self, name):
        return 2 ** getattr(self, name + '_bits')

    def ledger(self, depth):
        return {
            'definition': 'weight scale budget; not ciphertext modulus or full graph scale',
            'bits': asdict(self),
            'segments': [
                {'layers': [f'blocks.{i}.pw2', f'blocks.{i+1}.dw', f'blocks.{i+1}.pw1'],
                 'scales': [self.scale(n) for n in ('pw2', 'dw', 'pw1')],
                 'scale_product': 2**self.total_bits} for i in range(depth-1)],
            'boundary_layers': ['blocks.0.dw', 'blocks.0.pw1', f'blocks.{depth-1}.pw2'],
            'unbudgeted': ['stem', 'head', 's0/s1 skip affines', 'bias alignment',
                           'ciphertext products', 'residual additions', 'spatial validity masks (not used in the live 64-position trunk)',
                           'rescale schedule'],
        }


class CKKSChannelCodec:
    name = 'ckks-pow5-channel-fastest-v1'
    ring_degree = 65536
    # Cache only non-gradient constants, keyed by channel count and device.
    _constants = {}

    @classmethod
    def constants(cls, channels, device):
        if channels < 2 or channels & (channels-1) or cls.ring_degree % (2*channels):
            raise ValueError('channels must be a power of two dividing ring_degree/2')
        key = (channels, str(device))
        if key not in cls._constants:
            n = 2*channels
            roots, p = [], 1
            for _ in range(channels):
                roots.append((p-1)//2)
                p = p*5 % (2*n)
            indices = torch.tensor(roots, device=device, dtype=torch.long)
            twist = torch.exp(1j * math.pi * torch.arange(n, device=device, dtype=torch.float64)/n)
            cls._constants[key] = (indices, twist)
        return cls._constants[key]

    @classmethod
    def encode(cls, slots):
        c = slots.shape[-1]
        indices, twist = cls.constants(c, slots.device)
        full = torch.zeros(*slots.shape[:-1], 2*c, device=slots.device, dtype=torch.complex128)
        full[..., indices] = slots.to(torch.complex128)
        full[..., 2*c-1-indices] = slots.to(torch.complex128).conj()
        return (torch.fft.fft(full, dim=-1, norm='forward') * twist.conj()).real

    @classmethod
    def decode_complex(cls, coefficients):
        indices, twist = cls.constants(coefficients.shape[-1]//2, coefficients.device)
        values = torch.fft.ifft(coefficients.to(torch.complex128)*twist, dim=-1, norm='forward')
        return values[..., indices]

    @classmethod
    def decode(cls, coefficients):
        return cls.decode_complex(coefficients).real

    @staticmethod
    def round_coefficients(value):
        # Lattigo uses math.Round: half-integers away from zero.
        magnitude = value.abs()
        whole = magnitude.floor()
        return value.sign()*(whole+(magnitude-whole >= 0.5).to(value.dtype))

    @classmethod
    def quantize(cls, slots, scale, enabled=True):
        if not enabled:
            return slots
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('scale must be positive and finite')
        parts = cls.encode(slots)*scale
        rounded = parts + (cls.round_coefficients(parts)-parts).detach()
        return cls.decode(rounded/scale).to(slots.dtype)

    @classmethod
    @torch.no_grad()
    def integer_payload(cls, slots, scale):
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('scale must be positive and finite')
        parts = cls.encode(slots)*scale
        if not torch.isfinite(parts).all() or (parts.abs() >= 2**53).any():
            raise ValueError('encoded weights are non-finite or exceed exact float64 integer range')
        integers = cls.round_coefficients(parts).to(torch.int64)
        decoded = cls.decode_complex(integers.double()/scale)
        return {
            'coefficients': integers.cpu(), 'scale': scale,
            'coefficient_stride': cls.ring_degree//(2*slots.shape[-1]),
            'ring_degree': cls.ring_degree,
            'max_rounding_distance': float((parts-cls.round_coefficients(parts)).abs().max()),
            'max_slot_error': float((decoded.real-slots.double()).abs().max()),
            'max_imaginary_error': float(decoded.imag.abs().max()),
        }


def signed_pointwise_diagonals(weight):
    """The 2C-1 SIGNED diagonals used by the triple-hoisting executor.

    d and d+C are distinct rotations in the 32768-slot ciphertext. In particular
    their coefficient rounding must NOT be merged into one modulo-C diagonal.
    """
    matrix = weight[..., 0, 0]
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('packing supports dense square pointwise weights only')
    c = matrix.shape[0]
    o = torch.arange(c, device=weight.device)[None, :]
    d = torch.arange(1-c, c, device=weight.device)[:, None]
    i = o+d
    return matrix[o, i.clamp(0, c-1)]*((i >= 0) & (i < c))


def signed_diagonals_to_matrices(diagonals):
    """Quantized signed masks -> current/next/previous spatial-pixel matrices.

    Rounding a channel-boundary zero mask creates small nonzero entries. Those
    entries consume the neighbouring pixel after a global slot rotation. Three
    ordinary pointwise convolutions model that leakage without a per-diagonal
    loop, and keep padding live through the entire network.
    """
    c = diagonals.shape[-1]
    if diagonals.shape != (2*c-1, c):
        raise ValueError('expected [2C-1,C] signed diagonals')
    o = torch.arange(c, device=diagonals.device)[:, None]
    i = torch.arange(c, device=diagonals.device)[None, :]
    d = i-o
    centre = diagonals[d+c-1, o]
    nxt = diagonals[(d+2*c-1).clamp(0, 2*c-2), o]*(i < o)
    prev = diagonals[(d-1).clamp(0, 2*c-2), o]*(i > o)
    return tuple(m[..., None, None] for m in (centre, nxt, prev))


def packed_pointwise(x, weight, bias, scale, enabled=True):
    if not enabled:
        return torch.nn.functional.conv2d(x, weight, bias)
    q = CKKSChannelCodec.quantize(signed_pointwise_diagonals(weight), scale)
    centre, nxt, prev = signed_diagonals_to_matrices(q)
    x_next = torch.roll(x.flatten(2), -1, -1).reshape_as(x)
    x_prev = torch.roll(x.flatten(2), 1, -1).reshape_as(x)
    return (torch.nn.functional.conv2d(x, centre, bias)
            +torch.nn.functional.conv2d(x_next, nxt)
            +torch.nn.functional.conv2d(x_prev, prev))
