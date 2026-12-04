package main

import (
	"fmt"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"math"
)

// Import the actual rounded polynomial, not decoded-and-reencoded weights.
// A slot rotation is an exact signed coefficient permutation; lifts are exact
// powers of two. NTTSparseAndMontgomery expands the degree-1024 subring.
func embedQATTerm(e *ckks.Encoder, p ckks.Parameters, t mrTerm, m *rlwe.MetaData, z ringqp.Poly) error {
	if t.Coefficients == nil {
		return e.Embed(t.mask(), m, z)
	}
	if len(t.Coefficients) != 1024 || p.N() != 65536 {
		return fmt.Errorf("integer payload shape mismatch")
	}
	if m.Scale.Cmp(rlwe.NewScale(math.Exp2(float64(t.CoefficientBits+t.LiftBits)))) != 0 {
		return fmt.Errorf("integer payload scale mismatch")
	}
	gal := p.GaloisElement(-t.PreRotate) % 2048
	var coeff [1024]int64
	for i, v := range t.Coefficients {
		if math.Trunc(v) != v || math.Abs(v) >= math.Exp2(float64(62-t.LiftBits)) {
			return fmt.Errorf("inexact/overflowing integer coefficient")
		}
		j := uint64(i) * gal % 2048
		x := int64(v) << t.LiftBits
		if j >= 1024 {
			j -= 1024
			x = -x
		}
		coeff[j] = x
	}
	for f, pol := range [][][]uint64{z.Q.Coeffs, z.P.Coeffs} {
		moduli := p.Q()
		if f == 1 {
			moduli = p.P()
		}
		for l, v := range pol {
			q := int64(moduli[l])
			for i, c := range coeff {
				r := c % q
				if r < 0 {
					r += q
				}
				v[i] = uint64(r)
			}
		}
	}
	meta := *m
	meta.LogDimensions.Cols = 9
	rlwe.NTTSparseAndMontgomery(p.RingQ().AtLevel(z.Q.Level()), &meta, z.Q)
	if z.P.Level() >= 0 {
		rlwe.NTTSparseAndMontgomery(p.RingP().AtLevel(z.P.Level()), &meta, z.P)
	}
	return nil
}
