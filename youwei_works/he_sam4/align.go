package main

import (
	"fmt"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"math"
)

// Unlike SetScale/RescaleTo, this performs exactly one rescale for an
// arbitrary source/target ratio. Encode 1 at target*q/source, so the decoded
// message is preserved even for a 32->48-bit scale increase.
func alignValueScale(p ckks.Parameters, eval *ckks.Evaluator, enc *ckks.Encoder, ct *rlwe.Ciphertext, target rlwe.Scale) error {
	if ct.Scale.Cmp(target) == 0 {
		return nil
	}
	if ct.Level() == 0 {
		return fmt.Errorf("scale alignment requires one remaining level")
	}
	pt := ckks.NewPlaintext(p, ct.Level())
	*pt.MetaData = *ct.MetaData
	pt.Scale = target.Mul(rlwe.NewScale(p.Q()[ct.Level()])).Div(ct.Scale)
	ones := make([]float64, 1<<ct.LogDimensions.Cols)
	for i := range ones {
		ones[i] = 1
	}
	if err := enc.Encode(ones, pt); err != nil {
		return err
	}
	if err := eval.Mul(ct, pt, ct); err != nil {
		return err
	}
	if err := eval.Rescale(ct, ct); err != nil {
		return err
	}
	if math.Abs(ct.Scale.Div(target).Float64()-1) > 1e-12 {
		return fmt.Errorf("unexpected scale alignment rounding")
	}
	ct.Scale = target
	return nil
}
