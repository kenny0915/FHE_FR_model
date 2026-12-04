package main

import (
	"fmt"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// execIntegerMaskedRot computes the same baby-step/giant-step sum as
// ExecMaskedRot. Every rotation goes through CKKS RotateNew, so the mask
// products and accumulators stay in Q and never mix lazy QP intermediates.
func (x *ConvExecutor) execIntegerMaskedRot(name string, input *rlwe.Ciphertext, scale rlwe.Scale, terms []mrTerm) (*rlwe.Ciphertext, error) {
	started := time.Now()
	level := input.Level()
	if input.Degree() != 1 || !input.IsNTT {
		return nil, fmt.Errorf("%s: expected degree-one NTT ciphertext", name)
	}
	chunk := x.Cfg.KeyChunk
	if chunk <= 0 {
		chunk = 64
	}
	ringQ := x.Params.RingQ().AtLevel(level)
	mask := ringqp.Poly{Q: ringQ.NewPoly()}
	maskMetadata := *input.MetaData
	maskMetadata.Scale = scale
	maskMetadata.IsMontgomery = true
	byBaby := make(map[int][]mrTerm)
	giants := make(map[int]*rlwe.Ciphertext)
	for _, term := range terms {
		if term.Src != 0 || term.Out != 0 || (term.Coefficients == nil && term.Lazy == nil) {
			return nil, fmt.Errorf("%s: expected one source and an integer or decoded mask", name)
		}
		byBaby[term.R] = append(byBaby[term.R], term)
		if giants[term.G] == nil {
			ct := ckks.NewCiphertext(x.Params, 1, level)
			*ct.MetaData = *input.MetaData
			ct.Scale = input.Scale.Mul(scale)
			giants[term.G] = ct
		}
	}
	babySteps := make([]int, 0, len(byBaby))
	for step := range byBaby {
		babySteps = append(babySteps, step)
	}
	sortInts(babySteps)
	for i := 0; i < len(babySteps); i += chunk {
		steps := babySteps[i:min(i+chunk, len(babySteps))]
		x.SetSteps(name+" baby", level, steps)
		for _, step := range steps {
			rotated := input
			if step != 0 {
				var err error
				rotated, err = x.rotateInteger(input, step)
				if err != nil {
					return nil, fmt.Errorf("%s baby %d: %w", name, step, err)
				}
			}
			for _, term := range byBaby[step] {
				if err := embedQATTerm(x.Ecd, x.Params, term, &maskMetadata, mask); err != nil {
					return nil, fmt.Errorf("%s mask: %w", name, err)
				}
				acc := giants[term.G]
				for i := range acc.Value {
					ringQ.MulCoeffsMontgomeryThenAdd(mask.Q, rotated.Value[i], acc.Value[i])
				}
			}
		}
	}
	output := ckks.NewCiphertext(x.Params, 1, level)
	*output.MetaData = *input.MetaData
	output.Scale = input.Scale.Mul(scale)
	giantSteps := make([]int, 0, len(giants))
	for step := range giants {
		giantSteps = append(giantSteps, step)
	}
	sortInts(giantSteps)
	for i := 0; i < len(giantSteps); i += chunk {
		steps := giantSteps[i:min(i+chunk, len(giantSteps))]
		x.SetSteps(name+" giant", level, steps)
		for _, step := range steps {
			rotated := giants[step]
			if step != 0 {
				var err error
				rotated, err = x.rotateInteger(rotated, step)
				if err != nil {
					return nil, fmt.Errorf("%s giant %d: %w", name, step, err)
				}
			}
			for i := range output.Value {
				ringQ.Add(output.Value[i], rotated.Value[i], output.Value[i])
			}
			delete(giants, step)
		}
	}
	fmt.Printf("INTEGER_CONV_Q %s terms=%d L%d time=%s\n", name, len(terms), level, time.Since(started).Round(time.Millisecond))
	return output, nil
}

func (x *ConvExecutor) rotateInteger(input *rlwe.Ciphertext, step int) (*rlwe.Ciphertext, error) {
	if x.rotateForProbe != nil {
		return x.rotateForProbe(x.Eval, input, step)
	}
	return x.Eval.RotateNew(input, step)
}
