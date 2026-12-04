package main

// Diagnostic-only folded-mask schedules for a true HE segment.
import (
	"flag"
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"slices"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

var foldedStateLog = flag.Float64("folded-state-log", 30, "state scale for the diagnostic segment")
var foldedStateStep = flag.Float64("folded-state-step", 0, "additional state scale bits per residual")
var foldedBoostLog = flag.Int("folded-boost-log", 6, "ordinary-block power-of-two DW boost")
var foldedFrom = flag.Int("folded-from", 2, "first block of the diagnostic segment")
var foldedUntil = flag.Int("folded-until", 4, "last block of the diagnostic segment")
var foldedBTSULog = flag.Int("folded-bts-u-log", 29, "BTS output log scale for the DW operand")
var foldedDelayed = flag.Bool("folded-delayed-product", false, "rescale the activation at the next PW1")
var foldedWideLinears = flag.Bool("folded-wide-linears", false, "use 39-bit primes at the three linear rescale positions")

func foldedScale(ct *rlwe.Ciphertext, target rlwe.Scale) {
	if math.Abs(ct.Scale.Div(target).Float64()-1) > 1e-12 {
		panic(fmt.Sprintf("scale mismatch at L%d: actual %.8f target %.8f",
			ct.Level(), logScale(ct), math.Log2(target.Float64())))
	}
	ct.Scale = target
}

func foldedDW(x *ConvExecutor, w *BinFile, n int, inputs []*rlwe.Ciphertext, target rlwe.Scale) *rlwe.Ciphertext {
	layer := fmt.Sprintf("block%d.dw", n)
	weights := tensor(w, layer+".decoded")
	var result *rlwe.Ciphertext
	for branch, ct := range inputs {
		skip := tensor(w, fmt.Sprintf("block%d.s%d", n, branch))
		if allZero(skip) {
			continue
		}
		terms := make([]mrTerm, 0, len(weights)/512)
		for offset := 0; offset < len(weights)/512; offset++ {
			diag := weights[offset*512 : (offset+1)*512]
			if allZero(diag) {
				continue
			}
			values := make([]float64, x.Params.MaxSlots())
			for i := range values {
				channel := i % 512
				values[i] = diag[channel] * skip[channel]
			}
			terms = append(terms, mrTerm{R: -offset * 512, Lazy: func() []float64 { return values }})
		}
		maskScale := target.Div(ct.Scale)
		fmt.Printf("FOLDED_MASK %s branch=%d L%d log2scale=%.6f\n",
			layer, branch, ct.Level(), math.Log2(maskScale.Float64()))
		part, err := x.execIntegerMaskedRot(layer, ct, maskScale, terms)
		must(err)
		foldedScale(part, target)
		if result == nil {
			result = part
		} else {
			must(x.Eval.Add(result, part, result))
		}
	}
	must(x.AddVecs([]*rlwe.Ciphertext{result}, [][]float64{chanVec(tensor(w, layer+".bias"))}))
	x.ReleaseKeys()
	return result
}

func foldedRescale(eval *ckks.Evaluator, ct *rlwe.Ciphertext, count int) {
	for i := 0; i < count; i++ {
		must(eval.Rescale(ct, ct))
	}
}

func foldedPrimeScale(p ckks.Parameters, level, count int) rlwe.Scale {
	scale := rlwe.NewScale(1)
	for i := 0; i < count; i++ {
		scale = scale.Mul(rlwe.NewScale(p.Q()[level-i]))
	}
	return scale
}

func foldedAffineTerm(x *ConvExecutor, ct *rlwe.Ciphertext, weights []float64, target rlwe.Scale, drops int) *rlwe.Ciphertext {
	pt := ckks.NewPlaintext(x.Params, ct.Level())
	pt.Scale = target.Mul(foldedPrimeScale(x.Params, ct.Level(), drops)).Div(ct.Scale)
	must(x.Ecd.Encode(weights, pt))
	product, err := x.Eval.MulNew(ct, pt)
	must(err)
	foldedRescale(x.Eval, product, drops)
	foldedScale(product, target)
	return product
}

func foldedSkip(x *ConvExecutor, w *BinFile, n int, inputs []*rlwe.Ciphertext, target rlwe.Scale, drops int) *rlwe.Ciphertext {
	var result *rlwe.Ciphertext
	for branch, ct := range inputs {
		weights := tensor(w, fmt.Sprintf("block%d.s%d", n, branch))
		if allZero(weights) {
			continue
		}
		product := foldedAffineTerm(x, ct, chanVec(weights), target, drops)
		if result == nil {
			result = product
		} else {
			must(x.Eval.Add(result, product, result))
		}
	}
	return result
}

func foldedWideWorkingParams(base ckks.Parameters, key *rlwe.SecretKey) (ckks.Parameters, *rlwe.SecretKey) {
	literal := base.ParametersLiteral()
	literal.Q = slices.Clone(literal.Q)
	// These are unused 39-bit Montgomery SAM4 primes from the local inventory.
	for i, q := range []uint64{347892350977, 344134254593, 343530274817} {
		checkMontgomeryLimb(q, 39, base.LogN())
		literal.Q[4+2*i] = q
	}
	params, err := ckks.NewParametersFromLiteral(literal)
	must(err)
	// The bootstrap input basis Q0 through Q3 is shared. Use the same sampled
	// ternary secret in both bases so the existing public BTS cache can be used.
	first := base.RingQ().AtLevel(0)
	coefficients := first.NewPoly()
	first.IMForm(key.Value.Q, coefficients)
	first.INTT(coefficients, coefficients)
	for _, value := range coefficients.Coeffs[0] {
		if value != 0 && value != 1 && value != base.Q()[0]-1 {
			panic("expected a ternary secret in coefficient representation")
		}
	}
	working := rlwe.NewSecretKey(params)
	for i, q := range params.Q() {
		for j, value := range coefficients.Coeffs[0] {
			if value == base.Q()[0]-1 {
				working.Value.Q.Coeffs[i][j] = q - 1
			} else {
				working.Value.Q.Coeffs[i][j] = value
			}
		}
	}
	params.RingQ().NTT(working.Value.Q, working.Value.Q)
	params.RingQ().MForm(working.Value.Q, working.Value.Q)
	working.Value.P.Copy(key.Value.P)
	return params, working
}

func foldedProbe(bootParams ckks.Parameters, c BTSConfig, export, cache string) {
	if *foldedFrom < 2 || *foldedUntil < *foldedFrom || *foldedUntil > 4 ||
		*foldedBoostLog < 0 || *foldedBoostLog > 16 || *foldedBTSULog < 20 || *foldedBTSULog > 39 ||
		(*foldedWideLinears && *foldedDelayed) {
		panic("invalid folded probe parameters")
	}
	bootKey := rlwe.NewKeyGenerator(bootParams).GenSecretKeyWithHammingWeightNew(c.H)
	p, key := bootParams, bootKey
	if *foldedWideLinears {
		p, key = foldedWideWorkingParams(bootParams, bootKey)
	}
	var manifest struct{ Budget scaleBudget }
	readJSON(filepath.Join(export, "export_summary.json"), &manifest)
	w, err := LoadBin(filepath.Join(export, "weights.json"), filepath.Join(export, "weights.bin"))
	must(err)
	g, err := LoadBin(filepath.Join(export, "golden.json"), filepath.Join(export, "golden.bin"))
	must(err)
	enc, encrypt, decrypt := ckks.NewEncoder(p), rlwe.NewEncryptor(p, key), rlwe.NewDecryptor(p, key)
	layout := NewLayout(&PlanFile{Slots: 32768, C: 512, Side: 8, Real: 7})
	official := &engine{w: w, budget: manifest.Budget}
	extraLevel := 0
	if *foldedDelayed {
		extraLevel = 1
	}
	linearDrops := 1 + extraLevel
	x := NewConvExecutor(p, key, ConvExecConfig{Slots: 32768, Workers: *workers, KeyChunk: 2, KeyLevelQ: 8 + extraLevel})
	startLevel := 12 - 2*(*foldedFrom) + extraLevel
	fmt.Printf("FOLDED_POLICY deferred_product=%t wide_linears=%t state_log=%.4f step=%.4f boost_log=%d\n",
		*foldedDelayed, *foldedWideLinears, *foldedStateLog, *foldedStateStep, *foldedBoostLog)
	encryptAt := func(name string) *rlwe.Ciphertext {
		pt := ckks.NewPlaintext(p, startLevel)
		pt.Scale = rlwe.NewScale(math.Exp2(*foldedStateLog)).Mul(foldedPrimeScale(p, startLevel, extraLevel))
		must(enc.Encode(tensor(g, name), pt))
		ct, err := encrypt.EncryptNew(pt)
		must(err)
		return ct
	}
	score := func(label, reference string, ct *rlwe.Ciphertext) {
		got := make([]complex128, p.MaxSlots())
		must(enc.Decode(decrypt.DecryptNew(ct), got))
		m := measure([][]complex128{got}, [][]float64{tensor(g, reference)}, layout).Valid
		fmt.Printf("FOLDED_SCORE %s L%d scale=%.6f relative_rmse=%.8g rmse=%.8g signal=%.8g\n",
			label, ct.Level(), logScale(ct), m.RMSE/m.SignalRMS, m.RMSE, m.SignalRMS)
	}
	current := encryptAt(fmt.Sprintf("block%d.res", *foldedFrom-1))
	prev := encryptAt(fmt.Sprintf("block%d.res", *foldedFrom-2))
	p1 := rlwe.NewScale(math.Exp2(float64(manifest.Budget.PW1)))
	p2 := rlwe.NewScale(math.Exp2(float64(manifest.Budget.PW2)))
	for n := *foldedFrom; n <= *foldedUntil; n++ {
		level := current.Level()
		if level != 12-2*n+extraLevel {
			panic("unexpected compute level")
		}
		prev = x.Eval.DropLevelNew(prev, prev.Level()-level)
		inputs := []*rlwe.Ciphertext{current, prev}
		q := foldedPrimeScale(p, level, linearDrops)
		stateTarget := rlwe.NewScale(math.Exp2(*foldedStateLog + float64(n-*foldedFrom+1)*(*foldedStateStep)))
		uBoost := uint64(1) << *foldedBoostLog
		targetSquare := stateTarget.Mul(rlwe.NewScale(p.Q()[level-linearDrops])).Mul(p1)
		gTarget := rlwe.NewScale(math.Sqrt(targetSquare.Div(p2).Div(rlwe.NewScale(uBoost)).Float64()))
		cut := n == 4
		if cut {
			gTarget = bootstrapScale(p, bootstrapRatios[0])
			uBoost = uint64(1) << (manifest.Budget.PW1 + bootstrapRatios[0] - bootstrapRatios[1])
		}
		rawU := foldedDW(x, w, n, inputs, gTarget.Mul(q).Div(p1))
		prefix := fmt.Sprintf("block%d", n)
		score(prefix+".dw", prefix+".dw", rawU)
		gated, err := x.execIntegerMaskedRot(prefix+".pw1", rawU, p1, official.integerTerms(n, "pw1", manifest.Budget.PW1, 0))
		must(err)
		foldedRescale(x.Eval, gated, linearDrops)
		foldedScale(gated, gTarget)
		must(x.AddVecs([]*rlwe.Ciphertext{gated}, [][]float64{chanVec(tensor(w, prefix+".pw1.bias"))}))
		x.ReleaseKeys()
		must(x.Eval.ScaleUp(rawU, rlwe.NewScale(uBoost), rawU))
		foldedRescale(x.Eval, rawU, linearDrops)
		score(prefix+".pw1", prefix+".pw1", gated)
		score(prefix+".u_aligned", prefix+".dw", rawU)
		var skip *rlwe.Ciphertext
		if cut {
			skipTarget := bootstrapScale(p, bootstrapRatios[2])
			skip = foldedSkip(x, w, n, inputs, skipTarget, linearDrops)
			ones := make([]float64, p.MaxSlots())
			for i := range ones {
				ones[i] = 1
			}
			retained := foldedAffineTerm(x, current, ones, bootstrapScale(p, bootstrapRatios[3]), linearDrops)
			foldedScale(rawU, bootstrapScale(p, bootstrapRatios[1]))
			operands := []*rlwe.Ciphertext{gated, rawU, skip, retained}
			refs := []string{prefix + ".pw1", prefix + ".dw", prefix + ".input", "block3.res"}
			for i, ct := range operands {
				if ct.Level() != 3 || ct.Scale.Cmp(bootstrapScale(p, bootstrapRatios[i])) != 0 {
					panic("BTS operands must arrive at L3 and the exact target scale")
				}
				score("bts_input."+refs[i], refs[i], ct)
			}
			x.ReleaseKeys()
			x.Eval = nil
			w.Data = nil
			runtime.GC()
			debug.FreeOSMemory()
			btsOutputLogScales[1] = *foldedBTSULog
			boot := newStreamBoot(bootParams, c, bootKey, cache)
			operands = boot.BootstrapBatch(operands)
			p, key = bootParams, bootKey
			enc, decrypt = ckks.NewEncoder(p), rlwe.NewDecryptor(p, key)
			for i, ct := range operands {
				score("bts_output."+refs[i], refs[i], ct)
			}
			gated, rawU, skip = operands[0], operands[1], operands[2]
			boot = nil
			runtime.GC()
			w, err = LoadBin(filepath.Join(export, "weights.json"), filepath.Join(export, "weights.bin"))
			must(err)
			official.w = w
			x = NewConvExecutor(p, key, ConvExecConfig{Slots: 32768, Workers: *workers, KeyChunk: 2, KeyLevelQ: 15})
		}
		product, err := x.Eval.MulRelinNew(gated, rawU)
		must(err)
		score(prefix+".product_before_rescale", prefix+".product", product)
		if !*foldedDelayed {
			must(x.Eval.Rescale(product, product))
			score(prefix+".product", prefix+".product", product)
		}
		branch, err := x.execIntegerMaskedRot(prefix+".pw2", product, p2, official.integerTerms(n, "pw2", manifest.Budget.PW2, 0))
		must(err)
		must(x.AddVecs([]*rlwe.Ciphertext{branch}, [][]float64{chanVec(tensor(w, prefix+".pw2.bias"))}))
		x.ReleaseKeys()
		if cut && *foldedDelayed {
			ones := make([]float64, p.MaxSlots())
			for i := range ones {
				ones[i] = 1
			}
			skip = foldedAffineTerm(x, skip, ones, branch.Scale, 0)
		} else if cut {
			must(alignValueScale(p, x.Eval, x.Ecd, skip, branch.Scale))
		} else {
			skip = foldedSkip(x, w, n, inputs, branch.Scale, 1)
		}
		skip = x.Eval.DropLevelNew(skip, skip.Level()-branch.Level())
		prev = current
		current, err = x.Eval.AddNew(branch, skip)
		must(err)
		score(prefix+".res", prefix+".res", current)
	}
	fmt.Printf("FOLDED_PREFIX_COMPLETE blocks=%d-%d extra_bts_normalization=0\n", *foldedFrom, *foldedUntil)
}
