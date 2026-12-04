// ============================================================================
// myc2s.go — 手動 CoeffsToSlots(C2S),與 mys2c.go 同一套方法
// ============================================================================
//
// 與 S2C 的三個差異:
//  1. 矩陣方向:C2S 算的是 B = (1/n)·A^H(homomorphic encoding)。
//     因子化:B = (1/2·S^(1))^H @ … @ (1/2·S^(n/2))^H —— 「頂層(粗)stage 先作用」,
//     每個基本 butterfly level 帶一個 1/2(合起來就是 1/n)。
//     C2S 的第 i 個 stage = hermitian( S2C 群 [logn−K_i, logn−K_{i-1}) ) × (1/2)^{k_i}
//     hermitian 對角線變換:diag_e(G^H)[t] = conj( diag_{(n−e) mod n}(G)[(t+e) mod n] )
//  2. Scaling:C2SScaling = qDiv / (K · qDiff)(照 bootstrapping/evaluator.go):
//     qDiff = q0 / 2^round(log2(q0)),qDiv = min(1, Mod1Scale/2^round(log2(q0)))
//     一樣攤成 Scaling^(1/d) 進每個 stage(bignum.Pow)。
//  3. RepackImagAsReal:矩陣跑完後拆 real/imag 兩個密文(照 dft.go 的順序,逐 bit 同):
//     ctReal = Conjugate(zV)            ← 一次共軛 key-switch(要共軛 key!)
//     ctImag = (zV − ctReal) · (−i)     ← Sub + 乘 −i(乘 ±i 是精確運算)
//     ctReal = ctReal + zV              ← = 2·Re(zV);×2 已被 Scaling 補償
//
// stage 的評估(①Decompose ②baby hoisted ③MultSum ④per-giant ModDown ⑤Rescale)
// 完全復用 mys2c.go 的 myBSGS —— 同一個雙層迴圈,C2S 只是餵不同的對角線。
//
// 【用法(接在 slim pipeline 的 ScaleDown + ModUp 之後)】
//
//	cfgC := C2SConfig{Ks: []int{5,5,5}, N1s: []int{4096,256,8}, Scaling: SlimC2SScaling(params, 16, EvalModq)}
//	preC, err := PrepareC2S(params, encoder, cfgC)
//	myEvalC := NewC2SEvaluatorDH(params, sk, preC, evk)     // 含共軛 key
//	myReal, myImag, err := MyC2S_DHManual(params, myEvalC, ctCopy, preC)
//	// 對照:real0, imag0, _ := eval.CoeffsToSlots(ct) → CompareS2C 各比一次 → 同設定應 0
//
// ============================================================================
package main

import (
	"fmt"
	"math"
	"math/big"
	"sort"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// C2SConfig:與 S2CConfig 同構。注意 Ks 的語意:S_1 蓋「最頂(粗)」的 k_1 層
// (lattigo 均分 (5,5,5) 時,n1 的 lattigo 選擇是 (4096,256,8) —— S2C 的鏡像)。
type C2SConfig struct {
	Ks      []int
	N1s     []int
	Scaling float64
}

// SlimC2SScaling:照 bootstrapping/evaluator.go 的公式算 C2S 總常數。
//
//	K = Mod1 的區間(slim 預設 16);mod1LogScale = EvalModq(slim 60)
func SlimC2SScaling(params ckks.Parameters, K float64, mod1LogScale int) float64 {
	q0 := float64(params.Q()[0])
	qDiff := q0 / math.Exp2(math.Round(math.Log2(q0)))
	qDiv := math.Exp2(float64(mod1LogScale)) / math.Exp2(math.Round(math.Log2(q0)))
	if qDiv > 1 {
		qDiv = 1
	}
	return qDiv / (K * qDiff)
}

// ---------------------------------------------------------------------------
// C2S 對角線:原生照抄 lattigo ifftPlainVec 的構造(不再用 conj(S2C) 再轉)
// ---------------------------------------------------------------------------
//
// lattigo ifftPlainVec(對 block 大小 2mm、butterfly 距離 mm)的三條對角線:
//
//	上半列:diag 0   = roots[0](=1),diag +mm = roots[0](=1)
//	下半列:diag −mm = roots[kk],  diag 0   = −roots[kk]
//	kk = (8mm − (5^j mod 8mm)) · gap,gap = n/(2mm)   ← 即 4n − e:
//	「共軛」是用查表負指數 roots[4n−e],不是對 roots[e] 翻符號 ——
//	表未必逐 bit 共軛對稱,要 0 就必須和它查同一格!
func c2sElemDiagsBig(logn, t int, roots []*bignum.Complex, prec uint) map[int][]*bignum.Complex {
	n := 1 << logn
	mm := 1 << t      // butterfly 距離(= lattigo 的 tt)
	blk := 2 * mm     // block 大小(= lattigo 的 m)
	gap := n / blk    // = n/(2mm)
	mask := 4*blk - 1 // = 8mm − 1
	diags := map[int][]*bignum.Complex{}
	get := func(off int) []*bignum.Complex {
		off = ((off % n) + n) % n
		if _, ok := diags[off]; !ok {
			diags[off] = zeroVec(n, prec)
		}
		return diags[off]
	}
	d0, dp, dm := get(0), get(mm), get(n-mm)

	fourN := 4 * n
	p5 := 1
	// 每個 block 內 local j 的 twiddle 相同(先算好 mm 個)
	kks := make([]int, mm)
	for j := 0; j < mm; j++ {
		kks[j] = (4*blk - (p5 & mask)) * gap // = 4n − e,e = gap·(5^j mod 8mm)
		p5 = p5 * 5 % fourN
	}
	for base := 0; base < n; base += blk {
		for j := 0; j < mm; j++ {
			idx1, idx2 := base+j, base+j+mm
			addCInPlace(d0[idx1], roots[0]) // 上半 diag0:+1
			addCInPlace(dp[idx1], roots[0]) // 上半 diag+mm:+1
			c := newC(prec)                 // 下半 diag−mm:roots[kk]
			c[0].Set(roots[kks[j]][0])
			c[1].Set(roots[kks[j]][1])
			addCInPlace(dm[idx2], c)
			cn := newC(prec) // 下半 diag0:−roots[kk](兩分量都取負,照 lattigo 的 Neg)
			cn[0].Neg(roots[kks[j]][0])
			cn[1].Neg(roots[kks[j]][1])
			addCInPlace(d0[idx2], cn)
		}
	}
	return diags
}

// C2SStageDiagsBig:C2S 第 i 個(1-indexed)stage。
// 覆蓋 butterfly 距離 t ∈ [logn−K_i, logn−K_{i-1})(粗的先作用);
// 合成順序照抄 lattigo GenMatrices(encode):從「最粗」起頭,較細的逐一從左邊乘入
//
//	G = E_fine · ( … · (E_next · E_coarsest) )
//
// scaling:先 ÷(2n)(1/n 正規化 + repack 的 1/2)再 ^(1/d)(照 GenMatrices 順序)。
func C2SStageDiagsBig(params ckks.Parameters, cfg C2SConfig, i int) map[int][]*bignum.Complex {
	logn := params.LogMaxSlots()
	n := 1 << logn
	prec := params.EncodingPrecision()
	roots := ckks.GetRootsBigComplex(n<<2, prec)

	Ki := 0
	for _, k := range cfg.Ks[:i] {
		Ki += k
	}
	k := cfg.Ks[i-1]
	tTop := logn - (Ki - k) - 1 // 群內最粗的 butterfly 距離指數
	tLow := logn - Ki           // 群內最細

	diags := c2sElemDiagsBig(logn, tTop, roots, prec)
	for t := tTop - 1; t >= tLow; t-- {
		diags = composeDiagsBig(c2sElemDiagsBig(logn, t, roots, prec), diags, n, prec)
	}

	if cfg.Scaling <= 0 {
		panic(fmt.Sprintf("C2SConfig.Scaling = %v:必須是正的乘法常數(用 SlimC2SScaling 算)", cfg.Scaling))
	}
	scaling := new(big.Float).SetPrec(prec).SetFloat64(cfg.Scaling)
	scaling.Quo(scaling, new(big.Float).SetFloat64(float64(2*n)))
	part := bignum.Pow(scaling, new(big.Float).Quo(
		new(big.Float).SetFloat64(1),
		new(big.Float).SetFloat64(float64(len(cfg.Ks)))))
	for _, v := range diags {
		for t := range v {
			v[t][0].Mul(v[t][0], part)
			v[t][1].Mul(v[t][1], part)
		}
	}
	return diags
}

// ---------------------------------------------------------------------------
// 預計算 / keys / 評估 —— 復用 mys2c.go 的 S2CStage、myBSGSIndex、myBSGS
// ---------------------------------------------------------------------------

// PrepareC2S:startLevel 必須 = C2S「輸入密文的實際 level」!
// (slim 走完 ScaleDown+ModUp 後通常是 params.MaxLevelQ(),但務必用
//
//	ctC2SIn.Level() 傳進來 —— pt 的 scale 逐 stage 綁定 q[startLevel-(i-1)],
//	對不上的話 Rescale 會多除好幾顆 prime,level 一路燒到 0。)
func PrepareC2S(params ckks.Parameters, ecd *ckks.Encoder, cfg C2SConfig,
	startLevel int) (*S2CPrecomp, error) {

	if len(cfg.Ks) != len(cfg.N1s) {
		return nil, fmt.Errorf("len(Ks)=%d != len(N1s)=%d", len(cfg.Ks), len(cfg.N1s))
	}
	cols := params.MaxSlots()
	levelP := params.MaxLevelP()
	ringQP := params.RingQP().AtLevel(startLevel, levelP)

	pre := &S2CPrecomp{StartLevel: startLevel}
	buf := zeroVec(cols, params.EncodingPrecision())

	for i := 1; i <= len(cfg.Ks); i++ {

		diags := C2SStageDiagsBig(params, cfg, i)
		idx := make([]int, 0, len(diags))
		for off := range diags {
			idx = append(idx, off)
		}
		sort.Ints(idx)

		st := &S2CStage{
			N1:     cfg.N1s[i-1],
			LevelQ: startLevel,
			LevelP: levelP,
			Scale:  rlwe.NewScale(params.Q()[startLevel-(i-1)]),
			Vec:    map[int]ringqp.Poly{},
		}
		st.Index, st.Giants, st.Babies = myBSGSIndex(idx, cols, st.N1)

		st.MetaData = &rlwe.MetaData{
			PlaintextMetaData: rlwe.PlaintextMetaData{
				LogDimensions: ring.Dimensions{Rows: 0, Cols: params.LogMaxSlots()},
				Scale:         st.Scale,
				IsBatched:     true,
			},
			CiphertextMetaData: rlwe.CiphertextMetaData{
				IsNTT:        true,
				IsMontgomery: true,
			},
		}

		for g, list := range st.Index {
			rot := (-g) & (cols - 1)
			for _, b := range list {
				off := g + b
				p := ringQP.NewPoly()
				rotateIntoBig(diags[off], rot, buf)
				if err := ecd.Embed(buf, st.MetaData, p); err != nil {
					return nil, fmt.Errorf("Embed(diag %d): %w", off, err)
				}
				st.Vec[off] = p
			}
		}
		pre.Stages = append(pre.Stages, st)
	}
	return pre, nil
}

// NewC2SEvaluatorDH:比 S2C 版多一把「共軛 key」(repack 的 Conjugate 需要)
func NewC2SEvaluatorDH(params ckks.Parameters, sk *rlwe.SecretKey, pre *S2CPrecomp,
	reuse rlwe.EvaluationKeySet) *ckks.Evaluator {

	set := map[uint64]bool{params.GaloisElementForComplexConjugation(): true}
	for _, st := range pre.Stages {
		for _, k := range st.Babies {
			if k != 0 {
				set[params.GaloisElement(k)] = true
			}
		}
		for _, k := range st.Giants {
			if k != 0 {
				set[params.GaloisElement(k)] = true
			}
		}
	}
	kgen := rlwe.NewKeyGenerator(params)
	keys := make([]*rlwe.GaloisKey, 0, len(set))
	for g := range set {
		if reuse != nil {
			if k, err := reuse.GetGaloisKey(g); err == nil {
				keys = append(keys, k)
				continue
			}
		}
		keys = append(keys, kgen.GenGaloisKeysNew([]uint64{g}, sk)...)
	}
	return ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(nil, keys...))
}

// MyC2S_DHManual:C2S 本體。stage 迴圈與 S2C 完全相同(復用 myBSGS),
// 最後照 dft.go 的順序拆 real/imag(逐 bit 對齊)。
func MyC2S_DHManual(params ckks.Parameters, ckksEval *ckks.Evaluator,
	ctIn *rlwe.Ciphertext, pre *S2CPrecomp) (ctReal, ctImag *rlwe.Ciphertext, err error) {

	if ctIn.Level() != pre.StartLevel {
		return nil, nil, fmt.Errorf(
			"C2S 輸入 level = %d,但 PrepareC2S 是用 startLevel = %d 編的 pt scale;"+
				"請用 PrepareC2S(params, ecd, cfg, ctIn.Level()) 重新預計算",
			ctIn.Level(), pre.StartLevel)
	}

	zV := ctIn.CopyNew()

	// ---- 三個 stage:①—⑤ 與 S2C 同一套 ----
	for _, st := range pre.Stages {

		levelQ := zV.Level()
		levelP := st.LevelP

		beta := params.BaseRNSDecompositionVectorSize(levelQ, levelP)
		ringQPd := params.RingQP().AtLevel(levelQ, levelP)
		buffDecompQP := make([]ringqp.Poly, beta)
		for j := range buffDecompQP {
			buffDecompQP[j] = ringQPd.NewPoly()
		}
		ckksEval.DecomposeNTT(levelQ, levelP, levelP+1, zV.Value[1], zV.IsNTT, buffDecompQP)

		ctPreRot := map[int]*rlwe.Element[ringqp.Poly]{}
		for _, b := range st.Babies {
			if b == 0 {
				continue
			}
			el := rlwe.NewElementExtended(params, 1, levelQ, levelP)
			if err = ckksEval.AutomorphismHoistedLazy(levelQ, zV, buffDecompQP,
				params.GaloisElement(b), el); err != nil {
				return nil, nil, fmt.Errorf("AutomorphismHoistedLazy(baby %d): %w", b, err)
			}
			ctPreRot[b] = el
		}

		out := ckks.NewCiphertext(params, 1, levelQ)
		if err = myBSGS(params, ckksEval, zV, st, ctPreRot, out); err != nil {
			return nil, nil, err
		}
		if err = ckksEval.Rescale(out, out); err != nil {
			return nil, nil, err
		}
		zV = out
	}

	// ---- RepackImagAsReal(照 dft.go CoeffsToSlots 的順序)----
	// ctReal = Conjugate(zV);ctImag = (zV − ctReal)·(−i);ctReal = ctReal + zV
	ctReal = ckks.NewCiphertext(params, 1, zV.Level())
	if err = ckksEval.Conjugate(zV, ctReal); err != nil {
		return nil, nil, fmt.Errorf("Conjugate: %w", err)
	}
	ctImag = ckks.NewCiphertext(params, 1, zV.Level())
	if err = ckksEval.Sub(zV, ctReal, ctImag); err != nil {
		return nil, nil, err
	}
	if err = ckksEval.Mul(ctImag, -1i, ctImag); err != nil {
		return nil, nil, err
	}
	if err = ckksEval.Add(ctReal, zV, ctReal); err != nil {
		return nil, nil, err
	}
	// full-slot(LogSlots == LogMaxSlots)不需要 rotate-repack 分支

	return ctReal, ctImag, nil
}
