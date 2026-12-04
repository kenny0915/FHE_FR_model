// pm_exec.go — 密文執行核心:ConvExecutor(keys 管理、Square、ResAdd、AddVecs)與
// ExecMaskedRot(masked rotate-sum,double hoisting、(out,giant) QP 累加)。
//
// 【來源】逐字取自 IResNet50/go/fenc_conv.go(ConvExecutor、Square、ResAdd、AddVecs)與
// fenc_aac.go(mrTerm、ExecMaskedRot、SimMaskedRot、sortInts)、fenc_sim.go(rollLeft);
// 只拿掉 FEnc² fragment layout 專用的 ExecConv / AddChvec / AAC。primitive 與 cost 表的對應:
//
//	DecomposeNTT             ← ① 每個 source ct 拆 digit 一次(1st hoisting)
//	AutomorphismHoistedLazy  ← ② 該 source 的每個 baby 步距各一次,輸出留在 QP
//	ringQP MulCoeffsMontgomeryThenAdd ← ③ mask ⊙ baby,累加進 (out, giant) 的 QP 累加器
//	ModDownQPtoQNTT + GadgetProductLazy + AutomorphismNTTWithIndex ← ④ giant
//	ModDownQPtoQNTT ×2 ← 收尾除 P;Rescale ← 吃掉這層的 prime(1 level)
//
// 【scale 簿記】mask 的明文 scale = q[levelQ]·Δ/scale_in,乘後 Rescale 回到 Δ;bias 用 ct.Scale 編碼直接相加(0 level)。
package main

import (
	"fmt"
	"math"
	"runtime"
	"runtime/debug"
	"sort"
	"sync"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// ConvExecConfig — 執行期設定(字面值寫在 main.go)。
type ConvExecConfig struct {
	PlaintextScale      float64     // Experiment override; zero retains original rule.
	ExactPlaintextScale *rlwe.Scale // Exact q/2^k override for 60-bit prime, avoiding float64 q truncation in scale metadata.
	DeferRescale        bool        // Experiment: preserve product scale and input level.
	Slots               int         // = plan file 的 slots(32768)
	Verbose             bool        // 印每個 source / out 的進度與時間
	KeyLevelQ           int         // galois/relin key 生到哪個 level(<0 = MaxLevel;應用層 = 新鮮加密 level)
	Workers             int         // mask Embed+乘加的平行 worker 數(0 = NumCPU)
	KeyChunk            int         // ExecMaskedRot 一次生幾把 galois key(0 = 64);AAC phase C 有 256–512 個步距
}

// ConvExecutor — conv 執行器。keys 依 plan 需要生成(SetPlans),同一組 evaluator
// 供 ExecConv / Square / AddChvec / ResAdd 共用。
//
// ⚠ key 體積:LevelQ=18 時一把 galois key ≈ 4 digit × 2 × 24 limb × 512 KB ≈ 96 MB;
// layer1.0.conv1 一層就要 79 把(≈ 7.6 GB),所以預設「一個 plan 一組 keys」,
// 換 plan 就重生、舊的交給 GC。這是記憶體受限硬體要面對的真問題,先照實做。
type ConvExecutor struct {
	Params ckks.Parameters
	Cfg    ConvExecConfig
	Ecd    *ckks.Encoder
	Eval   *ckks.Evaluator

	sk             *rlwe.SecretKey
	rlk            *rlwe.RelinearizationKey
	have           map[uint64]bool // 目前 evaluator 裡有的 galois element
	haveLevel      int             // 這些 key 生在哪一級
	rotateForProbe func(*ckks.Evaluator, *rlwe.Ciphertext, int) (*rlwe.Ciphertext, error)
}

// NewConvExecutor — 生 relin key(Square 用)+ 這些 plan 的 galois keys。
func NewConvExecutor(params ckks.Parameters, sk *rlwe.SecretKey, cfg ConvExecConfig) *ConvExecutor {
	x := &ConvExecutor{Params: params, Cfg: cfg, Ecd: ckks.NewEncoder(params), sk: sk}
	x.rlk = rlwe.NewKeyGenerator(params).GenRelinearizationKeyNew(sk, x.evkParams()...)
	x.Eval = ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(x.rlk)) // 先有一個只帶 relin 的 evaluator(Add / Square 用)
	return x
}

func (x *ConvExecutor) evkParams() []rlwe.EvaluationKeyParameters {
	if x.Cfg.KeyLevelQ < 0 {
		return nil
	}
	lq := x.Cfg.KeyLevelQ
	return []rlwe.EvaluationKeyParameters{{LevelQ: &lq}}
}

func (x *ConvExecutor) evkParamsAt(levelQ int) []rlwe.EvaluationKeyParameters {
	if x.Cfg.KeyLevelQ < 0 {
		return nil // lattigo 預設(MaxLevel)
	}
	lq := levelQ
	return []rlwe.EvaluationKeyParameters{{LevelQ: &lq}}
}

// SetSteps — 直接給旋轉步距(AAC / fc 用),語意同 SetPlans。
func (x *ConvExecutor) SetSteps(label string, levelQ int, steps []int) {
	set := map[uint64]bool{}
	for _, k := range steps {
		if k != 0 {
			set[x.Params.GaloisElement(k)] = true
		}
	}
	need := make([]uint64, 0, len(set))
	for g := range set {
		need = append(need, g)
	}
	sort.Slice(need, func(i, j int) bool { return need[i] < need[j] })
	x.ensureGalois(need, label, levelQ)
}

// ensureGalois — keys 生在 min(KeyLevelQ, levelQ):密文在哪一級,key 就只需要到那一級
// (每少一顆 limb 每把 key 少 ~4 MB;AAC phase C 一次要幾百把,這很有差)。
func (x *ConvExecutor) ensureGalois(need []uint64, names string, levelQ int) {
	if x.Cfg.KeyLevelQ >= 0 && levelQ > x.Cfg.KeyLevelQ {
		levelQ = x.Cfg.KeyLevelQ
	}
	if x.have != nil && x.haveLevel >= levelQ {
		sub := true
		for _, g := range need {
			if !x.have[g] {
				sub = false
				break
			}
		}
		if sub {
			return
		}
	}
	t0 := time.Now()
	kgen := rlwe.NewKeyGenerator(x.Params)
	gks := kgen.GenGaloisKeysNew(need, x.sk, x.evkParamsAt(levelQ)...)
	x.haveLevel = levelQ
	x.have = map[uint64]bool{}
	for _, g := range need {
		x.have[g] = true
	}
	x.Eval = ckks.NewEvaluator(x.Params, rlwe.NewMemEvaluationKeySet(x.rlk, gks...))
	{
		fmt.Printf("  [keys] %d galois keys for %s(LevelQ=%d)  %v\n",
			len(need), names, levelQ, time.Since(t0).Round(time.Millisecond))
	}
}

// ReleaseKeys — 丟掉 conv 的 galois keys(evaluator 只留 relin key),把記憶體還給 OS。
// BTS boundary 前呼叫:BTS 的 keys(S2C/C2S 兩百把 @ L29)和 conv 的 keys 不能同時在。
func (x *ConvExecutor) ReleaseKeys() {
	x.Eval = ckks.NewEvaluator(x.Params, rlwe.NewMemEvaluationKeySet(x.rlk))
	x.have = nil
	runtime.GC()
	debug.FreeOSMemory()
}

// MemMB — 目前 heap 使用量(MB),印給人看。
func MemMB() float64 {
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	return float64(m.HeapAlloc) / 1e6
}

// ResAdd — 殘差相加:高的支路 mod-drop 到低的那邊(0 level),scale 必須已相等
// (ExecConv 的輸出一律落在 DefaultScale,所以 conv2 輸出 + 新鮮/down 輸出直接相等)。
func (x *ConvExecutor) ResAdd(main, id []*rlwe.Ciphertext) ([]*rlwe.Ciphertext, error) {
	if len(main) != len(id) {
		return nil, fmt.Errorf("ResAdd: len(main)=%d != len(id)=%d", len(main), len(id))
	}
	out := make([]*rlwe.Ciphertext, len(main))
	for i := range main {
		a, b := main[i], id[i]
		if a.Scale.Cmp(b.Scale) != 0 {
			// Square 的輸出 scale = Δ²/q ≠ Δ(stem.square 直接當 skip 時會遇到):把 level 較高的那邊
			// 用 SetScale 對齊到另一邊(乘常數 + rescale,吃 1 level;skip 的 level 本來就比 main 高 4)。
			switch {
			case b.Level() > a.Level():
				b = b.CopyNew()
				if err := x.Eval.SetScale(b, a.Scale); err != nil {
					return nil, fmt.Errorf("ResAdd ct %d: SetScale(id): %w", i, err)
				}
			case a.Level() > b.Level():
				a = a.CopyNew()
				if err := x.Eval.SetScale(a, b.Scale); err != nil {
					return nil, fmt.Errorf("ResAdd ct %d: SetScale(main): %w", i, err)
				}
			default:
				return nil, fmt.Errorf("ResAdd ct %d: scale 不同 2^%.6f vs 2^%.6f 且同 level,無法對齊",
					i, math.Log2(a.Scale.Float64()), math.Log2(b.Scale.Float64()))
			}
		}
		lv := a.Level()
		if b.Level() < lv {
			lv = b.Level()
		}
		if a.Level() > lv {
			a = x.Eval.DropLevelNew(a, a.Level()-lv)
		}
		if b.Level() > lv {
			b = x.Eval.DropLevelNew(b, b.Level()-lv)
		}
		o := ckks.NewCiphertext(x.Params, 1, lv)
		if err := x.Eval.Add(a, b, o); err != nil {
			return nil, fmt.Errorf("ResAdd ct %d: %w", i, err)
		}
		out[i] = o
	}
	return out, nil
}

// AddVecs — 對每顆 ct 加一個明文向量(bias map),0 level,in-place。
func (x *ConvExecutor) AddVecs(cts []*rlwe.Ciphertext, vecs [][]float64) error {
	if len(vecs) != len(cts) {
		return fmt.Errorf("AddVecs: len(vecs)=%d != len(cts)=%d", len(vecs), len(cts))
	}
	for i, ct := range cts {
		pt := ckks.NewPlaintext(x.Params, ct.Level())
		pt.Scale = ct.Scale
		if err := x.Ecd.Encode(vecs[i], pt); err != nil {
			return fmt.Errorf("AddVecs: Encode ct %d: %w", i, err)
		}
		if err := x.Eval.Add(ct, pt, ct); err != nil {
			return fmt.Errorf("AddVecs: Add ct %d: %w", i, err)
		}
	}
	return nil
}

// Square — 活化 = 純 Square + relin + Rescale(1 level),in-place。
func (x *ConvExecutor) Square(cts []*rlwe.Ciphertext) error {
	for i, ct := range cts {
		sq, err := x.Eval.MulRelinNew(ct, ct)
		if err != nil {
			return fmt.Errorf("Square: MulRelin ct %d: %w", i, err)
		}
		if err := x.Eval.Rescale(sq, sq); err != nil {
			return fmt.Errorf("Square: Rescale ct %d: %w", i, err)
		}
		cts[i] = sq
	}
	return nil
}

// mrTerm — 一項 masked rotate:out[Out] += rot(src[Src], R) ⊙ Mask(Mask 已是預旋轉後的)。
type mrTerm struct {
	Src, Out, R                          int
	G                                    int // giant 步距(0 = 無):out += rot(Σ_b rot(src,R)⊙Mask, G);Mask 要已預旋轉 G
	Coefficients                         []float64
	CoefficientBits, LiftBits, PreRotate int
	Mask                                 []float64
	Lazy                                 func() []float64 // Mask 為 nil 時現算(fc 有 2.5 萬個 mask,不能全放記憶體)
}

func (t *mrTerm) mask() []float64 {
	if t.Mask != nil {
		return t.Mask
	}
	return t.Lazy()
}

// ExecMaskedRot — Σ 項的通用核心(source-major hoisting,每個 out 一組 QP 累加器)。
// 輸出 nOut 顆 ct,level = 輸入 − 1,scale = Δ。
func (x *ConvExecutor) ExecMaskedRot(name string, srcs []*rlwe.Ciphertext, nOut int, terms []mrTerm) ([]*rlwe.Ciphertext, error) {
	params, slots := x.Params, x.Cfg.Slots
	t0 := time.Now()
	levelQ := srcs[0].Level()
	levelP := params.MaxLevelP()
	for i, ct := range srcs {
		if ct.Level() != levelQ {
			return nil, fmt.Errorf("%s: src %d level %d != %d", name, i, ct.Level(), levelQ)
		}
	}
	eval := x.Eval // 每個 chunk 換 keys 後會更新

	ringQP := params.RingQP().AtLevel(levelQ, levelP)
	ringQ, ringP := ringQP.RingQ, ringQP.RingP
	PBig := ringP.ModulusAtLevel[levelP]
	target := params.DefaultScale()
	ptScale := rlwe.NewScale(params.Q()[levelQ]).Mul(target).Div(srcs[0].Scale)
	if x.Cfg.PlaintextScale > 0 {
		ptScale = rlwe.NewScale(x.Cfg.PlaintextScale)
	}
	if x.Cfg.ExactPlaintextScale != nil {
		ptScale = *x.Cfg.ExactPlaintextScale
	}
	ptMeta := &rlwe.MetaData{
		PlaintextMetaData: rlwe.PlaintextMetaData{
			LogDimensions: ring.Dimensions{Rows: 0, Cols: params.LogMaxSlots()},
			Scale:         ptScale, IsBatched: true},
		CiphertextMetaData: rlwe.CiphertextMetaData{IsNTT: true, IsMontgomery: true},
	}

	bySrc := make([][]int, len(srcs))
	for ti, t := range terms {
		if t.Src < 0 || t.Src >= len(srcs) || t.Out < 0 || t.Out >= nOut {
			return nil, fmt.Errorf("%s: term %d 索引超出範圍", name, ti)
		}
		bySrc[t.Src] = append(bySrc[t.Src], ti)
	}
	type accQP struct{ c0, c1 ringqp.Poly }
	type ogKey struct{ o, g int }
	acc := map[ogKey]*accQP{}
	var ogList []ogKey
	giantSet := map[int]bool{}
	for _, t := range terms {
		g := ((t.G % slots) + slots) % slots
		k := ogKey{t.Out, g}
		if _, ok := acc[k]; !ok {
			acc[k] = &accQP{ringQP.NewPoly(), ringQP.NewPoly()}
			ogList = append(ogList, k)
		}
		if g != 0 {
			giantSet[g] = true
		}
	}
	beta := params.BaseRNSDecompositionVectorSize(levelQ, levelP)
	decomp := make([]ringqp.Poly, beta)
	for j := range decomp {
		decomp[j] = ringQP.NewPoly()
	}
	ctP0, ctP1 := ringQ.NewPoly(), ringQ.NewPoly()
	nRot := 0

	chunk := x.Cfg.KeyChunk
	if chunk <= 0 {
		chunk = 64
	}
	// 全部 term 的旋轉步距(去重、排序),切成 chunk:每個 chunk 只生它的 keys,
	// 記憶體 = chunk 把 key + chunk 個 hoisted 旋轉(phase C 一次有 256–512 個步距,不切放不下)
	stepSet := map[int]bool{}
	for _, t := range terms {
		if r := ((t.R % slots) + slots) % slots; r != 0 {
			stepSet[r] = true
		}
	}
	allSteps := make([]int, 0, len(stepSet))
	for r := range stepSet {
		allSteps = append(allSteps, r)
	}
	sortInts(allSteps)
	var chunks [][]int
	for i := 0; i < len(allSteps); i += chunk {
		j := i + chunk
		if j > len(allSteps) {
			j = len(allSteps)
		}
		chunks = append(chunks, allSteps[i:j])
	}
	if len(chunks) == 0 {
		chunks = [][]int{{}}
	}

	for ci, steps := range chunks {
		x.SetSteps(fmt.Sprintf("%s chunk %d/%d", name, ci+1, len(chunks)), levelQ, steps)
		eval = x.Eval
		inChunk := map[int]bool{}
		for _, r := range steps {
			inChunk[r] = true
		}
		if ci == 0 {
			inChunk[0] = true // r=0 的 term 在第一個 chunk 做
		}
		for s, ct := range srcs {
			// 這個 source 在這個 chunk 裡有沒有事做
			var mine []int
			for _, ti := range bySrc[s] {
				if inChunk[((terms[ti].R%slots)+slots)%slots] {
					mine = append(mine, ti)
				}
			}
			if len(mine) == 0 {
				continue
			}
			ctP0.CopyLvl(levelQ, ct.Value[0])
			ctP1.CopyLvl(levelQ, ct.Value[1])
			ringQ.MulScalarBigint(ctP0, PBig, ctP0)
			ringQ.MulScalarBigint(ctP1, PBig, ctP1)
			eval.DecomposeNTT(levelQ, levelP, levelP+1, ct.Value[1], ct.IsNTT, decomp)
			rot := map[int]*rlwe.Element[ringqp.Poly]{}
			for _, ti := range mine {
				r := ((terms[ti].R % slots) + slots) % slots
				if r == 0 || rot[r] != nil {
					continue
				}
				el := rlwe.NewElementExtended(params, 1, levelQ, levelP)
				if err := eval.AutomorphismHoistedLazy(levelQ, ct, decomp, params.GaloisElement(r), el); err != nil {
					return nil, fmt.Errorf("%s: AutomorphismHoistedLazy(s=%d, r=%d): %w", name, s, r, err)
				}
				rot[r] = el
				nRot++
			}
			// 按 (out, giant) 分組平行(同組只寫自己的 acc)
			groups := map[ogKey][]int{}
			var keys []ogKey
			for _, ti := range mine {
				k := ogKey{terms[ti].Out, ((terms[ti].G % slots) + slots) % slots}
				if _, ok := groups[k]; !ok {
					keys = append(keys, k)
				}
				groups[k] = append(groups[k], ti)
			}
			nw := x.Cfg.Workers
			if nw <= 0 {
				nw = runtime.NumCPU()
			}
			if nw > len(keys) {
				nw = len(keys)
			}
			jobs := make(chan ogKey, len(keys))
			for _, o := range keys {
				jobs <- o
			}
			close(jobs)
			errs := make(chan error, nw)
			var wg sync.WaitGroup
			for w := 0; w < nw; w++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					// Experiment diagnostic: give each worker its own encoder.
					workerEncoder := ckks.NewEncoder(params)
					pt := ringQP.NewPoly()
					for o := range jobs {
						a := acc[o]
						for _, ti := range groups[o] {
							t := terms[ti]
							if err := embedQATTerm(workerEncoder, x.Params, t, ptMeta, pt); err != nil {
								errs <- fmt.Errorf("%s: Embed: %w", name, err)
								return
							}
							r := ((t.R % slots) + slots) % slots
							if r == 0 {
								ringQ.MulCoeffsMontgomeryThenAdd(pt.Q, ctP0, a.c0.Q)
								ringQ.MulCoeffsMontgomeryThenAdd(pt.Q, ctP1, a.c1.Q)
							} else {
								ringQP.MulCoeffsMontgomeryThenAdd(pt, rot[r].Value[0], a.c0)
								ringQP.MulCoeffsMontgomeryThenAdd(pt, rot[r].Value[1], a.c1)
							}
						}
					}
				}()
			}
			wg.Wait()
			close(errs)
			for err := range errs {
				if err != nil {
					return nil, err
				}
			}
			rot = nil
		}
	}

	// ---- giant:每個 (out, g≠0) 的 acc 做一次 ModDown + key-switch + 旋轉,併進 out 的總累加器 ----
	final := make([]*accQP, nOut)
	for o := range final {
		final[o] = &accQP{ringQP.NewPoly(), ringQP.NewPoly()}
	}
	gSteps := make([]int, 0, len(giantSet))
	for g := range giantSet {
		gSteps = append(gSteps, g)
	}
	sortInts(gSteps)
	nGiant := 0
	rot0, rot1 := ringQP.NewPoly(), ringQP.NewPoly()
	ksOut := &rlwe.Element[ringqp.Poly]{}
	ksOut.Value = []ringqp.Poly{ringQP.NewPoly(), ringQP.NewPoly()}
	ksOut.MetaData = &rlwe.MetaData{}
	ksOut.IsNTT = true
	for _, k := range ogList {
		if k.g == 0 {
			ringQP.Add(final[k.o].c0, acc[k].c0, final[k.o].c0)
			ringQP.Add(final[k.o].c1, acc[k].c1, final[k.o].c1)
			delete(acc, k)
		}
	}
	for i := 0; i < len(gSteps); i += chunk {
		j := i + chunk
		if j > len(gSteps) {
			j = len(gSteps)
		}
		x.SetSteps(fmt.Sprintf("%s giants %d-%d/%d", name, i+1, j, len(gSteps)), levelQ, gSteps[i:j])
		eval = x.Eval
		in := map[int]bool{}
		for _, g := range gSteps[i:j] {
			in[g] = true
		}
		for _, k := range ogList {
			if k.g == 0 || !in[k.g] {
				continue
			}
			a := acc[k]
			eval.ModDownQPtoQNTT(levelQ, levelP, a.c1.Q, a.c1.P, a.c1.Q)
			galEl := params.GaloisElement(k.g)
			evk, err := eval.CheckAndGetGaloisKey(galEl)
			if err != nil {
				return nil, fmt.Errorf("%s: giant %d: %w", name, k.g, err)
			}
			if err := eval.GadgetProductLazy(levelQ, a.c1.Q, &evk.GadgetCiphertext, ksOut); err != nil {
				return nil, fmt.Errorf("%s: GadgetProductLazy(giant %d): %w", name, k.g, err)
			}
			ringQP.Add(ksOut.Value[0], a.c0, ksOut.Value[0])
			ai := eval.AutomorphismIndex(galEl)
			ringQP.AutomorphismNTTWithIndex(ksOut.Value[0], ai, rot0)
			ringQP.AutomorphismNTTWithIndex(ksOut.Value[1], ai, rot1)
			ringQP.Add(final[k.o].c0, rot0, final[k.o].c0)
			ringQP.Add(final[k.o].c1, rot1, final[k.o].c1)
			delete(acc, k)
			nGiant++
		}
	}

	outs := make([]*rlwe.Ciphertext, nOut)
	for o := range outs {
		ct := ckks.NewCiphertext(params, 1, levelQ)
		*ct.MetaData = *srcs[0].MetaData
		ct.Scale = srcs[0].Scale.Mul(ptScale)
		eval.ModDownQPtoQNTT(levelQ, levelP, final[o].c0.Q, final[o].c0.P, ct.Value[0])
		eval.ModDownQPtoQNTT(levelQ, levelP, final[o].c1.Q, final[o].c1.P, ct.Value[1])
		if !x.Cfg.DeferRescale {
			if err := eval.Rescale(ct, ct); err != nil {
				return nil, fmt.Errorf("%s: Rescale out %d: %w", name, o, err)
			}
			if r := ct.Scale.Div(target).Float64(); math.Abs(r-1) > 1e-9 {
				return nil, fmt.Errorf("%s: Rescale 後 scale/Δ = %.12f", name, r)
			}
			ct.Scale = target
		}
		outs[o] = ct
	}
	fmt.Printf("  [%s] done: terms=%d rot baby=%d giant=%d  L%d→L%d  %v  heap=%.0fMB\n",
		name, len(terms), nRot, nGiant, levelQ, outs[0].Level(), time.Since(t0).Round(time.Millisecond), MemMB())
	return outs, nil
}

// SimMaskedRot — ExecMaskedRot 的明文版(含 giant)。
func SimMaskedRot(in [][]float64, nOut int, terms []mrTerm, slots int) [][]float64 {
	type ogKey struct{ o, g int }
	inner := map[ogKey][]float64{}
	for _, t := range terms {
		k := ogKey{t.Out, ((t.G % slots) + slots) % slots}
		if inner[k] == nil {
			inner[k] = make([]float64, slots)
		}
		rv := rollLeft(in[t.Src], t.R)
		a := inner[k]
		m := t.mask()
		for i := range rv {
			a[i] += rv[i] * m[i]
		}
	}
	out := make([][]float64, nOut)
	for o := range out {
		out[o] = make([]float64, slots)
	}
	for k, a := range inner {
		rv := rollLeft(a, k.g)
		for i := range rv {
			out[k.o][i] += rv[i]
		}
	}
	return out
}

// rollLeft — out[i] = v[(i + r) mod n](= np.roll(v, −r) = CKKS 向左旋 r)
func rollLeft(v []float64, r int) []float64 {
	n := len(v)
	r = ((r % n) + n) % n
	out := make([]float64, n)
	copy(out, v[r:])
	copy(out[n-r:], v[:r])
	return out
}

func sortInts(a []int) {
	for i := 1; i < len(a); i++ {
		for j := i; j > 0 && a[j] < a[j-1]; j-- {
			a[j], a[j-1] = a[j-1], a[j]
		}
	}
}
