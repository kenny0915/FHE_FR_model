// bts.go — Bootstrapping 的「一站式」封裝:設定、一次性準備、重複呼叫
//
// 【用法】(main.go 只需要這幾行)
//
//	cfgB := BTSConfig{ ... }                   // 設定值寫在 main.go(見 main 的範例)
//	params, err := cfgB.GenParams()            // 由 q-limb 設定生出 ckks.Parameters
//	bts, err := NewBTS(cfgB, params, sk)       // 一次性準備:keys、S2C/C2S 預計算、多項式
//	out, err := bts.Bootstrap(ct)              // 之後重複用:ct in → ct out
//
// 【Bootstrap 做什麼】(slim / RBOOT-BootNet 順序,單一 real ct)
//
//	MyS2C → MyScaleDown → MyModUp → MyC2S(只取 real)→ MyEvalSine → [模式] → Relabel
//
//	模式(BTSConfig.Mode):
//	  BTSModeReLU     : P_sin ∥ 倍角→P_cos(BootNet Table 11)→ 輸出 = ReLU(v),~2^-8
//	  BTSModeIdentity : P_sin(Table 11)→ 輸出 = v,~2^-14
//	  BTSModePlain    : 無 arcsin(sine 線性近似)→ 輸出 = v,精度由噪聲/線性化決定
//
// 【一次性準備的內容】(NewBTS;全部只依賴 params + sk)
//  1. relin key(EvalMod 的 ct×ct 用)
//  2. 封裝 keys dense↔sparse(ModUp 用,h̃ = EphemeralH)
//  3. S2C 預計算(對角線 bignum + Embed)+ 旋轉金鑰 evaluator
//  4. C2S 預計算(startLevel = MaxLevel,ModUp 之後的固定值)+ 旋轉+共軛金鑰 evaluator
//  5. Mod1(sine)evaluator + ReLU/arcsin 多項式(κ 摺入)
//
// 【κ(range pre-scale)】BootNet §5.1:κ 摺進 S2C 矩陣(免費),讓 |v|≤1 的
// 小數訊息在 EvalMod 內撐滿 P_sin 的 fit 域 ε = κ·v/2^(EvalModq−Δ)/qDiff ≤ 0.2;
// 復原 1/κ 摺進下游多項式(ReLU 正齊次)。Plain 模式 κ 只用來平衡噪聲/線性化。
package main

import (
	"fmt"
	"math"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// BTSVerbose:false 時 MyEvalSine / ReLU / ArcSin 不印參數與多項式
// (NewBTS 會在準備階段完整印一次,之後自動關閉,重複 Bootstrap 保持安靜)。
var BTSVerbose = true

// BTSMode Bootstrap 輸出語意。
type BTSMode int

const (
	BTSModeReLU     BTSMode = iota // ReLU 融合(BootNet):out = ReLU(v)
	BTSModeIdentity                // 單純 arcsin(P_sin):out = v
	BTSModePlain                   // 無 arcsin(線性近似):out = v
)

// BTSConfig — 所有 bootstrap 設定(q-limb 階梯 + 各 stage 的結構參數)。
type BTSConfig struct {
	// ---- q-limb 階梯 ----
	LogN            int
	LogDefaultScale int   // Δ
	Q0Log           int   // base prime(ScaleDown/ModUp 的 q0)
	S2CLogQ         int   // StC prime 位寬(×3)
	EvalModLogQ     int   // EvalMod prime 位寬
	EvalModLimbs    int   // EvalMod prime 顆數(ReLU 13 = sine 8 + ReLU 5;Identity 12;Plain 8)
	SlotLogQ        int   // slot-domain(compute window)prime 位寬
	SlotLimbs       int   // slot-domain prime 顆數 = compute window W(0 視為 1;IResNet50 = 15)
	C2SLogQ         int   // CtS prime 位寬(×3)
	LogP            []int // key-switch 輔助 primes
	H               int   // 主鑰匙 Hamming weight
	EphemeralH      int   // ModUp 封裝臨時鑰匙 h̃(0 = 不封裝)
	LogMessageRatio int   // ScaleDown 簿記比(q0 位寬 − Δ 常見)

	// ---- S2C / C2S 因子化 ----
	S2CKs, S2CN1s []int
	C2SKs, C2SN1s []int
	C2SIntervalK  float64 // SlimC2SScaling 的 K(= Mod1 的 K)

	// ---- Mod1(sine)----
	Mod1Type    MyMod1Type
	Mod1Degree  int
	DoubleAngle int
	K           int

	// ---- 模式 ----
	Mode BTSMode
}

// GenParams 由階梯設定生出 ckks.Parameters。
func (c BTSConfig) GenParams() (ckks.Parameters, error) {
	LogQ := []int{c.Q0Log}
	for i := 0; i < len(c.S2CKs); i++ {
		LogQ = append(LogQ, c.S2CLogQ)
	}
	slotLimbs := c.SlotLimbs
	if slotLimbs <= 0 {
		slotLimbs = 1
	}
	for i := 0; i < slotLimbs; i++ {
		LogQ = append(LogQ, c.SlotLogQ)
	}
	for i := 0; i < c.EvalModLimbs; i++ {
		LogQ = append(LogQ, c.EvalModLogQ)
	}
	for i := 0; i < len(c.C2SKs); i++ {
		LogQ = append(LogQ, c.C2SLogQ)
	}
	return ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN:            c.LogN,
		LogQ:            LogQ,
		LogP:            c.LogP,
		LogDefaultScale: c.LogDefaultScale,
		Xs:              ring.Ternary{H: c.H},
	})
}

// S2CStartLevel:進 Bootstrap 前密文應在的 level(S2C 吃掉 idx1..len(S2CKs))。
func (c BTSConfig) S2CStartLevel() int { return len(c.S2CKs) }

// OutputLevel:Bootstrap 輸出 level = S2CStartLevel + SlotLimbs(= 應用層新鮮密文
// 該加密的 level,「window 頂」)。⚠ 只對 Plain 模式的階梯成立(EvalModLimbs 全部
// 在 EvalMod 吃掉);ReLU/Identity 的多項式層數也算在 EvalModLimbs 裡,同樣適用。
func (c BTSConfig) OutputLevel() int {
	s := c.SlotLimbs
	if s <= 0 {
		s = 1
	}
	return len(c.S2CKs) + s
}

// BTS — 一次性準備好的 bootstrapper,Bootstrap 可重複呼叫。
type BTS struct {
	Params ckks.Parameters
	Cfg    BTSConfig
	Kappa  float64 // range pre-scale(已摺進 S2C 矩陣與下游多項式)

	preS2C  *S2CPrecomp
	evalS2C *ckks.Evaluator
	boot    *MyBootHelper
	preC2S  *S2CPrecomp
	evalC2S *ckks.Evaluator
	mod1    *MyMod1Evaluator

	sinPoly, cosPoly []*bignum.Complex // 模式決定用哪些(Plain 兩者皆 nil)
}

// NewBTS — 一次性準備(keys、預計算、多項式)。之後 Bootstrap() 重複使用。
func NewBTS(cfg BTSConfig, params ckks.Parameters, sk *rlwe.SecretKey) (*BTS, error) {

	encoder := ckks.NewEncoder(params)
	kgen := rlwe.NewKeyGenerator(params)

	// ---- κ 與 relabel(照模式)----
	q0f := float64(params.Q()[0])
	qDiff := q0f / math.Exp2(math.Round(math.Log2(q0f)))
	gap := cfg.EvalModLogQ - cfg.LogDefaultScale // ε = κ·v/2^gap/qDiff

	var kappa float64
	outputLogScale := 0 // 0 → DefaultScale(relabel ×2^gap)
	switch cfg.Mode {
	case BTSModePlain:
		// 無 arcsin:ε 要小(線性化),κ 只拿來平衡噪聲放大,復原走 relabel。
		lk := gap - 12 // 目標 ε ≈ 2^-12
		if lk < 0 {
			lk = 0
		}
		kappa = math.Exp2(float64(lk))
		outputLogScale = cfg.LogDefaultScale + lk
	default:
		// ReLU / Identity:撐滿 P_sin 的 fit 域 ε ≤ 0.2,復原 1/κ 摺進多項式。
		kappa = 0.2 * math.Exp2(float64(gap)) * qDiff
	}

	b := &BTS{Params: params, Cfg: cfg, Kappa: kappa}

	// ---- 1+2. relin key + 封裝 keys ----
	rlk := kgen.GenRelinearizationKeyNew(sk)
	memEvk := rlwe.NewMemEvaluationKeySet(rlk)
	dtS, stD := GenMyEncapsulationKeys(params, sk, cfg.EphemeralH)

	// ---- 3. S2C 預計算 + 旋轉金鑰(κ 摺進矩陣)----
	s2cCfg := S2CConfig{Ks: cfg.S2CKs, N1s: cfg.S2CN1s,
		Scaling: kappa * params.DefaultScale().Float64() /
			(math.Exp2(float64(cfg.EvalModLogQ)) / math.Exp2(float64(cfg.LogMessageRatio)))}
	preS2C, err := PrepareS2C(params, encoder, s2cCfg, cfg.S2CStartLevel())
	if err != nil {
		return nil, fmt.Errorf("NewBTS: PrepareS2C: %w", err)
	}
	b.preS2C = preS2C
	b.evalS2C = NewS2CEvaluatorDH(params, sk, preS2C, nil)

	// ---- ScaleDown/ModUp helper(用帶 relin key 的 evaluator,EvalMod 共用)----
	ckksEval := ckks.NewEvaluator(params, memEvk)
	b.boot = NewMyBootHelper(params, ckksEval, MyBootConfig{
		LogMessageRatio: cfg.LogMessageRatio,
		Mod1LogScale:    cfg.EvalModLogQ,
		LogSlots:        params.LogMaxSlots(),
	}, dtS, stD)

	// ---- 4. C2S 預計算 + 旋轉/共軛金鑰(startLevel = ModUp 後 = MaxLevel,固定)----
	c2sCfg := C2SConfig{Ks: cfg.C2SKs, N1s: cfg.C2SN1s,
		Scaling: SlimC2SScaling(params, cfg.C2SIntervalK, cfg.EvalModLogQ)}
	preC2S, err := PrepareC2S(params, encoder, c2sCfg, params.MaxLevel())
	if err != nil {
		return nil, fmt.Errorf("NewBTS: PrepareC2S: %w", err)
	}
	b.preC2S = preC2S
	b.evalC2S = NewC2SEvaluatorDH(params, sk, preC2S, nil)

	// ---- 5. Mod1(sine)evaluator + 下游多項式 ----
	cfgM := MyMod1Config{
		LevelQ:          params.MaxLevel() - len(cfg.C2SKs), // C2S 之後的 level
		LogScale:        cfg.EvalModLogQ,
		Mod1Type:        cfg.Mod1Type,
		Mod1Degree:      cfg.Mod1Degree,
		DoubleAngle:     cfg.DoubleAngle,
		K:               cfg.K,
		LogMessageRatio: cfg.LogMessageRatio,
		PureSin:         cfg.Mode != BTSModePlain,
		OutputLogScale:  outputLogScale,
		EvalMethod:      MyMethodPS,
	}
	b.mod1 = NewMyMod1Evaluator(params, ckksEval, cfgM)

	switch cfg.Mode {
	case BTSModeReLU:
		b.sinPoly, b.cosPoly = NewMyBootNetReLUPolys(params, 1/kappa)
	case BTSModeIdentity:
		b.sinPoly, _ = NewMyBootNetReLUPolys(params, 2/kappa) // = (qDiff/κ)·P_sin
	}

	// 準備階段完整揭露一次參數與多項式,之後 Bootstrap 保持安靜。
	if BTSVerbose {
		fmt.Printf("===== NewBTS 準備完成 =====\n")
		fmt.Printf("  Mode=%v  κ=%.3f  gap=%d  qDiff=%.6f  LogQP=%.1f\n",
			cfg.Mode, kappa, gap, qDiff, params.LogQP())
		b.mod1.P.PrintParams(params)
		b.mod1.P.PrintPoly()
		BTSVerbose = false
	}

	return b, nil
}

// Bootstrap — ct in(slot 域、level = S2CStartLevel、scale = DefaultScale、
// 純實數訊息 |v| ≤ 1)→ ct out(slot 域、level = MaxLevel−3−EvalModLimbs)。
// 輸出語意依 Mode:ReLU(v) / v / v。可重複呼叫(所有準備都在 NewBTS)。
func (b *BTS) Bootstrap(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {

	// 1) SlotsToCoeffs
	ct, err := MyS2C_DHManual(b.Params, b.evalS2C, ctIn, b.preS2C)
	if err != nil {
		return nil, fmt.Errorf("Bootstrap: S2C: %w", err)
	}

	// 2) ScaleDown → 3) ModUp
	if ct, _, err = b.boot.MyScaleDown(ct); err != nil {
		return nil, fmt.Errorf("Bootstrap: ScaleDown: %w", err)
	}
	if ct, err = b.boot.MyModUp(ct); err != nil {
		return nil, fmt.Errorf("Bootstrap: ModUp: %w", err)
	}

	// 4) CoeffsToSlots(訊息純實數 → 只留 real,imag 只含環繞垃圾)
	ctReal, _, err := MyC2S_DHManual(b.Params, b.evalC2S, ct, b.preC2S)
	if err != nil {
		return nil, fmt.Errorf("Bootstrap: C2S: %w", err)
	}

	// 5) EvalSine(Step 1–4)
	ctSin, inScale, err := b.mod1.MyEvalSine(ctReal)
	if err != nil {
		return nil, fmt.Errorf("Bootstrap: EvalSine: %w", err)
	}

	// 6) 模式分支 → 7) Relabel
	out := ctSin
	switch b.Cfg.Mode {
	case BTSModeReLU:
		if out, err = b.mod1.MyEvalReLUFull(ctSin, b.sinPoly, b.cosPoly); err != nil {
			return nil, fmt.Errorf("Bootstrap: ReLU: %w", err)
		}
	case BTSModeIdentity:
		if out, err = b.mod1.MyEvalArcSinCheb(ctSin, b.sinPoly); err != nil {
			return nil, fmt.Errorf("Bootstrap: ArcSin: %w", err)
		}
	case BTSModePlain:
		// sine 的線性近似就是結果
	}

	return b.mod1.Step6_Relabel(out, inScale), nil
}
