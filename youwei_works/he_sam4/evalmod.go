// evalmod.go — 手動一步一步實作 EvalMod(homomorphic x mod 1),五步全實作
//
// 【原則】本檔完全不 import lattigo 的 circuits/*(mod1、polynomial、bootstrapping):
// 參數推導、係數產生(my_cosine.go)、PS 分解、power basis、baby/giant 迴圈全部自己寫,
// 只用 ckks.Evaluator 的基本運算(Mul/MulRelin/MulThenAdd/Add/Sub/Rescale/Relinearize)
// 與 bignum 數學工具。mod1 lib 只允許出現在 verify_evalmod.go 當對照組。
//
//	Step 1  對齊 level + scale 重標記(免費 ÷ MessageRatio)+ targetScale 帳本
//	Step 2  offset 平移(cos 相位對準 sin;sin 型近似跳過)
//	Step 3  多項式求值:先把 scaling^(1/2^r) 摺進係數,再用兩種方法之一:
//	          "PS"        Paterson–Stockmeyer + BSGS(lattigo 等價,深度 ⌈log2 d⌉,
//	                      同設定可打 diff = 0)
//	          "Chebyshev" 直接法:生成全部 T_i 再一次內積(深度 ⌈log2 d⌉+1,
//	                      多吃 1 層 → 與 lattigo 只能數值對齊,無法 bit 相等)
//	Step 4  double-angle ×r:y ← 2y² − A²(A 每輪自我平方,見 Sqrt2Pi 註解)
//	Step 5  ArcSine:已拆到 myarcsin.go(獨立 config + 獨立求值)
//	Step 6  scale 重標記回輸出 scale
//
// 【可調參數】至少涵蓋 mod1.ParametersLiteral 的全部欄位:
//
//	LevelQ, LogScale, Mod1Type(CosDiscrete/CosContinuous/SinContinuous),
//	Mod1Degree, DoubleAngle, K, LogMessageRatio, PureSin, Scaling
//
// 額外新增:EvalMethod("PS"/"Chebyshev")、OutputLogScale(0 → params.DefaultScale)。
//
// 【bit-exact 條件】(EvalMethod="PS"、設定與 lattigo 相同時)
//  1. 常數 bit 相等:my_cosine.go 逐行 port(256-bit 運算順序一致)+ 本檔的
//     sqrt2pi/偶次篩選/scaling 摺入順序一致 → VerifyMyMod1Params 全 0。
//  2. 同一份 key 物件:傳入用同一份 evk 建的 ckks.Evaluator(relin key 同物件)。
//  3. 捨入位置一致:PS 分解的 Level/Scale 規劃(sim 模擬)、power basis 的
//     rescale/relinearize 時機、baby/giant 的運算順序全部照 lattigo 的演算法。
//     → 整條 MyEvalMod 輸出 vs eval.EvalMod 輸出:密文係數 diff = 0。
//
// 【用法】(main.go;evk 是 GenEvaluationKeys 得到的那份)
//
//	cfgM := MyMod1Config{LevelQ: 12, LogScale: 60, Mod1Type: MyCosDiscrete,
//	    Mod1Degree: 30, DoubleAngle: 3, K: 16, LogMessageRatio: 10,
//	    EvalMethod: MyMethodPS}
//	myCkksEval := ckks.NewEvaluator(params, evk)
//	myMod1 := NewMyMod1Evaluator(params, myCkksEval, cfgM)
//	VerifyMyMod1Params(params, cfgM)          // 常數對照(mod1 lib 只在 verify 檔)
//	myOut, err := myMod1.MyEvalMod(myReal)    // 印參數+多項式,跑五步
//	latOut, _ := eval.EvalMod(realL)          // lattigo 對照
//	Compare(params, decryptor, myOut, latOut) // 目標:max |coef diff| = 0
package main

import (
	"fmt"
	"math"
	"math/big"
	"math/bits"
	"math/cmplx"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// ============================================================================
// 設定與參數推導(不經過 mod1 lib)
// ============================================================================

// MyMod1Type 近似函數類型(對應 mod1.Mod1Type 的三種)。
type MyMod1Type int

const (
	MyCosDiscrete   MyMod1Type = iota // Han–Ki 離散 cos(slim 預設;唯一考慮 strip 結構的)
	MyCosContinuous                   // 連續區間 Chebyshev 內插 cos(2πx)(適合 ratio 小)
	MySinContinuous                   // 連續區間 Chebyshev 內插 sin(2πx)(無相位平移、無 double-angle)
)

func (t MyMod1Type) String() string {
	return [...]string{"CosDiscrete", "CosContinuous", "SinContinuous"}[t]
}

// MyEvalMethod Step 3 的求值方法。
type MyEvalMethod string

const (
	MyMethodPS        MyEvalMethod = "PS"        // Paterson–Stockmeyer + BSGS(lattigo 等價,可 diff=0)
	MyMethodChebyshev MyEvalMethod = "Chebyshev" // 直接法:全冪 + 一次內積(深度 +1,數值對照用)
)

// MyMod1Config 使用者設定(覆蓋 mod1.ParametersLiteral 全部欄位 + 兩個新選項)。
type MyMod1Config struct {
	LevelQ          int        // EvalMod 起始 level(slim: 12)
	LogScale        int        // 內部工作 scale 的 log2(slim: 60)
	Mod1Type        MyMod1Type // 近似類型(slim: MyCosDiscrete)
	Mod1Degree      int        // 近似次數(slim: 30)
	DoubleAngle     int        // double-angle 輪數 r(slim: 3;SinContinuous 強制 0)
	K               int        // 近似區間 [-K,K](slim: 16)
	LogMessageRatio int        // log2(q0/|m|)(slim: 10)
	PureSin         bool       // true = 輸出「振幅 1 的 sin(2πu)」,qDiff·scaling/2π 的
	// 振幅修正交給下游多項式(arcsin 系,見 myarcsin.go)接手;
	// false = 傳統 EvalMod,修正摺進 cos 係數(sqrt2pi 種子)
	Scaling        float64      // 輸出額外縮放(0 視為 1)
	EvalMethod     MyEvalMethod // "PS"(預設)或 "Chebyshev"
	OutputLogScale int          // 輸出 scale 的 log2(0 → params.DefaultScale())
}

// MyMod1Params 推導出的所有常數 + 多項式。
type MyMod1Params struct {
	MyMod1Config

	ScFac   float64    // 2^DoubleAngle
	QDiff   float64    // q0 / 2^round(log2 q0)
	Sqrt2Pi float64    // ((1/2π)·qDiff·scaling)^(1/scFac)
	A, B    *big.Float // 多項式定義域 [A,B] = [-K/scFac, K/scFac]
	Depth   int        // PS 求值深度 = ceil(log2(Mod1Degree))
	LCPR    int        // params.LevelsConsumedPerRescaling()

	// Mod1 多項式(Chebyshev 基底,變數 u = x/(K/scFac);cos 型只留偶次項,
	// 係數已摺入 sqrt2pi;nil = 該次項為 0)
	Coeffs []*bignum.Complex
	IsEven bool
	IsOdd  bool
}

// NewMyMod1Params 推導所有常數並產生多項式。
// 逐條對照 mod1_parameters.go 的 NewParametersFromLiteral,但全部自己算。
func NewMyMod1Params(params ckks.Parameters, cfg MyMod1Config) MyMod1Params {

	if cfg.EvalMethod == "" {
		cfg.EvalMethod = MyMethodPS
	}

	scaling := cfg.Scaling
	if scaling == 0 {
		scaling = 1
	}

	// sin 型不做 double-angle(角度不用縮)
	doubleAngle := cfg.DoubleAngle
	if cfg.Mod1Type == MySinContinuous {
		doubleAngle = 0
	}
	cfg.DoubleAngle = doubleAngle

	scFac := math.Exp2(float64(doubleAngle))

	// q0 非 2 的冪:relabel 只能除 2 的冪,差的比值摺進係數
	q0 := float64(params.Q()[0])
	qDiff := q0 / math.Exp2(math.Round(math.Log2(q0)))

	Kshrunk := float64(cfg.K) / scFac

	p := MyMod1Params{
		MyMod1Config: cfg,
		ScFac:        scFac,
		QDiff:        qDiff,
		A:            new(big.Float).SetFloat64(-Kshrunk),
		B:            new(big.Float).SetFloat64(Kshrunk),
		Depth:        int(math.Ceil(math.Log2(float64(cfg.Mod1Degree)))),
		LCPR:         params.LevelsConsumedPerRescaling(),
	}

	// ---- PureSin 模式 ----
	// 下游有 arcsin 系多項式接手時,qDiff·scaling/2π 不摺進 cos,
	// sqrt2pi = 1 → Step 4 結束輸出振幅 1 的 sin(2πu)。
	// (arcsin 的 config/係數/求值全在 myarcsin.go,這裡完全不知道它的存在。)
	if cfg.PureSin {

		p.Sqrt2Pi = 1.0

	} else {
		// 振幅種子:double-angle 每輪把振幅平方,r 輪後要恰為 (1/2π)·qDiff·scaling
		p.Sqrt2Pi = math.Pow(0.15915494309189535*qDiff*scaling, 1.0/scFac)
	}

	// ---- Mod1 多項式 ----
	switch cfg.Mod1Type {

	case MyCosDiscrete:
		// Han–Ki 產生器(my_cosine.go),回傳 []*big.Float(256-bit)
		raw := MyApproximateCos(cfg.K, cfg.Mod1Degree, float64(uint(1<<cfg.LogMessageRatio)), doubleAngle)
		// 轉 Complex(虛部 = 零值 big.Float,對照 bignum.NewPolynomial 的 []*big.Float 分支)
		p.Coeffs = make([]*bignum.Complex, len(raw))
		for i, c := range raw {
			p.Coeffs[i] = &bignum.Complex{new(big.Float).Set(c), new(big.Float)}
		}
		p.IsEven, p.IsOdd = true, false
		for i := range p.Coeffs {
			if i&1 == 1 { // cos 是偶函數:只留偶次項
				p.Coeffs[i] = nil
			}
		}

	case MyCosContinuous:
		pol := bignum.ChebyshevApproximation(myCos2Pi, bignum.Interval{
			Nodes: cfg.Mod1Degree,
			A:     *new(big.Float).SetPrec(myCosEncodingPrecision).SetFloat64(-Kshrunk),
			B:     *new(big.Float).SetPrec(myCosEncodingPrecision).SetFloat64(Kshrunk),
		})
		p.Coeffs = pol.Coeffs
		p.IsEven, p.IsOdd = true, false
		for i := range p.Coeffs {
			if i&1 == 1 {
				p.Coeffs[i] = nil
			}
		}

	case MySinContinuous:
		pol := bignum.ChebyshevApproximation(mySin2Pi, bignum.Interval{
			Nodes: cfg.Mod1Degree,
			A:     *new(big.Float).SetPrec(myCosEncodingPrecision).SetFloat64(-Kshrunk),
			B:     *new(big.Float).SetPrec(myCosEncodingPrecision).SetFloat64(Kshrunk),
		})
		p.Coeffs = pol.Coeffs
		p.IsEven, p.IsOdd = false, true
		for i := range p.Coeffs {
			if i&1 == 0 { // sin 是奇函數:只留奇次項
				p.Coeffs[i] = nil
			}
		}

	default:
		panic("invalid Mod1Type")
	}

	// sqrt2pi 摺進係數(與 lattigo 相同:SetFloat64 的 53-bit 常數逐項乘)
	sqrt2piBig := new(big.Float).SetFloat64(p.Sqrt2Pi)
	for i := range p.Coeffs {
		if p.Coeffs[i] != nil {
			p.Coeffs[i][0].Mul(p.Coeffs[i][0], sqrt2piBig)
			p.Coeffs[i][1].Mul(p.Coeffs[i][1], sqrt2piBig)
		}
	}

	return p
}

func mySin2Pi(x *big.Float) (y *big.Float) {
	y = new(big.Float).Set(x)
	y.Mul(y, new(big.Float).SetFloat64(2))
	y.Mul(y, bignum.Pi(x.Prec()))
	return bignum.Sin(y)
}

func myCos2Pi(x *big.Float) (y *big.Float) {
	y = new(big.Float).Set(x)
	y.Mul(y, new(big.Float).SetFloat64(2))
	y.Mul(y, bignum.Pi(x.Prec()))
	return bignum.Cos(y)
}

// ScalingFactorScale 內部工作 scale。
func (p MyMod1Params) ScalingFactorScale() rlwe.Scale {
	return rlwe.NewScale(math.Exp2(float64(p.LogScale)))
}

// MessageRatio = 2^LogMessageRatio。
func (p MyMod1Params) MessageRatio() float64 {
	return float64(uint(1 << p.LogMessageRatio))
}

// EffDepth Step 3 實際消耗的層數(直接法多 1 層)。
func (p MyMod1Params) EffDepth() int {
	if p.EvalMethod == MyMethodChebyshev {
		return p.Depth + 1
	}
	return p.Depth
}

// Offset Step 2 的相位平移常數 −0.5/((B−A)·scFac)。推導見前版註解。
func (p MyMod1Params) Offset() *big.Float {
	offset := new(big.Float).Sub(p.B, p.A)
	offset.Mul(offset, new(big.Float).SetFloat64(p.ScFac))
	offset.Quo(new(big.Float).SetFloat64(-0.5), offset)
	return offset
}

// PrintParams 列印當前所有設定與推導常數。
func (p MyMod1Params) PrintParams(params ckks.Parameters) {
	fmt.Println("===== MyEvalMod 參數設定 =====")
	fmt.Printf("  LevelQ=%d  LogScale=%d  Mod1Type=%v  Mod1Degree=%d\n",
		p.LevelQ, p.LogScale, p.Mod1Type, p.Mod1Degree)
	fmt.Printf("  DoubleAngle=%d  K=%d  LogMessageRatio=%d  PureSin=%v  Scaling=%v\n",
		p.DoubleAngle, p.K, p.LogMessageRatio, p.PureSin, p.MyMod1Config.Scaling)
	fmt.Printf("  EvalMethod=%s(深度 %d)  OutputLogScale=%d\n",
		p.EvalMethod, p.EffDepth(), p.OutputLogScale)
	fmt.Printf("  推導:qDiff=%.15f  sqrt2pi=%.15f  [A,B]=[%v,%v]\n", p.QDiff, p.Sqrt2Pi, p.A, p.B)
	off, _ := p.Offset().Float64()
	fmt.Printf("        offset=%.10f  MessageRatio=2^%d  q0=%d\n", off, p.LogMessageRatio, params.Q()[0])
	fmt.Printf("  Level 消耗:poly %d + double-angle %d = %d(%d → %d)\n",
		p.EffDepth(), p.DoubleAngle, p.EffDepth()+p.DoubleAngle,
		p.LevelQ, p.LevelQ-p.EffDepth()-p.DoubleAngle)
	fmt.Println("==============================")
}

// PrintPoly 列印多項式(基底、奇偶、區間、逐項係數)。
func (p MyMod1Params) PrintPoly() {
	fmt.Printf("===== Mod1 多項式(Chebyshev 基底,u = x/(K/2^r),deg=%d,even=%v odd=%v)=====\n",
		len(p.Coeffs)-1, p.IsEven, p.IsOdd)
	fmt.Printf("  區間 [A,B]=[%v,%v](係數已摺入 sqrt2pi=%.15f)\n", p.A, p.B, p.Sqrt2Pi)
	for k, c := range p.Coeffs {
		if c == nil {
			continue
		}
		re, _ := c[0].Float64()
		fmt.Printf("  c[%2d] = %+.17e   (~2^%6.1f)\n", k, re, math.Log2(math.Abs(re)+1e-300))
	}
	fmt.Println("=====================================================================")
}

// ============================================================================
// Evaluator
// ============================================================================

type MyMod1Evaluator struct {
	params ckks.Parameters
	eval   *ckks.Evaluator
	P      MyMod1Params
}

func NewMyMod1Evaluator(params ckks.Parameters, eval *ckks.Evaluator, cfg MyMod1Config) *MyMod1Evaluator {
	return &MyMod1Evaluator{params: params, eval: eval, P: NewMyMod1Params(params, cfg)}
}

// ============================================================================
// Step 1:對齊 level + scale 重標記 + targetScale 帳本(說明見前版)
// ============================================================================
func (e *MyMod1Evaluator) Step1_Relabel(ctIn *rlwe.Ciphertext) (res *rlwe.Ciphertext, targetScale rlwe.Scale, err error) {

	p := e.P

	if ctIn.Level() < p.LevelQ {
		return nil, rlwe.Scale{}, fmt.Errorf("Step1: ct.Level()=%d < LevelQ=%d", ctIn.Level(), p.LevelQ)
	}

	res = ctIn.CopyNew()

	if res.Level() > p.LevelQ {
		e.eval.DropLevel(res, res.Level()-p.LevelQ)
	}

	// (a) relabel:免費 ÷ 2^LogMessageRatio
	res.Scale = p.ScalingFactorScale()

	// (b) targetScale 倒推:double-angle 每輪 s→s²/q,倒推 Chebyshev 出口 scale
	Qi := e.params.Q()
	targetScale = res.Scale
	for i := 0; i < p.DoubleAngle; i++ {
		targetScale = targetScale.Mul(rlwe.NewScale(Qi[res.Level()-p.EffDepth()-p.DoubleAngle+i+1]))
		targetScale.Value.Sqrt(&targetScale.Value)
	}

	return res, targetScale, nil
}

// ============================================================================
// Step 2:offset 平移(cos 型才需要;in-place)
// ============================================================================
func (e *MyMod1Evaluator) Step2_Offset(ct *rlwe.Ciphertext) error {
	if e.P.Mod1Type == MyCosDiscrete || e.P.Mod1Type == MyCosContinuous {
		if err := e.eval.Add(ct, e.P.Offset(), ct); err != nil {
			return fmt.Errorf("Step2: %w", err)
		}
	}
	return nil
}

// ============================================================================
// Step 3:多項式求值
//
// 3a. 係數縮放(對照 mod1_evaluator.go L71-94):EvaluateAndScaleNew 允許輸出
//     免費乘一個常數 scaling;無 ArcSine 時把 scaling^(1/scFac) 摺進每個係數
//     (scaling=1 時乘 1,結果 bit 不變,但流程保持一致)。
// 3b. 求值:PS(lattigo 等價)或 Chebyshev 直接法。
// ============================================================================

// step3ScaledCoeffs 回傳摺入 scaling^(1/scFac) 的係數副本與更新後的 sqrt2pi。
func (e *MyMod1Evaluator) step3ScaledCoeffs() (coeffs []*bignum.Complex, sqrt2pi complex128) {

	p := e.P

	scaling := p.MyMod1Config.Scaling
	if scaling == 0 {
		scaling = 1
	}

	sqrt2pi = complex(p.Sqrt2Pi, 0)

	if !p.PureSin { // 傳統模式才把 scaling^(1/scFac) 摺進係數(對照 L74-93)

		s := cmplx.Pow(complex(scaling, 0), complex(1/p.ScFac, 0))

		mul := bignum.NewComplexMultiplier().Mul

		scalingPowBig := bignum.NewComplex().SetComplex128(s)

		coeffs = make([]*bignum.Complex, len(p.Coeffs))
		for i := range p.Coeffs {
			if p.Coeffs[i] != nil {
				coeffs[i] = p.Coeffs[i].Clone()
				mul(coeffs[i], scalingPowBig, coeffs[i])
			}
		}

		sqrt2pi *= s

	} else {
		coeffs = p.Coeffs
	}

	return coeffs, sqrt2pi
}

// Step3_EvaluatePoly 求值入口:依 EvalMethod 分派。
func (e *MyMod1Evaluator) Step3_EvaluatePoly(ct *rlwe.Ciphertext, coeffs []*bignum.Complex, targetScale rlwe.Scale) (*rlwe.Ciphertext, error) {

	pol := myPoly{
		Coeffs:    coeffs,
		Chebyshev: true,
		IsEven:    e.P.IsEven,
		IsOdd:     e.P.IsOdd,
		MaxDeg:    len(coeffs) - 1,
		Lead:      true,
	}

	switch e.P.EvalMethod {
	case MyMethodChebyshev:
		return e.myEvalPolyDirect(ct, pol, targetScale)
	default:
		return e.myEvalPolyPS(ct, pol, targetScale)
	}
}

// ============================================================================
// Step 4:double-angle ×r(對照 mod1_evaluator.go L101-119)
//
//	y = A·cos(θ) → 2y² − A² = A²·cos(2θ):每輪 1 次 ct-ct 乘法 + 1 次 rescale,
//	sqrt2pi 追蹤當前振幅 A(每輪自我平方),減掉的常數是 A²。
//
// ============================================================================
func (e *MyMod1Evaluator) Step4_DoubleAngle(res *rlwe.Ciphertext, sqrt2pi complex128) error {

	for i := 0; i < e.P.DoubleAngle; i++ {

		sqrt2pi *= sqrt2pi

		if err := e.eval.MulRelin(res, res, res); err != nil {
			return fmt.Errorf("Step4: %w", err)
		}
		if err := e.eval.Add(res, res, res); err != nil {
			return fmt.Errorf("Step4: %w", err)
		}
		if err := e.eval.Add(res, -sqrt2pi, res); err != nil {
			return fmt.Errorf("Step4: %w", err)
		}
		if err := e.eval.Rescale(res, res); err != nil {
			return fmt.Errorf("Step4: %w", err)
		}
	}
	return nil
}

// ============================================================================
// Step 6:輸出 scale 重標記(relabel,免費動作)
//
// ArcSine 已拆到 myarcsin.go 的 MyEvalArcSin(獨立的 Step 5)。
// 這裡只做 relabel:mod1 lib 把 scale 標回輸入 scale,bootstrapping 包裝再標成
// DefaultScale;這裡直接標成 OutputLogScale(0 → DefaultScale),都是免費動作。
// ============================================================================
func (e *MyMod1Evaluator) Step6_Relabel(res *rlwe.Ciphertext, inputScale rlwe.Scale) *rlwe.Ciphertext {

	p := e.P

	res.Scale = inputScale
	if p.OutputLogScale > 0 {
		res.Scale = rlwe.NewScale(math.Exp2(float64(p.OutputLogScale)))
	} else {
		res.Scale = e.params.DefaultScale()
	}

	return res
}

// ============================================================================
// 完整驅動
//
//	MyEvalSine : Step 1–4(relabel → offset → PS/直接求值 → double-angle)。
//	             啟用 ArcSine(sqrt2pi=1)時輸出「振幅 1 的 sin(2πu)」——
//	             這也是之後 cos 分支(再多一輪 DA → −cos(4πx))的共同母體,
//	             所以獨立成一個函數。
//	MyEvalArcSin(myarcsin.go): 獨立的 Step 5。
//	Step6_Relabel : 輸出 scale 重標記。
//	MyEvalMod  : 薄包裝 = MyEvalSine → MyEvalArcSin → Step6_Relabel,
//	             與拆分前逐 bit 相同(對照組 CompareEvalMod 用)。
//
// ============================================================================
func (e *MyMod1Evaluator) MyEvalSine(ctIn *rlwe.Ciphertext) (res *rlwe.Ciphertext, inputScale rlwe.Scale, err error) {

	p := e.P

	// 求值前明文揭露所有設定(BTSVerbose=false 時安靜,NewBTS 已在準備時印過)
	if BTSVerbose {
		p.PrintParams(e.params)
		p.PrintPoly()
		fmt.Println("===== MyEvalSine 執行(Step 1–4)=====")
		fmt.Printf("輸入   : level=%d  scale=2^%.4f\n", ctIn.Level(), math.Log2(ctIn.Scale.Float64()))
	}
	inputScale = ctIn.Scale

	var targetScale rlwe.Scale
	if res, targetScale, err = e.Step1_Relabel(ctIn); err != nil {
		return nil, inputScale, err
	}
	if BTSVerbose {
		fmt.Printf("Step 1 : level=%d  scale=2^%.4f  targetScale=2^%.6f\n",
			res.Level(), math.Log2(res.Scale.Float64()), math.Log2(targetScale.Float64()))
	}

	if err = e.Step2_Offset(res); err != nil {
		return nil, inputScale, err
	}

	coeffs, sqrt2pi := e.step3ScaledCoeffs()
	if res, err = e.Step3_EvaluatePoly(res, coeffs, targetScale); err != nil {
		return nil, inputScale, err
	}
	if BTSVerbose {
		fmt.Printf("Step 3 : level=%d  scale=2^%.4f(%s,深度 %d)\n",
			res.Level(), math.Log2(res.Scale.Float64()), p.EvalMethod, p.EffDepth())
	}

	if err = e.Step4_DoubleAngle(res, sqrt2pi); err != nil {
		return nil, inputScale, err
	}

	return res, inputScale, nil
}

// MyEvalMod 薄包裝(傳統 EvalMod,無 arcsin):Sine → relabel。
// PureSin=true 時請不要用這個 —— 振幅修正沒人做,結果會差 qDiff/2π 倍;
// 該用下面的 MyEvalModArcSin,或自行組合 Sine → MyEvalArcSin → Step6_Relabel。
func (e *MyMod1Evaluator) MyEvalMod(ctIn *rlwe.Ciphertext) (res *rlwe.Ciphertext, err error) {

	var inputScale rlwe.Scale
	if res, inputScale, err = e.MyEvalSine(ctIn); err != nil {
		return nil, err
	}

	res = e.Step6_Relabel(res, inputScale)
	fmt.Printf("Step 6 : level=%d  scale=2^%.4f(relabel)\n",
		res.Level(), math.Log2(res.Scale.Float64()))
	fmt.Println("==========================")

	return res, nil
}

// MyEvalModArcSin 薄包裝(= lattigo Mod1InvDegree>0 的 EvalMod):
// Sine → ArcSine(外部給係數)→ relabel。對照組 CompareEvalMod 用。
func (e *MyMod1Evaluator) MyEvalModArcSin(ctIn *rlwe.Ciphertext, invCoeffs []*bignum.Complex) (res *rlwe.Ciphertext, err error) {

	var inputScale rlwe.Scale
	if res, inputScale, err = e.MyEvalSine(ctIn); err != nil {
		return nil, err
	}

	if res, err = e.MyEvalArcSin(res, invCoeffs); err != nil {
		return nil, err
	}
	fmt.Printf("Step 5 : level=%d  scale=2^%.4f(ArcSine deg=%d)\n",
		res.Level(), math.Log2(res.Scale.Float64()), len(invCoeffs)-1)

	res = e.Step6_Relabel(res, inputScale)
	fmt.Printf("Step 6 : level=%d  scale=2^%.4f(relabel)\n",
		res.Level(), math.Log2(res.Scale.Float64()))
	fmt.Println("==========================")

	return res, nil
}

// ============================================================================
// 自製多項式結構 + PS 分解(對照 circuits/common/polynomial,自己實作)
// ============================================================================

// myPoly 明文多項式 + BSGS 規劃 metadata。
type myPoly struct {
	Coeffs    []*bignum.Complex // nil = 0 係數
	Chebyshev bool              // true = Chebyshev 基底,false = Monomial
	IsEven    bool
	IsOdd     bool
	MaxDeg    int        // 分解前的最高次(規劃用)
	Lead      bool       // 是否含原多項式的最高次項
	Level     int        // sim 規劃填入:此子多項式求值時的目標 level
	Scale     rlwe.Scale // sim 規劃填入:此子多項式求值時的目標 scale
}

func (p myPoly) Degree() int { return len(p.Coeffs) - 1 }

// myOptimalSplit BSGS 最佳 baby 集大小(對照 bignum.OptimalSplit)。
func myOptimalSplit(logDegree int) (logSplit int) {
	logSplit = logDegree >> 1
	a := (1 << logSplit) + (1 << (logDegree - logSplit)) + logDegree - logSplit - 3
	b := (1 << (logSplit + 1)) + (1 << (logDegree - logSplit - 1)) + logDegree - logSplit - 4
	if a > b {
		logSplit++
	}
	return
}

// mySplitDegree n = a+b 的分割(對照 SplitDegree:2 的冪對半,否則最大化奇數項)。
func mySplitDegree(n int) (a, b int) {
	if n&(n-1) == 0 {
		a, b = n/2, n/2 // 深度最優
	} else {
		// [Lee et al. 2020]:最大化 Chebyshev 基底的奇數項
		k := bits.Len64(uint64(n-1)) - 1
		a = (1 << k) - 1
		b = n + 1 - (1 << k)
	}
	return
}

// myFactorize p = pq·X^n + pr(對照 bignum.Polynomial.Factorize;
// Chebyshev 基底時利用 2·T_i·T_n = T_{i+n} + T_{i−n} 做係數摺返)。
func (p myPoly) myFactorize(n int) (pq, pr myPoly) {

	if n < p.Degree()>>1 {
		panic("cannot myFactorize: n < p.Degree()/2")
	}

	pr = myPoly{}
	pr.Coeffs = make([]*bignum.Complex, n)
	for i := 0; i < n; i++ {
		if p.Coeffs[i] != nil {
			pr.Coeffs[i] = p.Coeffs[i].Clone()
		}
	}

	pq = myPoly{}
	pq.Coeffs = make([]*bignum.Complex, p.Degree()-n+1)
	if p.Coeffs[n] != nil {
		pq.Coeffs[0] = p.Coeffs[n].Clone()
	}

	odd := p.IsOdd
	even := p.IsEven

	if !p.Chebyshev {
		for i := n + 1; i < p.Degree()+1; i++ {
			if p.Coeffs[i] != nil && (!(even || odd) || (i&1 == 0 && even) || (i&1 == 1 && odd)) {
				pq.Coeffs[i-n] = p.Coeffs[i].Clone()
			}
		}
	} else {
		for i, j := n+1, 1; i < p.Degree()+1; i, j = i+1, j+1 {
			if p.Coeffs[i] != nil && (!(even || odd) || (i&1 == 0 && even) || (i&1 == 1 && odd)) {
				// pq 係數 ×2
				pq.Coeffs[i-n] = p.Coeffs[i].Clone()
				pq.Coeffs[i-n].Add(pq.Coeffs[i-n], pq.Coeffs[i-n])
				// pr 對應項 −c(T_{n−j} 的摺返)
				if pr.Coeffs[n-j] != nil {
					pr.Coeffs[n-j].Sub(pr.Coeffs[n-j], p.Coeffs[i])
				} else {
					pr.Coeffs[n-j] = p.Coeffs[i].Clone()
					pr.Coeffs[n-j][0].Neg(pr.Coeffs[n-j][0])
					pr.Coeffs[n-j][1].Neg(pr.Coeffs[n-j][1])
				}
			}
		}
	}

	pq.Chebyshev, pr.Chebyshev = p.Chebyshev, p.Chebyshev
	pq.IsOdd, pr.IsOdd = p.IsOdd, p.IsOdd
	pq.IsEven, pr.IsEven = p.IsEven, p.IsEven

	// MaxDeg 的傳遞(對照 common/polynomial.Factorize)
	pq.MaxDeg = p.MaxDeg
	if p.MaxDeg == p.Degree() {
		pr.MaxDeg = n - 1
	} else {
		pr.MaxDeg = p.MaxDeg - (p.Degree() - n + 1)
	}
	if p.Lead {
		pq.Lead = true
	}

	return
}

// ============================================================================
// sim 規劃:用假運算元(只有 level+scale)把 PS 遞迴跑一遍,
// 算出每個 baby 子多項式該在哪個 level、用什麼 scale 編碼係數。
// (對照 polynomial_evaluator_sim.go + ckks 的 simEvaluator)
// ============================================================================

type mySimOp struct {
	Level int
	Scale rlwe.Scale
}

func (e *MyMod1Evaluator) simRescale(op *mySimOp) {
	for i := 0; i < e.P.LCPR; i++ {
		op.Scale = op.Scale.Div(rlwe.NewScale(e.params.Q()[op.Level]))
		op.Level--
	}
}

func (e *MyMod1Evaluator) simMulNew(op0, op1 *mySimOp) *mySimOp {
	lv := op0.Level
	if op1.Level < lv {
		lv = op1.Level
	}
	return &mySimOp{Level: lv, Scale: op0.Scale.Mul(op1.Scale)}
}

// simUpdateBaby(對照 UpdateLevelAndScaleBabyStep)
func (e *MyMod1Evaluator) simUpdateBaby(lead bool, tLevelOld int, tScaleOld rlwe.Scale) (int, rlwe.Scale) {
	tLevelNew, tScaleNew := tLevelOld, tScaleOld
	if lead {
		for i := 0; i < e.P.LCPR; i++ {
			tScaleNew = tScaleNew.Mul(rlwe.NewScale(e.params.Q()[tLevelNew-i]))
		}
	}
	return tLevelNew, tScaleNew
}

// simUpdateGiant(對照 UpdateLevelAndScaleGiantStep)
func (e *MyMod1Evaluator) simUpdateGiant(lead bool, tLevelOld int, tScaleOld, xPowScale rlwe.Scale) (int, rlwe.Scale) {

	Q := e.params.Q()
	lcpr := e.P.LCPR

	var qi *big.Int
	if lead {
		qi = bignum.NewInt(Q[tLevelOld])
		for i := 1; i < lcpr; i++ {
			qi.Mul(qi, bignum.NewInt(Q[tLevelOld-i]))
		}
	} else {
		qi = bignum.NewInt(Q[tLevelOld+lcpr])
		for i := 1; i < lcpr; i++ {
			qi.Mul(qi, bignum.NewInt(Q[tLevelOld+lcpr-i]))
		}
	}

	tLevelNew := tLevelOld + lcpr
	tScaleNew := tScaleOld.Mul(rlwe.NewScale(qi))
	tScaleNew = tScaleNew.Div(xPowScale)

	return tLevelNew, tScaleNew
}

type mySimPowerBasis map[int]*mySimOp

func (e *MyMod1Evaluator) simGenPower(pb mySimPowerBasis, n int) {
	if n < 2 {
		return
	}
	if _, ok := pb[n]; ok {
		return
	}
	a, b := mySplitDegree(n)
	e.simGenPower(pb, a)
	e.simGenPower(pb, b)
	pb[n] = e.simMulNew(pb[a], pb[b])
	e.simRescale(pb[n])
}

// myRecursePS PS 遞迴分解(對照 recursePS):回傳 baby 子多項式串(已填 Level/Scale)。
func (e *MyMod1Evaluator) myRecursePS(logSplit, targetLevel int, p myPoly, pb mySimPowerBasis, outputScale rlwe.Scale) ([]myPoly, *mySimOp) {

	if p.Degree() < (1 << logSplit) {

		if p.Lead && logSplit > 1 && p.MaxDeg > (1<<bits.Len64(uint64(p.MaxDeg)))-(1<<(logSplit-1)) {
			logDegree := int(bits.Len64(uint64(p.Degree())))
			logSplit := myOptimalSplit(logDegree)
			return e.myRecursePS(logSplit, targetLevel, p, pb, outputScale)
		}

		p.Level, p.Scale = e.simUpdateBaby(p.Lead, targetLevel, outputScale)
		return []myPoly{p}, &mySimOp{Level: p.Level, Scale: p.Scale}
	}

	var nextPower = 1 << logSplit
	for nextPower < (p.Degree()>>1)+1 {
		nextPower <<= 1
	}

	XPow := pb[nextPower]

	coeffsq, coeffsr := p.myFactorize(nextPower)

	tLevelNew, tScaleNew := e.simUpdateGiant(p.Lead, targetLevel, outputScale, XPow.Scale)

	bsgsQ, res := e.myRecursePS(logSplit, tLevelNew, coeffsq, pb, tScaleNew)

	e.simRescale(res)
	res = e.simMulNew(res, XPow)

	bsgsR, tmp := e.myRecursePS(logSplit, targetLevel, coeffsr, pb, res.Scale)

	if !tmp.Scale.InDelta(res.Scale, float64(rlwe.ScalePrecision-12)) {
		panic(fmt.Errorf("myRecursePS: res.Scale != tmp.Scale: %v != %v", &res.Scale.Value, &tmp.Scale.Value))
	}

	return append(bsgsQ, bsgsR...), res
}

// ============================================================================
// power basis:T_1..T_n 的生成(對照 power_basis.go,自己實作)
// ============================================================================

type myPowerBasis struct {
	Value     map[int]*rlwe.Ciphertext
	Chebyshev bool
}

func newMyPowerBasis(ct *rlwe.Ciphertext, chebyshev bool) *myPowerBasis {
	return &myPowerBasis{Value: map[int]*rlwe.Ciphertext{1: ct.CopyNew()}, Chebyshev: chebyshev}
}

// GenPower 計算 X^n / T_n(帶最終 rescale)。
func (e *MyMod1Evaluator) GenPower(pb *myPowerBasis, n int, lazy bool) (err error) {

	if pb.Value[n] == nil {
		var rescale bool
		if rescale, err = e.genPower(pb, n, lazy, true); err != nil {
			return fmt.Errorf("genPower: T[%d]: %w", n, err)
		}
		if rescale {
			if err = e.eval.Rescale(pb.Value[n], pb.Value[n]); err != nil {
				return fmt.Errorf("genPower: T[%d]: final rescale: %w", n, err)
			}
		}
	}
	return nil
}

// genPower 遞迴本體:n = a+b 分割,Chebyshev 時 T_n = 2·T_a·T_b − T_{|a−b|}。
// rescale 延遲策略與 relinearize 時機完全對照 lattigo(影響捨入位置)。
func (e *MyMod1Evaluator) genPower(pb *myPowerBasis, n int, lazy, rescale bool) (rescaleOut bool, err error) {

	if pb.Value[n] == nil {

		a, b := mySplitDegree(n)

		isPow2 := n&(n-1) == 0

		var rescaleA, rescaleB bool
		if rescaleA, err = e.genPower(pb, a, lazy && !isPow2, rescale); err != nil {
			return false, err
		}
		if rescaleB, err = e.genPower(pb, b, lazy && !isPow2, rescale); err != nil {
			return false, err
		}

		if lazy {
			if pb.Value[a].Degree() == 2 {
				if err = e.eval.Relinearize(pb.Value[a], pb.Value[a]); err != nil {
					return false, err
				}
			}
			if pb.Value[b].Degree() == 2 {
				if err = e.eval.Relinearize(pb.Value[b], pb.Value[b]); err != nil {
					return false, err
				}
			}
			if rescaleA {
				if err = e.eval.Rescale(pb.Value[a], pb.Value[a]); err != nil {
					return false, err
				}
			}
			if rescaleB {
				if err = e.eval.Rescale(pb.Value[b], pb.Value[b]); err != nil {
					return false, err
				}
			}
			if pb.Value[n], err = e.eval.MulNew(pb.Value[a], pb.Value[b]); err != nil {
				return false, err
			}
		} else {
			if rescaleA {
				if err = e.eval.Rescale(pb.Value[a], pb.Value[a]); err != nil {
					return false, err
				}
			}
			if rescaleB {
				if err = e.eval.Rescale(pb.Value[b], pb.Value[b]); err != nil {
					return false, err
				}
			}
			if pb.Value[n], err = e.eval.MulRelinNew(pb.Value[a], pb.Value[b]); err != nil {
				return false, err
			}
		}

		if pb.Chebyshev {

			c := a - b
			if c < 0 {
				c = -c
			}

			// T_n = 2·T_a·T_b − T_c
			if err = e.eval.Add(pb.Value[n], pb.Value[n], pb.Value[n]); err != nil {
				return false, err
			}

			if c == 0 {
				// T_0 = 1
				if err = e.eval.Add(pb.Value[n], -1, pb.Value[n]); err != nil {
					return false, err
				}
			} else {
				if err = e.GenPower(pb, c, lazy); err != nil {
					return false, err
				}
				if err = e.eval.Sub(pb.Value[n], pb.Value[c], pb.Value[n]); err != nil {
					return false, err
				}
			}
		}

		return true, nil
	}

	return false, nil
}

// ============================================================================
// PS 求值主體(對照 common/polynomial 的 Evaluate +
// EvaluatePatersonStockmeyerPolynomialVector,自己的兩層迴圈)
// ============================================================================

type myBabyStep struct {
	Degree int
	Value  *rlwe.Ciphertext
}

// myEvalPolyPS BSGS Paterson–Stockmeyer 求值(lattigo 等價,可 diff=0)。
func (e *MyMod1Evaluator) myEvalPolyPS(ct *rlwe.Ciphertext, pol myPoly, targetScale rlwe.Scale) (res *rlwe.Ciphertext, err error) {

	// level 預算檢查(對照 Evaluate:lcpr × ceil(log2(deg)))
	polDepth := int(math.Ceil(math.Log2(float64(pol.Degree()))))
	if level, depth := ct.Level(), e.P.LCPR*polDepth; level < depth {
		return nil, fmt.Errorf("myEvalPolyPS: %d levels < %d 深度,不夠求值", level, depth)
	}

	logDegree := bits.Len64(uint64(pol.Degree()))
	logSplit := myOptimalSplit(logDegree)

	odd, even := pol.IsOdd, pol.IsEven

	// --- 冪次生成 ---
	pb := newMyPowerBasis(ct, pol.Chebyshev)

	// 2 的冪:T_2, T_4, ..., T_{2^{logDegree-1}}(全 relinearize)
	if err = e.GenPower(pb, 1<<(logDegree-1), false); err != nil {
		return nil, err
	}
	// baby 集內的中間冪(由大到小;奇偶篩選)
	for i := (1 << logSplit) - 1; i > 2; i-- {
		if !(even || odd) || (i&1 == 0 && even) || (i&1 == 1 && odd) {
			if err = e.GenPower(pb, i, false); err != nil {
				return nil, err
			}
		}
	}

	// --- sim 規劃:每個 baby 子多項式的 Level/Scale ---
	simPB := mySimPowerBasis{1: &mySimOp{Level: pb.Value[1].Level(), Scale: pb.Value[1].Scale}}
	e.simGenPower(simPB, 1<<logDegree)
	for i := (1 << logSplit) - 1; i > 2; i-- {
		e.simGenPower(simPB, i)
	}
	// baby 內積發生的 level = 輸入 level − lcpr·(bits.Len64(deg)−1)
	// (注意:是 floor(log2 deg),不是 ceil!deg=30 時 = 4,最後的總 rescale
	//  才把第 5 層吃掉——對照 simEvaluator.PolynomialDepth)
	psPolys, _ := e.myRecursePS(logSplit, pb.Value[1].Level()-e.P.LCPR*(bits.Len64(uint64(pol.Degree()))-1), pol, simPB, targetScale)

	// --- baby steps:每個子多項式做一次「冪基 × 係數」內積 ---
	split := len(psPolys)
	babySteps := make([]*myBabyStep, split)
	for i := range babySteps {
		bs := new(myBabyStep)
		bs.Degree = psPolys[i].Degree()
		if bs.Value, err = e.myEvalPolyFromPowerBasis(psPolys[i].Level, psPolys[i], pb, psPolys[i].Scale); err != nil {
			return nil, fmt.Errorf("myEvalPolyPS: baby[%d]: %w", i, err)
		}
		babySteps[split-i-1] = bs // 倒序存放(對照 lattigo)
	}

	// --- giant steps:兩兩用 T_{2^k} 合併,直到剩一個 ---
	for len(babySteps) != 1 {

		// 規劃這一輪的合併(0=跳過,1=與下一個合併,2=尾端補次數)
		giantSteps := make([]int, len(babySteps))
		for i := 0; i < len(babySteps); i++ {
			if i == len(babySteps)-1 {
				giantSteps[i] = 2
			} else if babySteps[i].Degree == babySteps[i+1].Degree {
				giantSteps[i] = 1
				i++
			}
		}

		for i := 0; i < len(babySteps); i++ {
			if err = e.myEvalGiantStep(i, giantSteps, babySteps, pb); err != nil {
				return nil, err
			}
		}

		// 移除已合併的
		var idx int
		for i := range babySteps {
			if babySteps[i] != nil {
				babySteps[idx] = babySteps[i]
				idx++
			}
		}
		babySteps = babySteps[:idx]
	}

	if babySteps[0].Value.Degree() == 2 {
		if err = e.eval.Relinearize(babySteps[0].Value, babySteps[0].Value); err != nil {
			return nil, err
		}
	}

	if err = e.eval.Rescale(babySteps[0].Value, babySteps[0].Value); err != nil {
		return nil, err
	}

	return babySteps[0].Value, nil
}

// myEvalGiantStep 一次 giant 合併(對照 EvaluateGianStep)。
func (e *MyMod1Evaluator) myEvalGiantStep(i int, giantSteps []int, babySteps []*myBabyStep, pb *myPowerBasis) (err error) {

	if giantSteps[i] == 2 {
		// 尾端子多項式沒有同次數的搭檔:把次數補成前一個的(下一輪再合併)
		babySteps[i].Degree = babySteps[i-1].Degree

	} else if giantSteps[i] == 1 {

		even, odd := babySteps[i], babySteps[i+1]

		deg := 1 << bits.Len64(uint64(babySteps[i].Degree))

		// odd = rescale(odd)·T_deg + even
		if err = e.myEvalMonomial(even.Value, odd.Value, pb.Value[deg]); err != nil {
			return
		}

		odd.Degree = 2*deg - 1
		babySteps[i] = nil
	}

	return
}

// myEvalMonomial b ← rescale(b)·xpow + a(對照 EvaluateMonomial)。
func (e *MyMod1Evaluator) myEvalMonomial(a, b, xpow *rlwe.Ciphertext) (err error) {

	if b.Degree() == 2 {
		if err = e.eval.Relinearize(b, b); err != nil {
			return err
		}
	}
	if err = e.eval.Rescale(b, b); err != nil {
		return err
	}
	if err = e.eval.Mul(b, xpow, b); err != nil {
		return err
	}

	if !a.Scale.InDelta(b.Scale, float64(rlwe.ScalePrecision-12)) {
		return fmt.Errorf("myEvalMonomial: scale 不合:%v != %v", &a.Scale.Value, &b.Scale.Value)
	}

	return e.eval.Add(b, a, b)
}

// myEvalPolyFromPowerBasis 內積 Σ c_i·T_i(對照
// EvaluatePolynomialVectorFromPowerBasis 的單多項式分支)。
func (e *MyMod1Evaluator) myEvalPolyFromPowerBasis(targetLevel int, pol myPoly, pb *myPowerBasis, targetScale rlwe.Scale) (res *rlwe.Ciphertext, err error) {

	X := pb.Value

	even, odd := pol.IsEven, pol.IsOdd

	minimumDegreeNonZeroCoefficient := len(pol.Coeffs) - 1
	if even && !odd {
		minimumDegreeNonZeroCoefficient--
	}

	// 冪基中最大密文次數(全 relinearize 時 = 1)
	maximumCiphertextDegree := 0
	for i := pol.Degree(); i > 0; i-- {
		if x, ok := X[i]; ok {
			if x.Degree() > maximumCiphertextDegree {
				maximumCiphertextDegree = x.Degree()
			}
		}
	}

	// 常數多項式:只加 c0
	if minimumDegreeNonZeroCoefficient == 0 {
		res = rlwe.NewCiphertext(e.params, 1, targetLevel)
		*res.MetaData = *X[1].MetaData
		res.Scale = targetScale
		if even {
			if c := pol.Coeffs[0]; c != nil {
				if err = e.eval.Add(res, c, res); err != nil {
					return nil, err
				}
			}
		}
		return
	}

	res = rlwe.NewCiphertext(e.params, maximumCiphertextDegree, targetLevel)
	*res.MetaData = *X[1].MetaData
	res.Scale = targetScale

	if even {
		if c := pol.Coeffs[0]; c != nil {
			if err = e.eval.Add(res, c, res); err != nil {
				return nil, err
			}
		}
	}

	// 由高次往低次:res += c_key · T_key(MulThenAdd 自動把係數編到相容 scale)
	for key := pol.Degree(); key > 0; key-- {
		if key != 0 && (!(even || odd) || (key&1 == 0 && even) || (key&1 == 1 && odd)) {
			if c := pol.Coeffs[key]; c != nil {
				if err = e.eval.MulThenAdd(X[key], c, res); err != nil {
					return nil, err
				}
			}
		}
	}

	return
}

// ============================================================================
// Chebyshev 直接法(第二種方法):生成所有需要的 T_i,一次內積
//
// 冪次全部先 relinearize+rescale、DropLevel 對齊到最深的那個,
// 再做一層「係數 × 冪」內積 + 最終 rescale。
// 代價:比 PS 多吃 1 層(內積的明文乘法無法藏進最後一次冪次生成),
// 且捨入位置與 lattigo 不同 → 只能數值對齊(~噪聲底),不能 diff=0。
// 用途:教學對照、以及驗證「同一顆多項式、不同求值路徑」的誤差差異。
// ============================================================================
func (e *MyMod1Evaluator) myEvalPolyDirect(ct *rlwe.Ciphertext, pol myPoly, targetScale rlwe.Scale) (res *rlwe.Ciphertext, err error) {

	if level, depth := ct.Level(), e.P.LCPR*(e.P.Depth+1); level < depth {
		return nil, fmt.Errorf("myEvalPolyDirect: %d levels < %d 深度,不夠求值", level, depth)
	}

	even, odd := pol.IsEven, pol.IsOdd

	// 生成所有非零係數對應的 T_i(依賴的中間冪由遞迴自動生成)
	pb := newMyPowerBasis(ct, pol.Chebyshev)
	for i := 2; i <= pol.Degree(); i++ {
		if pol.Coeffs[i] == nil {
			continue
		}
		if !(even || odd) || (i&1 == 0 && even) || (i&1 == 1 && odd) {
			if err = e.GenPower(pb, i, false); err != nil {
				return nil, err
			}
		}
	}

	// 對齊:全部 DropLevel 到最深的冪的 level
	minLevel := ct.Level()
	for i, x := range pb.Value {
		if pol.Coeffs[i] != nil || i == 1 {
			if x.Level() < minLevel {
				minLevel = x.Level()
			}
		}
	}
	for i, x := range pb.Value {
		if x.Level() > minLevel {
			e.eval.DropLevel(x, x.Level()-minLevel)
		}
		pb.Value[i] = x
	}

	// 內積:res 的 scale 設為 targetScale·q_minLevel,最後 rescale 回 targetScale
	res = rlwe.NewCiphertext(e.params, 1, minLevel)
	*res.MetaData = *pb.Value[1].MetaData
	res.Scale = targetScale.Mul(rlwe.NewScale(e.params.Q()[minLevel]))

	if even {
		if c := pol.Coeffs[0]; c != nil {
			if err = e.eval.Add(res, c, res); err != nil {
				return nil, err
			}
		}
	}

	for key := pol.Degree(); key > 0; key-- {
		if c := pol.Coeffs[key]; c != nil {
			if err = e.eval.MulThenAdd(pb.Value[key], c, res); err != nil {
				return nil, err
			}
		}
	}

	if err = e.eval.Rescale(res, res); err != nil {
		return nil, err
	}

	return res, nil
}
