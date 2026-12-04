// myrelu.go — ReLU 融合 bootstrap(RBOOT §4.2 的 odd/even 分解)
//
// 【數學】u ∈ (−¼, ¼) 時(我們的 u = ε,|ε| ≤ 2^−LogMessageRatio):
//
//	arcsin(sin(2πu))  = 2πu            (奇分支:identity)
//	arcsin(−cos(4πu)) = 4π|u| − π/2    (偶分支:絕對值)
//
//	ReLU(u) = u/2 + |u|/2
//	        = (1/4π)·arcsin(sin 2πu) + (1/8π)·arcsin(−cos 4πu) + 1/16
//
// 帶上 ledger 常數 c = qDiff·scaling(identity 路徑 P(y) = (c/2π)arcsin(y),
// relabel 後 c·u ↦ z):
//
//	ReLU 前置值 = ½·P(y_sin) + [ (c/8π)·arcsin(y_cos) + c/16 ]
//	            = c·(u + |u|)/2  ─relabel→  ReLU(z)
//
// 兩個分支的多項式:
//
//	奇分支:現成的 arcsin Taylor,Scaling = 0.5(→ ½·P)。y_sin 微小,Taylor 極準。
//	偶分支:y_cos = −cos(4πε) 全部擠在 arcsin 奇點 −1 旁邊
//	        寬 δ_max = 1 − cos(4π·ε_max) ≈ 8×10^−5 的窄窗!
//	        Taylor(以 0 為中心)在這裡完全失效 —— 這正是 RBOOT §3 要打
//	        adapted Remez 的原因。我們的解法:只在實際窄窗 [−1, B] 上做
//	        Chebyshev 插值(G(y) = (c/8π)arcsin(y) + c/16,常數摺進 c₀),
//	        deg d 的誤差 ~ √δ_max·0.28/(2d)(√ 奇點的 Bernstein 律)。
//
// 【精度誠實帳】z 單位的 |·| 分支誤差 ≈ 2^LogMessageRatio × arcsin 窄窗誤差:
// ratio=2^10、deg 63 → ~2^−9;每把 ratio 縮 1 bit 就賺回 1 bit(RBOOT 用
// ratio 2^5 + deg127 → ~13–14 bit)。奇分支與 sine 本身仍是 2^−24 級。
package main

import (
	"fmt"
	"math"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// MyReLUConfig 偶分支(cos → |·|)的獨立設定。
type MyReLUConfig struct {
	CosDegree       int     // 窄窗 Chebyshev 次數(深度 = ⌈log2(deg+1)⌉;63 → 6)
	LogMessageRatio int     // 決定窄窗右端:ε_max = Margin·2^−ratio
	Margin          float64 // 窄窗餘裕(0 → 1.05,吃掉 |z|>1 一點點與噪聲)
	Scaling         float64 // 對照 mod1 的 Scaling(0 → 1)
}

// MyReLUCosPoly 偶分支多項式:Chebyshev 基底(區間 [A,B]),含常數項 c/16。
type MyReLUCosPoly struct {
	Coeffs []*bignum.Complex
	A, B   float64
}

// NewMyReLUCosPoly 在窄窗 [−1, B] 上用 Chebyshev 插值(第一類節點 + DCT)
// 逼近 G(y) = (c/8π)·arcsin(y) + c/16,c = qDiff·scaling。
// float64 足夠:係數誤差 ~1e−16,遠小於 √ 奇點的逼近誤差本身。
func NewMyReLUCosPoly(params ckks.Parameters, cfg MyReLUConfig) MyReLUCosPoly {

	margin := cfg.Margin
	if margin == 0 {
		margin = 1.05
	}
	scaling := cfg.Scaling
	if scaling == 0 {
		scaling = 1
	}

	q0 := float64(params.Q()[0])
	qDiff := q0 / math.Exp2(math.Round(math.Log2(q0)))
	c := qDiff * scaling

	// ε = z/(2^ratio·qDiff)(ScaleDown 除的是精確 q0,z 帶 1/qDiff)→ 窗寬也要 ÷ qDiff
	epsMax := margin * math.Exp2(-float64(cfg.LogMessageRatio)) / qDiff
	A := -1.0
	B := -math.Cos(4 * math.Pi * epsMax) // y_cos 的實際右端

	G := func(y float64) float64 {
		if y < -1 {
			y = -1 // 節點不會出界,保險用
		}
		return c/(8*math.Pi)*math.Asin(y) + c/16
	}

	// Chebyshev 插值:節點 y_j = mid + half·cos(π(j+½)/n),c_k = (2/n)Σ f_j·cos(kπ(j+½)/n)
	n := cfg.CosDegree + 1
	mid, half := (A+B)/2, (B-A)/2
	fj := make([]float64, n)
	for j := 0; j < n; j++ {
		t := math.Cos(math.Pi * (float64(j) + 0.5) / float64(n))
		fj[j] = G(mid + half*t)
	}
	coeffs := make([]*bignum.Complex, n)
	for k := 0; k < n; k++ {
		var s float64
		for j := 0; j < n; j++ {
			s += fj[j] * math.Cos(float64(k)*math.Pi*(float64(j)+0.5)/float64(n))
		}
		s *= 2 / float64(n)
		if k == 0 {
			s /= 2
		}
		coeffs[k] = &bignum.Complex{
			new(big.Float).SetFloat64(s),
			new(big.Float).SetFloat64(0),
		}
	}

	return MyReLUCosPoly{Coeffs: coeffs, A: A, B: B}
}

// PrintMyReLUCosPoly 求值前明文揭露(同一個「先印再算」要求)。
func PrintMyReLUCosPoly(p MyReLUCosPoly) {
	fmt.Printf("  ---- ReLU 偶分支多項式(Chebyshev 基底,[%.6f, %.9f],deg=%d)----\n",
		p.A, p.B, len(p.Coeffs)-1)
	for k, cf := range p.Coeffs {
		if cf != nil {
			f, _ := cf[0].Float64()
			if math.Abs(f) > 1e-18 && (k < 4 || k > len(p.Coeffs)-3) {
				fmt.Printf("    c[%3d] = %.15e\n", k, f)
			}
		}
	}
	fmt.Printf("    (中段省略;c₀ 含常數 c/16)\n")
}

// MyEvalReLU:ctSin(MyEvalSine 的輸出)→ ReLU 前置值(未 relabel)。
//
//	奇分支: ½·P_arcsin(y_sin)            —— oddCoeffs = NewMyArcSinPoly(Scaling:0.5)
//	偶分支: y_cos = MyEvalCos(ctSin);變數變換到 [−1,1];Chebyshev PS 求 G
//	相加:  兩分支都以同一個 targetScale = 2^LogScale 出場,深分支決定輸出 level
//
// 之後由呼叫端 Step6_Relabel(res, inputScale) 得到 ReLU(z)。
func (e *MyMod1Evaluator) MyEvalReLU(ctSin *rlwe.Ciphertext,
	oddCoeffs []*bignum.Complex, cosPoly MyReLUCosPoly) (*rlwe.Ciphertext, error) {

	T := rlwe.NewScale(math.Exp2(float64(e.P.LogScale)))

	// ---- 奇分支:½·arcsin(y_sin)(Monomial,深度 ⌈log2(deg+1)⌉)----
	PrintMyArcSinPoly(oddCoeffs)
	polOdd := myPoly{
		Coeffs: oddCoeffs, Chebyshev: false,
		IsEven: false, IsOdd: true,
		MaxDeg: len(oddCoeffs) - 1, Lead: true,
	}
	ctS, err := e.myEvalPolyPS(ctSin.CopyNew(), polOdd, T)
	if err != nil {
		return nil, fmt.Errorf("MyEvalReLU(odd): %w", err)
	}

	// ---- 偶分支 ----
	// (1) 倍角:y_cos = −cos(4πw)(1 層)
	ctC, err := e.MyEvalCos(ctSin)
	if err != nil {
		return nil, err
	}
	// (2) 變數變換 t = (2·y − (A+B))/(B−A) ∈ [−1,1](1 層)
	k := 2 / (cosPoly.B - cosPoly.A)
	if err = e.eval.Mul(ctC, k, ctC); err != nil {
		return nil, fmt.Errorf("MyEvalReLU(affine mul): %w", err)
	}
	if err = e.eval.Rescale(ctC, ctC); err != nil {
		return nil, fmt.Errorf("MyEvalReLU(affine rescale): %w", err)
	}
	if err = e.eval.Add(ctC, -(cosPoly.A+cosPoly.B)/(cosPoly.B-cosPoly.A), ctC); err != nil {
		return nil, fmt.Errorf("MyEvalReLU(affine add): %w", err)
	}
	// (3) 窄窗 Chebyshev PS:G(y) = (c/8π)arcsin + c/16(深度 ⌈log2(deg+1)⌉)
	PrintMyReLUCosPoly(cosPoly)
	// 注意旗標語意(同 lattigo):IsEven=「有偶次項」、IsOdd=「有奇次項」,
	// dense 多項式兩個都 true(c0 的加法掛在 even 旗標上,設 false 會丟常數!)
	polCos := myPoly{
		Coeffs: cosPoly.Coeffs, Chebyshev: true,
		IsEven: true, IsOdd: true,
		MaxDeg: len(cosPoly.Coeffs) - 1, Lead: true,
	}
	if ctC, err = e.myEvalPolyPS(ctC, polCos, T); err != nil {
		return nil, fmt.Errorf("MyEvalReLU(cos PS): %w", err)
	}

	// ---- 相加(對齊到較深的偶分支 level;兩邊 scale 都是 T)----
	if ctS.Level() > ctC.Level() {
		e.eval.DropLevel(ctS, ctS.Level()-ctC.Level())
	} else if ctC.Level() > ctS.Level() {
		e.eval.DropLevel(ctC, ctC.Level()-ctS.Level())
	}
	// 兩分支目標同為 T,但各自消耗不同的 prime 鏈,PS 規劃器的 big.Float
	// 帳本會在最後幾個 ulp 上不同(Cmp ≠ 0、印出來卻一樣)。lattigo 的 Add
	// 對這種差異本來就寬容(ratio 四捨五入到 1)。這裡:容忍相對 2^-20 以內
	// 的漂移,把「標籤」對齊到奇分支 —— ulp 級的值誤差塞給本來就受
	// 2^-8 逼近極限的偶分支,精度好的奇分支不動。超過容忍度才是真 bug。
	if ctS.Scale.Cmp(ctC.Scale) != 0 {
		drift := math.Abs(math.Log2(ctS.Scale.Float64()) - math.Log2(ctC.Scale.Float64()))
		if drift > math.Exp2(-20) {
			return nil, fmt.Errorf("MyEvalReLU: 分支 scale 差異過大 |Δlog2| = %.3e(2^%.6f vs 2^%.6f)",
				drift, math.Log2(ctS.Scale.Float64()), math.Log2(ctC.Scale.Float64()))
		}
		fmt.Printf("  (分支 scale ulp 漂移 |Δlog2| = %.3e,標籤已對齊到奇分支)\n", drift)
		ctC.Scale = ctS.Scale
	}
	if err = e.eval.Add(ctS, ctC, ctS); err != nil {
		return nil, fmt.Errorf("MyEvalReLU(add): %w", err)
	}

	return ctS, nil
}

// ============================================================================
// BootNet 模式(全域 [−1,1] 多項式,Table 11 係數)
//
// 與上面窄窗模式的差別 = 操作點:BootNet 讓訊息撐到 |x|/q0 ≤ 0.2
// (lattigo 帳本:q0=55、Δ=40、LogMessageRatio=15、訊息值 |v| ≤ 0.2·2^15·qDiff),
// 於是 y_cos = −cos(4πε) 掃滿 [−1,1]、y_sin 掃到 ±sin(0.4π)=±0.95:
//   - P_sin 不能再用 Taylor(y_sin 太大),要用 fit 的 deg-15 minimax;
//   - P_cos 直接在全域 [−1,1] fit(含 y=−1 kink 與 y=+1 邊界兩個奇點),
//     所以「不需要」窄窗的變數變換那一層 —— ReLU 只多 1(倍角)+4(deg-15)= 5 層。
//
// 組裝(P ≈ arcsin(y)/2π,BootNet eq.(1);我們的 ledger 常數 qDiff 前乘,
// relabel ×2^ratio 後還原 v):
//
//	pre-relabel = qDiff·[ ½·P_sin(y_sin) + ¼·P_cos(y_cos) + 1/16 ]
//	            = qDiff·ReLU(ε)  ─relabel→  ReLU(v)
//
// 係數 = BootNet Appendix E Table 11(bare 版,未含它 0.8 pre-scale 的 ×1.25;
// 我們直接把訊息界定在 ε ≤ 0.2,不需要 pre-scale)。兩支都是奇函數。
// 實測(明文):P_cos 全域 2^-8.4、P_sin 2^-16.3、組裝 ReLU 相對 ±0.2 域 2^-8.07。
// ============================================================================

// bootNetPsin / bootNetPcos:Table 11 的奇次 Chebyshev 係數(T_1..T_15)。
var bootNetPsin = map[int]float64{
	1: 2.00772e-1, 3: 2.07007e-2, 5: 6.39663e-3, 7: 2.57277e-3,
	9: 1.11228e-3, 11: 4.71233e-4, 13: 1.80533e-4, 15: 5.71335e-5,
}
var bootNetPcos = map[int]float64{
	1: 2.02725e-1, 3: 2.26008e-2, 5: 8.19448e-3, 7: 4.23067e-3,
	9: 2.60651e-3, 11: 1.79389e-3, 13: 1.34005e-3, 15: 3.54730e-3,
}

// NewMyBootNetReLUPolys 把 Table 11 摺上 ledger 常數:
//
//	sinPoly = (qDiff·s/2)·P_sin(奇,Chebyshev [−1,1])
//	cosPoly = (qDiff·s/4)·P_cos + (qDiff·s/16)·T_0(c0 摺常數 → dense 旗標)
func NewMyBootNetReLUPolys(params ckks.Parameters, scaling float64) (sinPoly, cosPoly []*bignum.Complex) {

	if scaling == 0 {
		scaling = 1
	}
	q0 := float64(params.Q()[0])
	qDiff := q0 / math.Exp2(math.Round(math.Log2(q0)))
	c := qDiff * scaling

	mk := func(tbl map[int]float64, mul, c0 float64) []*bignum.Complex {
		out := make([]*bignum.Complex, 16)
		for k, v := range tbl {
			out[k] = &bignum.Complex{
				new(big.Float).SetFloat64(v * mul),
				new(big.Float).SetFloat64(0),
			}
		}
		if c0 != 0 {
			out[0] = &bignum.Complex{
				new(big.Float).SetFloat64(c0),
				new(big.Float).SetFloat64(0),
			}
		}
		return out
	}
	sinPoly = mk(bootNetPsin, c/2, 0)
	cosPoly = mk(bootNetPcos, c/4, c/16)
	return
}

// MyEvalReLUFull:BootNet 模式的 ReLU(全域多項式,無變數變換)。
//
//	奇分支: P'_sin(y_sin)          Chebyshev [−1,1],deg 15 → 4 層
//	偶分支: y_cos = MyEvalCos(ctSin)(1 層)→ P'_cos(y_cos) deg 15 → 4 層
//	共 5 層;之後由呼叫端 Step6_Relabel。
func (e *MyMod1Evaluator) MyEvalReLUFull(ctSin *rlwe.Ciphertext,
	sinPoly, cosPoly []*bignum.Complex) (*rlwe.Ciphertext, error) {

	T := rlwe.NewScale(math.Exp2(float64(e.P.LogScale)))

	// ---- 奇分支:P'_sin(y_sin)(純奇 Chebyshev)----
	if BTSVerbose {
		fmt.Println("  ---- BootNet P_sin(Chebyshev [−1,1],deg 15,×qDiff/2)----")
	}
	polSin := myPoly{
		Coeffs: sinPoly, Chebyshev: true,
		IsEven: false, IsOdd: true,
		MaxDeg: len(sinPoly) - 1, Lead: true,
	}
	ctS, err := e.myEvalPolyPS(ctSin.CopyNew(), polSin, T)
	if err != nil {
		return nil, fmt.Errorf("MyEvalReLUFull(sin): %w", err)
	}

	// ---- 偶分支:倍角 → P'_cos(y_cos)(dense:c0 常數 + 奇次)----
	ctC, err := e.MyEvalCos(ctSin)
	if err != nil {
		return nil, err
	}
	if BTSVerbose {
		fmt.Println("  ---- BootNet P_cos(Chebyshev [−1,1],deg 15,×qDiff/4 + qDiff/16)----")
	}
	polCos := myPoly{
		Coeffs: cosPoly, Chebyshev: true,
		IsEven: true, IsOdd: true, // c0 掛在 even 旗標上(dense)
		MaxDeg: len(cosPoly) - 1, Lead: true,
	}
	if ctC, err = e.myEvalPolyPS(ctC, polCos, T); err != nil {
		return nil, fmt.Errorf("MyEvalReLUFull(cos): %w", err)
	}

	// ---- 相加(偶分支多 1 層倍角 → 較深;容忍 ulp 漂移,同窄窗版)----
	if ctS.Level() > ctC.Level() {
		e.eval.DropLevel(ctS, ctS.Level()-ctC.Level())
	} else if ctC.Level() > ctS.Level() {
		e.eval.DropLevel(ctC, ctC.Level()-ctS.Level())
	}
	if ctS.Scale.Cmp(ctC.Scale) != 0 {
		drift := math.Abs(math.Log2(ctS.Scale.Float64()) - math.Log2(ctC.Scale.Float64()))
		if drift > math.Exp2(-20) {
			return nil, fmt.Errorf("MyEvalReLUFull: 分支 scale 差異過大 |Δlog2| = %.3e", drift)
		}
		ctC.Scale = ctS.Scale
	}
	if err = e.eval.Add(ctS, ctC, ctS); err != nil {
		return nil, fmt.Errorf("MyEvalReLUFull(add): %w", err)
	}

	return ctS, nil
}
