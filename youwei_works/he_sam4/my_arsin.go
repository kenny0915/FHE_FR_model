// myarcsin.go — ArcSine:獨立的 config、係數產生器、求值步驟
//
// 【為什麼完全獨立】
// RBOOT 的流程裡,sin 只是「三角函數產生器」的其中一路輸出:同一條
// double-angle 鏈再多平方一次就得到 −cos(4πx)(cos(4πx−π)),之後
// 兩路各自接不同的 arcsin 系多項式:
//
//	sin  ─→ f_odd ∘ arcsin(識別 bootstrap 時 f_odd = id → 純 arcsin)
//	cos  ─→ f_even∘ arcsin(之後做 ReLU 的 |x| 那半)
//
// 所以 sine 端的 MyMod1Config 只知道一件事:PureSin = true(振幅修正
// 有下游接手,輸出振幅 1 的 sin)。「下游接的是哪個多項式、幾次、
// 什麼係數」全部由這個檔案自己的 config 決定,sine 端完全不知情。
//
//	MyArcSinConfig  : arcsin 這一步自己的設定(次數、scaling)。
//	NewMyArcSinPoly : 係數產生器。arcsin(x)/2π 的奇次 Taylor 係數,
//	                  一次項含 qDiff·scaling 振幅修正(對照
//	                  mod1_parameters.go L131-152:啟用 arcsin 時
//	                  sqrt2pi = 1,cos 端不摺 qDiff/2π,全部搬來這裡)。
//	MyEvalArcSin    : 求值器。外部給係數(所以之後換成 f∘arcsin 的
//	                  Remez 係數時,這個函數一行都不用改),Monomial
//	                  基底奇多項式,復用同一套 myEvalPolyPS;
//	                  deg 7 → 深度 bits.Len64(7) = 3
//	                  (對照 mod1_evaluator.go L121-137)。
package main

import (
	"fmt"
	"math"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// MyArcSinConfig ArcSine 這一步自己的設定(與 sine 端的 MyMod1Config 無關)。
type MyArcSinConfig struct {
	Degree  int     // arcsin Taylor 次數(lattigo 對應 Mod1InvDegree;RBOOT 用到 127)
	Scaling float64 // 額外常數(0 = 1;對照 mod1 literal 的 Scaling)
}

// NewMyArcSinPoly 產生 arcsin(x)/2π 的奇次 Taylor 係數(Monomial 基底)。
//
//	c[1] = (1/2π)·qDiff·scaling
//	c[i] = c[i−2]·(i−2)²/(i²−i)   (i 奇數;arcsin Taylor 的相鄰奇次比值)
//
// qDiff = q0/2^round(log2 q0) 從 params 自取(振幅修正的歸屬:sine 端
// PureSin 模式不摺 qDiff,所以由這裡的一次項補上)。偶次項一律 nil。
func NewMyArcSinPoly(params ckks.Parameters, cfg MyArcSinConfig) []*bignum.Complex {

	if cfg.Degree <= 0 {
		return nil
	}

	scaling := cfg.Scaling
	if scaling == 0 {
		scaling = 1
	}

	q0 := float64(params.Q()[0])
	qDiff := q0 / math.Exp2(math.Round(math.Log2(q0)))

	coeffs := make([]complex128, cfg.Degree+1)
	coeffs[1] = 0.15915494309189535 * complex(qDiff*scaling, 0)
	for i := 3; i < cfg.Degree+1; i += 2 {
		coeffs[i] = coeffs[i-2] * complex(float64(i*i-4*i+4)/float64(i*i-i), 0)
	}

	out := make([]*bignum.Complex, len(coeffs))
	for i, c := range coeffs {
		if i&1 == 1 { // 只留奇次項
			out[i] = &bignum.Complex{
				new(big.Float).SetFloat64(real(c)),
				new(big.Float).SetFloat64(imag(c)),
			}
		}
	}
	return out
}

// PrintMyArcSinPoly 求值前明文揭露係數(與 sine 端 PrintPoly 同一個要求)。
func PrintMyArcSinPoly(invCoeffs []*bignum.Complex) {
	if invCoeffs == nil {
		return
	}
	fmt.Printf("  ---- ArcSine 多項式(Monomial 基底,deg=%d,只留奇次)----\n", len(invCoeffs)-1)
	for k, c := range invCoeffs {
		if c != nil {
			f, _ := c[0].Float64()
			fmt.Printf("    c[%2d] = %.15e\n", k, f)
		}
	}
}

// MyEvalArcSin(獨立的 Step 5)
//
// 輸入:MyEvalSine(Step 1–4,PureSin=true)的輸出 —— 振幅 1 的 sin(2πu);
// 係數:外部提供(NewMyArcSinPoly,或之後 f∘arcsin 的 Remez 係數)。
// 輸出:qDiff·scaling·(u mod 1) 量級的密文;scale 標籤不動
// (relabel 留給 Step6_Relabel,維持與 mod1 lib 相同的順序)。
//
// invCoeffs == nil 時是 no-op,直接原樣返回。
func (e *MyMod1Evaluator) MyEvalArcSin(res *rlwe.Ciphertext, invCoeffs []*bignum.Complex) (*rlwe.Ciphertext, error) {

	if invCoeffs == nil {
		return res, nil
	}

	PrintMyArcSinPoly(invCoeffs)

	pol := myPoly{
		Coeffs:    invCoeffs,
		Chebyshev: false, // Monomial 基底
		IsEven:    false,
		IsOdd:     true,
		MaxDeg:    len(invCoeffs) - 1,
		Lead:      true,
	}

	var err error
	if res, err = e.myEvalPolyPS(res, pol, res.Scale); err != nil {
		return nil, fmt.Errorf("MyEvalArcSin: %w", err)
	}
	return res, nil
}

// MyEvalArcSinCheb:Chebyshev 基底([−1,1])的 arcsin 系多項式求值。
// Table 11 的 P_sin 走這裡(大 ε 操作點;Monomial Taylor 版 MyEvalArcSin
// 只在窄帶 ε≪1 有效)。deg 15 → 4 層。
func (e *MyMod1Evaluator) MyEvalArcSinCheb(res *rlwe.Ciphertext, coeffs []*bignum.Complex) (*rlwe.Ciphertext, error) {

	if coeffs == nil {
		return res, nil
	}
	if BTSVerbose {
		PrintMyArcSinPoly(coeffs)
	}
	pol := myPoly{
		Coeffs: coeffs, Chebyshev: true,
		IsEven: false, IsOdd: true,
		MaxDeg: len(coeffs) - 1, Lead: true,
	}
	var err error
	if res, err = e.myEvalPolyPS(res, pol, res.Scale); err != nil {
		return nil, fmt.Errorf("MyEvalArcSinCheb: %w", err)
	}
	return res, nil
}
