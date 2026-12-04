// myevalcos.go — EvalCosine:對 MyEvalSine 的輸出「多做一輪倍角」
//
// 【原理】(RBOOT §4.2 "A technique on evaluating cosine for almost free")
// MyEvalSine 的 double-angle 鏈:c_j = cos((2π·2^j/2^r)(w − ¼)),
// r 輪後 c_r = cos(2π(w−¼)) = sin(2πw)。對同一條再做第 r+1 輪:
//
//	c_{r+1} = 2·c_r² − 1 = cos(4π(w−¼)) = cos(4πw − π) = −cos(4πw)
//
// w = ε + I(I 整數)→ 輸出 = −cos(4πε),正是 ReLU 偶函數分支
// (|·| 那半)需要的自變數。代價:1 次 ct×ct 乘法 + 1 層。
//
// 【前提】只在 PureSin 模式(sqrt2pi = 1)下是乾淨的 2y²−1;
// 傳統模式(振幅 (qDiff·s/2π)^…)的 A 常數帳這裡不處理。
package main

import (
	"fmt"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// MyEvalCos 輸入 MyEvalSine 的輸出(振幅 1 的 sin(2πw)),輸出 −cos(4πw)。
// 不破壞輸入(內部 CopyNew),消耗 1 層。
func (e *MyMod1Evaluator) MyEvalCos(ctSin *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {

	if !e.P.PureSin {
		return nil, fmt.Errorf("MyEvalCos: 需要 PureSin 模式(sqrt2pi=1)的 sine 輸出")
	}

	res := ctSin.CopyNew()

	// y ← 2y² − 1(與 Step4_DoubleAngle 同一套運算順序,A = 1)
	if err := e.eval.MulRelin(res, res, res); err != nil {
		return nil, fmt.Errorf("MyEvalCos: %w", err)
	}
	if err := e.eval.Add(res, res, res); err != nil {
		return nil, fmt.Errorf("MyEvalCos: %w", err)
	}
	if err := e.eval.Add(res, -1.0, res); err != nil {
		return nil, fmt.Errorf("MyEvalCos: %w", err)
	}
	if err := e.eval.Rescale(res, res); err != nil {
		return nil, fmt.Errorf("MyEvalCos: %w", err)
	}

	return res, nil
}
