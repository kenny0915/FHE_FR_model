// bts_probe.go — 把 Bootstrap 拆開逐 stage 解密、量噪聲(除錯用;生產不呼叫)
//
// 目的:btstest 量到 BTS 整體是 σ ≈ 2^-12.6 的加性噪聲、與階梯/訊號大小無關,
// 這裡把它切成 S2C → ScaleDown → ModUp → C2S → EvalSine 五段,看噪聲在哪一段出現。
//
// 各段的「應有值」怎麼取:
//
//	S2C / ScaleDown / ModUp 輸出在係數域:解密 → INTT → 取 limb 0(mod q0)置中,
//	  對照 Encode(v) 這個明文多項式的係數(同樣 INTT、limb 0、置中)。fit 斜率吸收常數,
//	  殘差 ÷ Δ 就是「值單位」的噪聲。
//	C2S 輸出在 slot 域,值 = (c/q0 + I)/K(I 是 ModUp 帶進來的整數):取 K·s 的小數部分
//	  對照 c/q0;殘差 × q0/Δ = 值單位。若這個對照本身失效(斜率離 1 很遠),只看最後一段。
//	EvalSine + Relabel 輸出:直接對 v。
package main

import (
	"fmt"
	"math"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// coeffsLimb0 — 解密 → INTT → limb 0 置中(float64)。
func coeffsLimb0(params ckks.Parameters, dec *rlwe.Decryptor, ct *rlwe.Ciphertext) []float64 {
	ringQ := params.RingQ().AtLevel(ct.Level())
	pt := dec.DecryptNew(ct)
	c := ringQ.NewPoly()
	if ct.IsNTT {
		ringQ.INTT(pt.Value, c)
	} else {
		c.Copy(pt.Value)
	}
	q0 := ringQ.SubRings[0].Modulus
	out := make([]float64, len(c.Coeffs[0]))
	for k, v := range c.Coeffs[0] {
		if v > q0/2 {
			out[k] = -float64(q0 - v)
		} else {
			out[k] = float64(v)
		}
	}
	return out
}

// fit1 — 單向量版 FitStats,回傳殘差 rms 與斜率。
func fit1(got, want []float64) (a, b, rms, mx float64) {
	var sx, sy, sxx, sxy, n float64
	for k := range got {
		x, y := want[k], got[k]
		sx += x
		sy += y
		sxx += x * x
		sxy += x * y
		n++
	}
	a = (n*sxy - sx*sy) / (n*sxx - sx*sx)
	b = (sy - a*sx) / n
	var r2 float64
	for k := range got {
		r := got[k] - (a*want[k] + b)
		r2 += r * r
		mx = math.Max(mx, math.Abs(r))
	}
	return a, b, math.Sqrt(r2 / n), mx
}

// BootstrapProbe — 同 Bootstrap 的流程,但每段解密量測。v = 這顆 ct 的明文 slot 值。
func (b *BTS) BootstrapProbe(ctIn *rlwe.Ciphertext, dec *rlwe.Decryptor, ecd *ckks.Encoder, v []float64) error {
	params := b.Params
	delta := params.DefaultScale().Float64()
	q0 := float64(params.Q()[0])
	slots := len(v)

	decode := func(ct *rlwe.Ciphertext) []float64 {
		out := make([]float64, slots)
		must(ecd.Decode(dec.DecryptNew(ct), out))
		return out
	}
	line := func(tag string, a, bb, rms, mx float64, unit float64, note string) {
		fmt.Printf("    [btsprobe %-10s] slope=%.6f  殘差 rms=%.3e(log2 %.1f) max=%.3e  %s\n",
			tag, a, rms*unit, math.Log2(rms*unit), mx*unit, note)
		_ = bb
	}

	// 0) 輸入
	a, bb, rms, mx := fit1(decode(ctIn), v)
	line("input", a, bb, rms, mx, 1, "值單位")

	// 期望的係數:Encode(v) 在 level 0、scale Δ
	pt0 := ckks.NewPlaintext(params, 0)
	must(ecd.Encode(v, pt0))
	var wantC []float64
	{
		ringQ := params.RingQ().AtLevel(0)
		c := ringQ.NewPoly()
		ringQ.INTT(pt0.Value, c)
		qq := ringQ.SubRings[0].Modulus
		wantC = make([]float64, len(c.Coeffs[0]))
		for k, x := range c.Coeffs[0] {
			if x > qq/2 {
				wantC[k] = -float64(qq - x)
			} else {
				wantC[k] = float64(x)
			}
		}
	}

	// 1) S2C
	ct, err := MyS2C_DHManual(params, b.evalS2C, ctIn, b.preS2C)
	if err != nil {
		return err
	}
	a, bb, rms, mx = fit1(coeffsLimb0(params, dec, ct), wantC)
	line("S2C", a, bb, rms, mx, 1/delta, fmt.Sprintf("÷Δ 後值單位;L%d", ct.Level()))

	// 2) ScaleDown
	if ct, _, err = b.boot.MyScaleDown(ct); err != nil {
		return err
	}
	a, bb, rms, mx = fit1(coeffsLimb0(params, dec, ct), wantC)
	line("ScaleDown", a, bb, rms, mx, 1/delta, fmt.Sprintf("÷Δ;L%d scale=2^%.2f", ct.Level(), math.Log2(ct.Scale.Float64())))

	// 3) ModUp(係數 mod q0 應不變)
	if ct, err = b.boot.MyModUp(ct); err != nil {
		return err
	}
	a, bb, rms, mx = fit1(coeffsLimb0(params, dec, ct), wantC)
	line("ModUp", a, bb, rms, mx, 1/delta, fmt.Sprintf("÷Δ(limb0 = mod q0);L%d", ct.Level()))

	// 4) C2S → slot 值 s;取 K·s 的小數部分對 c/q0
	ctReal, _, err := MyC2S_DHManual(params, b.evalC2S, ct, b.preC2S)
	if err != nil {
		return err
	}
	s := decode(ctReal)
	K := float64(b.Cfg.K)
	frac := make([]float64, slots)
	wantF := make([]float64, slots)
	var maxKs float64
	for k := range s {
		ks := K * s[k]
		maxKs = math.Max(maxKs, math.Abs(ks))
		frac[k] = ks - math.Round(ks)
		wantF[k] = wantC[k] / q0
	}
	a, bb, rms, mx = fit1(frac, wantF)
	line("C2S(frac)", a, bb, rms, mx, q0/delta, fmt.Sprintf("×q0/Δ;max|K·s|=%.2f(K=%d);斜率離 1 太遠表示這個對照不成立", maxKs, b.Cfg.K))

	// 5) EvalSine + Relabel → v
	ctSin, inScale, err := b.mod1.MyEvalSine(ctReal)
	if err != nil {
		return err
	}
	out := b.mod1.Step6_Relabel(ctSin, inScale)
	a, bb, rms, mx = fit1(decode(out), v)
	line("EvalSine", a, bb, rms, mx, 1, fmt.Sprintf("值單位;L%d scale=2^%.4f", out.Level(), math.Log2(out.Scale.Float64())))
	return nil
}
