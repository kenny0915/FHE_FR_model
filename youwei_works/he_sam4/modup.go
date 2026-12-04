// ============================================================================
// myboot.go — 手動 ScaleDown + ModUp:補上最後兩塊,從此完全不需要
// bootstrapping.Evaluator(eval)。
// ============================================================================
//
// 【定位】對照 lattigo circuits/ckks/bootstrapping/evaluator.go 的
// ScaleDown / ModUp 逐行實作,但本檔不 import bootstrapping(規則同前:
// circuits/* 只准出現在 verify / main 的對照組)。需要的兩把封裝 key
// (dense→sparse、sparse→dense)以 *rlwe.EvaluationKey 原物件傳入——
// main.go 從 btpParams.GenEvaluationKeys 的 evk 撿:
// evk.EvkDenseToSparse / evk.EvkSparseToDense(key 是資料,不是電路)。
//
// 【ScaleDown 在做什麼】把訊息壓到「q0 的 1/MessageRatio」的刻度:
//  1. 高於需求的 prime 直接 Resize 丟掉(checkMessageRatio 迴圈)
//  2. 整數 × round(scaleUp),Label × 同一數 → 值不變,只是對準格線
//     (slim:StCScaling 已在 StC 預壓,這裡 scaleUp = round(qDiff) = 1,是 no-op)
//  3. 若還有多的 level,RescaleTo 到 q0/ratio
//     輸出:level 0、Label ≈ q0/ratio、整數 m = z·q_def·StCScaling(Trace of Scale 第三站)
//
// 【ModUp 在做什麼】五個動作(Trace of Scale 第四、五站):
//  1. 【封裝】ApplyEvaluationKey(EvkDenseToSparse):把密文換到 h̃=32 的稀疏
//     臨時鑰匙下。原因:ModUp 後環繞計數 |I| 的界 = 秘鑰係數的和,稀疏鑰匙
//     讓 |I| ≤ K−1 = 15 的失敗率壓到 2^-138 —— K=16 這個參數就是靠它成立的。
//  2. 【提升】INTT 回係數域,把 mod q0 的整數「當成有號整數」原封搬進大 Q:
//     c ≥ q0/2 視為負數(centered lift),對每顆新 prime 取 c mod q_i。
//     這一步之後 c = m + q0·I 的 I 現形。
//  3. 【預乘】整數 × round(2^Mod1LogScale/ratio ÷ Label) = 32,
//     Label × 同一比值(浮點!)→ Label 恰好變成 2^(Mod1LogScale−ratio) = 2^50
//     —— 為了 EvalMod Step1 那次 relabel 能精確除 2^ratio。
//  4. 【解封裝】GadgetProductHoisted(EvkSparseToDense):換回正式鑰匙。
//     c1 在 level 0 只有一個 digit,ModUp 後複製到全部 β 個 digit slot
//     再做 hoisted key-switch(這就是原始碼裡那幾個「從 slot 0 往回填」的迴圈)。
//  5. 【Trace】把 X → (N/2^logSlots)·Y^... 的摺疊;full-slot(LogSlots =
//     LogMaxSlots)時 gap=1,是 no-op copy —— slim 走這條。
//
// 【bit-exact 條件】所有整數迴圈(centered lift、BRedAdd、MulScalar)是精確
// 模運算;唯一的取整在 key-switch 內部(lattigo primitive,和它自己一致)與
// round(scaleUp/scalar)(同一條式子)。同 keys(evk 原件)+ 同順序 ⇒ diff = 0。
// 逐字複製的小怪癖也保留:c0 的 centered lift 用 >=、c1(sparse 路徑)用 >;
// NTT/MulScalar 迴圈由高往低、來源永遠是 slot 0(升冪會把 slot 0 汙染)。
//
// 【用法】(main.go;取代 eval.ScaleDown / eval.ModUp)
//
//	myBoot := NewMyBootHelper(params, myCkksEval, MyBootConfig{
//	    LogMessageRatio: LogMessageRatioq,     // 10
//	    Mod1LogScale:    EvalModq,             // 60
//	    LogSlots:        params.LogMaxSlots(), // C2S 的 LogSlots(slim = full)
//	}, evk.EvkDenseToSparse, evk.EvkSparseToDense)
//
//	if myCt, _, err = myBoot.MyScaleDown(myCt); err != nil { panic(err) }
//	if myCt, err = myBoot.MyModUp(myCt); err != nil { panic(err) }
//	// 對照:eval.ScaleDown / eval.ModUp 走 lattigo 鏈 → CompareEvalMod → 0
//
// ============================================================================
package main

import (
	"fmt"
	"math"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// MyBootConfig ScaleDown / ModUp 需要的三個參數(全部已在你的 cfg 體系裡)。
type MyBootConfig struct {
	LogMessageRatio int // log2(q0/|m|)(slim: 10)
	Mod1LogScale    int // EvalMod 工作 scale 的 log2(slim: 60)
	LogSlots        int // C2S 的 LogSlots;slim = params.LogMaxSlots()(→ Trace no-op)
}

// MyBootHelper 綁定 evaluator 與兩把封裝 key(可為 nil = 不做封裝,對照
// bootstrapping 的 EphemeralSecretWeight = 0 情況)。
type MyBootHelper struct {
	params ckks.Parameters
	eval   *ckks.Evaluator
	cfg    MyBootConfig

	EvkDenseToSparse *rlwe.EvaluationKey // evk.EvkDenseToSparse 原物件
	EvkSparseToDense *rlwe.EvaluationKey // evk.EvkSparseToDense 原物件
}

func NewMyBootHelper(params ckks.Parameters, eval *ckks.Evaluator, cfg MyBootConfig,
	evkDtS, evkStD *rlwe.EvaluationKey) *MyBootHelper {
	return &MyBootHelper{params: params, eval: eval, cfg: cfg,
		EvkDenseToSparse: evkDtS, EvkSparseToDense: evkStD}
}

func (h *MyBootHelper) messageRatio() float64 {
	return float64(uint(1 << h.cfg.LogMessageRatio))
}

// myCheckMessageRatio:目前的 Q_level/Scale 是否還「高出需求一顆 prime 以上」
// (對照 bootstrapping 的 checkMessageRatio,含同一個 >-1 判準)。
func myCheckMessageRatio(ct *rlwe.Ciphertext, msgRatio float64, r *ring.Ring) bool {
	level := ct.Level()
	currentMessageRatio := rlwe.NewScale(r.ModulusAtLevel[level])
	currentMessageRatio = currentMessageRatio.Div(ct.Scale)
	return currentMessageRatio.Cmp(rlwe.NewScale(r.SubRings[level].Modulus).Mul(rlwe.NewScale(msgRatio))) > -1
}

// ============================================================================
// MyScaleDown(對照 bootstrapping.Evaluator.ScaleDown,in-place,回傳 errScale)
// ============================================================================
func (h *MyBootHelper) MyScaleDown(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, *rlwe.Scale, error) {

	r := h.params.RingQ()
	msgRatio := h.messageRatio()

	// 1. 丟掉用不到的 prime(整顆截斷,無捨入)
	for ctIn.Level() != 0 && myCheckMessageRatio(ctIn, msgRatio, r) {
		ctIn.Resize(ctIn.Degree(), ctIn.Level()-1)
	}

	// 2. 對準格線:整數與 Label 乘同一個整數(值不變)
	currentMessageRatio := rlwe.NewScale(r.ModulusAtLevel[ctIn.Level()])
	currentMessageRatio = currentMessageRatio.Div(ctIn.Scale)

	targetMessageRatio := rlwe.NewScale(msgRatio)

	scaleUp := currentMessageRatio.Div(targetMessageRatio)

	if scaleUp.Cmp(rlwe.NewScale(0.5)) == -1 {
		return nil, nil, fmt.Errorf("MyScaleDown: initial Q/Scale = %f < 0.5*Q[0]/MessageRatio = %f",
			currentMessageRatio.Float64(), targetMessageRatio.Float64())
	}

	scaleUpBigint := scaleUp.BigInt()

	if err := h.eval.Mul(ctIn, scaleUpBigint, ctIn); err != nil {
		return nil, nil, err
	}

	ctIn.Scale = ctIn.Scale.Mul(rlwe.NewScale(scaleUpBigint))

	// 3. 目標 Label = q0/ratio;還有多的 level 就 RescaleTo 收到位
	targetScale := new(big.Float).SetPrec(256).SetInt(r.ModulusAtLevel[0])
	targetScale.Quo(targetScale, new(big.Float).SetFloat64(msgRatio))

	if ctIn.Level() != 0 {
		if err := h.eval.RescaleTo(ctIn, rlwe.NewScale(targetScale), ctIn); err != nil {
			return nil, nil, err
		}
	}

	// errScale = 實際 Label ÷ 理想 q0/ratio(≈ 1/qDiff 級;呼叫端通常忽略)
	errScale := ctIn.Scale.Div(rlwe.NewScale(targetScale))

	return ctIn, &errScale, nil
}

// ============================================================================
// MyModUp(對照 bootstrapping.Evaluator.ModUp,in-place)
// ============================================================================
func (h *MyBootHelper) MyModUp(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {

	params := h.params

	// ---- 1. 封裝:換到稀疏臨時鑰匙(|I| 的界靠它)----
	if h.EvkDenseToSparse != nil {
		if err := h.eval.ApplyEvaluationKey(ctIn, h.EvkDenseToSparse, ctIn); err != nil {
			return nil, err
		}
	}

	ringQ := params.RingQ().AtLevel(ctIn.Level())
	ringP := params.RingP()

	// ---- 2a. 回係數域(提升是「按整數值」搬,必須離開 NTT)----
	for i := range ctIn.Value {
		ringQ.INTT(ctIn.Value[i], ctIn.Value[i])
	}

	// ---- 2b. 加掛零值的高層 limb ----
	ctIn.Resize(ctIn.Degree(), params.MaxLevel())

	levelQ := params.QCount() - 1
	levelP := params.PCount() - 1

	ringQ = ringQ.AtLevel(levelQ)

	Q := ringQ.ModuliChain()
	P := ringP.ModuliChain()
	q := Q[0]
	BRCQ := ringQ.BRedConstants()
	BRCP := ringP.BRedConstants()

	var coeff, tmp, pos, neg uint64

	N := ringQ.N()

	// ---- 2c. c0 的 centered lift:c ≥ q0/2 視為負數,逐 prime 取 mod ----
	//（此處與 c1 的 > 判準不同是 lattigo 原文如此,逐字保留)
	for j := 0; j < N; j++ {

		coeff = ctIn.Value[0].Coeffs[0][j]
		pos, neg = 1, 0
		if coeff >= (q >> 1) {
			coeff = q - coeff
			pos, neg = 0, 1
		}

		for i := 1; i < levelQ+1; i++ {
			tmp = ring.BRedAdd(coeff, Q[i], BRCQ[i])
			ctIn.Value[0].Coeffs[i][j] = tmp*pos + (Q[i]-tmp)*neg
		}
	}

	if h.EvkSparseToDense != nil {

		// ---- 4 準備:c1 提升到 Q ∪ P,並複製到全部 β 個 digit slot ----
		// (level-0 的多項式對全 level gadget 的「digit 分解」= 每個 digit 都是
		//  同一份 centered lift,所以先填 slot 0 再往回複製)
		beta := params.BaseRNSDecompositionVectorSize(levelQ, levelP)
		ringQPfull := params.RingQP().AtLevel(levelQ, levelP)
		buffDecompQP := make([]ringqp.Poly, beta)
		for i := range buffDecompQP {
			buffDecompQP[i] = ringQPfull.NewPoly()
		}

		for j := 0; j < N; j++ {

			coeff = ctIn.Value[1].Coeffs[0][j]
			pos, neg = 1, 0
			if coeff > (q >> 1) {
				coeff = q - coeff
				pos, neg = 0, 1
			}

			for i := 0; i < levelQ+1; i++ {
				tmp = ring.BRedAdd(coeff, Q[i], BRCQ[i])
				buffDecompQP[0].Q.Coeffs[i][j] = tmp*pos + (Q[i]-tmp)*neg
			}

			for i := 0; i < levelP+1; i++ {
				tmp = ring.BRedAdd(coeff, P[i], BRCP[i])
				buffDecompQP[0].P.Coeffs[i][j] = tmp*pos + (P[i]-tmp)*neg
			}
		}

		// NTT:由高往低,來源固定 slot 0(升冪會先把 slot 0 轉掉 → 壞資料)
		for i := beta - 1; i >= 0; i-- {
			ringQ.NTT(buffDecompQP[0].Q, buffDecompQP[i].Q)
		}
		for i := beta - 1; i >= 0; i-- {
			ringP.NTT(buffDecompQP[0].P, buffDecompQP[i].P)
		}

		ringQ.NTT(ctIn.Value[0], ctIn.Value[0])

		// ---- 3. 預乘:整數 × round(scale),Label × scale(浮點)----
		//  → Label 恰好落在 2^(Mod1LogScale − ratio) = 2^50(整除 relabel 的前提)
		if scale := (math.Exp2(float64(h.cfg.Mod1LogScale)) / h.messageRatio()) / ctIn.Scale.Float64(); scale > 1 {

			scalar := uint64(math.Round(scale))

			for i := beta - 1; i >= 0; i-- {
				ringQ.MulScalar(buffDecompQP[0].Q, scalar, buffDecompQP[i].Q)
			}
			for i := beta - 1; i >= 0; i-- {
				ringP.MulScalar(buffDecompQP[0].P, scalar, buffDecompQP[i].P)
			}

			ringQ.MulScalar(ctIn.Value[0], scalar, ctIn.Value[0])

			ctIn.Scale = ctIn.Scale.Mul(rlwe.NewScale(scale))
		}

		// ---- 4. 解封裝:hoisted key-switch 回正式鑰匙,c0 累加 ----
		ctTmp := &rlwe.Ciphertext{}
		ctTmp.Value = []ring.Poly{ringQ.NewPoly(), ctIn.Value[1]}
		ctTmp.MetaData = ctIn.MetaData

		h.eval.GadgetProductHoisted(levelQ, buffDecompQP, &h.EvkSparseToDense.GadgetCiphertext, ctTmp)
		ringQ.Add(ctIn.Value[0], ctTmp.Value[0], ctIn.Value[0])

	} else {

		// 無封裝路徑:c1 直接原地提升(判準是 >=,照原文)
		for j := 0; j < N; j++ {

			coeff = ctIn.Value[1].Coeffs[0][j]
			pos, neg = 1, 0
			if coeff >= (q >> 1) {
				coeff = q - coeff
				pos, neg = 0, 1
			}

			for i := 1; i < levelQ+1; i++ {
				tmp = ring.BRedAdd(coeff, Q[i], BRCQ[i])
				ctIn.Value[1].Coeffs[i][j] = tmp*pos + (Q[i]-tmp)*neg
			}
		}

		ringQ.NTT(ctIn.Value[0], ctIn.Value[0])
		ringQ.NTT(ctIn.Value[1], ctIn.Value[1])

		if scale := (math.Exp2(float64(h.cfg.Mod1LogScale)) / h.messageRatio()) / ctIn.Scale.Float64(); scale > 1 {

			scalar := uint64(math.Round(scale))

			ringQ.MulScalar(ctIn.Value[0], scalar, ctIn.Value[0])
			ringQ.MulScalar(ctIn.Value[1], scalar, ctIn.Value[1])

			ctIn.Scale = ctIn.Scale.Mul(rlwe.NewScale(scale))
		}
	}

	// ---- 5. Trace(SubSum):full-slot(LogSlots = LogMaxSlots)時 gap = 1,
	//      Trace 內部直接 no-op;非 full-slot 需要對應的 galois keys ----
	return ctIn, h.eval.Trace(ctIn, h.cfg.LogSlots, ctIn)
}

// ============================================================================
// GenMyEncapsulationKeys — 自產 ModUp 的兩把封裝 key
// (對照 bootstrapping/keys.go 的 genEncapsulationEvaluationKeysNew:
//
//	稀疏臨時鑰匙用「只含 q0、p0」的迷你參數生成,Hamming weight = h̃)
//
// 有了它,main.go 就完全不需要 btpParams.GenEvaluationKeys:
//
//	rlk    := kgen.GenRelinearizationKeyNew(sk)          // EvalMod 用
//	myEvk  := rlwe.NewMemEvaluationKeySet(rlk)           // rotation key 由各 evaluator 自產
//	dtS, stD := GenMyEncapsulationKeys(params, sk, 32)   // ModUp 封裝用(h̃ = 32)
//
// ============================================================================
func GenMyEncapsulationKeys(params ckks.Parameters, skDense *rlwe.SecretKey, h int) (evkDtS, evkStD *rlwe.EvaluationKey) {

	if h == 0 {
		return nil, nil // 不封裝(對照 EphemeralSecretWeight = 0)
	}

	if h < 0 || h > params.N() || params.PCount() == 0 {
		panic("invalid encapsulation weight or missing P basis")
	}

	paramsSparse, err := rlwe.NewParametersFromLiteral(rlwe.ParametersLiteral{
		LogN: params.LogN(),
		Q:    params.Q()[:1],
		P:    params.P()[:1],
	})
	if err != nil {
		panic(err)
	}

	kgenSparse := rlwe.NewKeyGenerator(paramsSparse)
	skSparse := kgenSparse.GenSecretKeyWithHammingWeightNew(h)
	return genRestrictedEncapsulationKeys(params, paramsSparse, skDense, skSparse)
}

// Both generator and output secret must have exactly Q0/P0 for DtS.
// A full generator with a Q0-only output secret leaks the main secret.
// StD can use the full generator: its output secret is full-basis.
func genRestrictedEncapsulationKeys(params ckks.Parameters, sparse rlwe.Parameters, skDense, skSparse *rlwe.SecretKey) (dtS, stD *rlwe.EvaluationKey) {
	if sparse.N() != params.N() || len(sparse.Q()) != 1 || len(sparse.P()) != 1 || sparse.Q()[0] != params.Q()[0] || sparse.P()[0] != params.P()[0] || skSparse.LevelQ() != 0 || skSparse.LevelP() != 0 || skDense.LevelQ() != params.MaxLevel() || skDense.LevelP() != params.MaxLevelP() {
		panic("encapsulation secret/generator basis mismatch")
	}
	dtS = rlwe.NewKeyGenerator(sparse).GenEvaluationKeyNew(skDense, skSparse)
	stD = rlwe.NewKeyGenerator(params).GenEvaluationKeyNew(skSparse, skDense)
	if dtS.LevelQ() != 0 || dtS.LevelP() != 0 || stD.LevelQ() != params.MaxLevel() || stD.LevelP() != params.MaxLevelP() {
		panic("unexpected encapsulation evaluation-key levels")
	}
	return
}
