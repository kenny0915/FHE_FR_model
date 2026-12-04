// ============================================================================
// mys2c.go — 手動 SlotsToCoeffs(StC),double-hoisting 全自製版(不用 lintrans)
// ============================================================================
//
// 【定位】BSGS 排程、對角線的 giant 預旋轉與編碼、QP 基底累加、ModDown 擺位、
// giant rotation —— 全部寫在這個檔案裡,從上往下線性可讀。
// 只有「單一運算」層級借用 lattigo 的 primitive,一一對應 cost 表的 row:
//
//	DecomposeNTT             ← ① Decompose / ModUp(RNS 拆 digit + ModUp)
//	AutomorphismHoistedLazy  ← ② baby Permute(hoisted,輸出留在 QP)
//	ringQP 逐點乘加 / GadgetProductLazy ← ③ MultSum
//	ModDownQPtoQNTT          ← ④ ModDown
//
// 【逐 bit 相等的原理】FHE 評估裡只有「取整」不可交換:本檔把取整的位置擺得和
// lattigo 完全相同(每個 giant 群對 c1 內和一次 ModDown + 最後對輸出各一次),
// 其餘全是精確模運算(乘加順序、lazy 與否都不改變 mod q 的值)。
// 所以同設定 + 同 keys(evk 原物件)時 diff = 0。
//
// 【數學】(verify_consts.go 已驗證常數逐 bit 等於 lattigo GenMatrices)
//
//	StC 矩陣 A[i][j] = c·ζ^(rot_i·bitrev(j) mod 4n),rot_i = 5^i,ζ = e^{iπ/(2n)}
//	radix-2 因子化 A = S^(n/2)@…@S^(1);S^(m) 的 twiddle w_i = ζ^((n/(2m))·5^i mod 4n)
//	level-collapsing:S_i = 連續 k_i 個基本 stage 的積(對角線卷積)
//	BSGS(d = g + b,g = N1⌊d/N1⌋,b = d mod N1):
//	  out = Σ_g rot_g( Σ_b enc(rot_{-g}(diag_{g+b})) ⊙ rot_b(ct) )
//
// 【用法】
//
//	pre, err := PrepareS2C(params, encoder, cfg, len(cfg.Ks))   // setup 一次
//	myEval := NewS2CEvaluatorDH(params, sk, pre, evk)           // keys:撿 evk 原物件
//	myCt, err := MyS2C_DHManual(params, myEval, ctCopy, pre)    // 評估(可重複)
//	CompareS2C(params, decryptor, myCt, ciphertext)             // 同設定 → 0.0
//
// ============================================================================
package main

import (
	"fmt"
	"math/big"
	"sort"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// S2CConfig:一組 cfg 完全決定 StC 的計算(對角線、分層、BSGS 計畫)。
type S2CConfig struct {
	Ks      []int   // (k_1..k_d):level-collapsing 分組,S_1 = 最細(m=1 起)先作用
	N1s     []int   // 每個 stage 的 BSGS baby 維度 n1(2 的冪)
	Scaling float64 // 摺進矩陣的總乘法常數(> 0;slim = 2^(45+10-60) = 2^-5)
}

// ---------------------------------------------------------------------------
// Part 1:bignum 複數工具(高精度是「常數逐 bit 相等」的前提)
// ---------------------------------------------------------------------------

func newC(prec uint) *bignum.Complex {
	return &bignum.Complex{new(big.Float).SetPrec(prec), new(big.Float).SetPrec(prec)}
}

func mulC(a, b *bignum.Complex, prec uint) *bignum.Complex { // (a0b0−a1b1, a0b1+a1b0)
	out := newC(prec)
	t0 := new(big.Float).SetPrec(prec).Mul(a[0], b[0])
	t1 := new(big.Float).SetPrec(prec).Mul(a[1], b[1])
	out[0].Sub(t0, t1)
	t0.Mul(a[0], b[1])
	t1.Mul(a[1], b[0])
	out[1].Add(t0, t1)
	return out
}

func addCInPlace(dst, a *bignum.Complex) {
	dst[0].Add(dst[0], a[0])
	dst[1].Add(dst[1], a[1])
}

func zeroVec(n int, prec uint) []*bignum.Complex {
	v := make([]*bignum.Complex, n)
	for i := range v {
		v[i] = newC(prec)
	}
	return v
}

// ---------------------------------------------------------------------------
// Part 2:對角線生成(map[offset] -> 長度 n 向量;diag_d[t] = 第 t 列第 (t+d)%n 行)
// ---------------------------------------------------------------------------

// elemStageDiagsBig:基本 butterfly 因子 S^(m)(m = 2^t)的對角線 {0, +m, −m}。
// roots = ckks.GetRootsBigComplex(4n, prec):與 lattigo 同一張根表 ⇒ twiddle 連
// 最後一個 bit 都相同。
func elemStageDiagsBig(logn, t int, roots []*bignum.Complex, prec uint) map[int][]*bignum.Complex {
	n := 1 << logn
	m := 1 << t
	fourN := 4 * n
	diags := map[int][]*bignum.Complex{}
	get := func(off int) []*bignum.Complex {
		off = ((off % n) + n) % n
		if _, ok := diags[off]; !ok {
			diags[off] = zeroVec(n, prec)
		}
		return diags[off]
	}
	one := newC(prec)
	one[0].SetFloat64(1)

	w := make([]*bignum.Complex, m)
	negw := make([]*bignum.Complex, m)
	p5 := 1
	for i := 0; i < m; i++ {
		e := (n / (2 * m) * p5) % fourN
		w[i] = roots[e]
		negw[i] = newC(prec)
		negw[i][0].Neg(w[i][0])
		negw[i][1].Neg(w[i][1])
		p5 = p5 * 5 % fourN
	}
	d0, dp, dm := get(0), get(m), get(n-m) // m = n/2 時 ±m 同一條 → 自動折疊
	for b := 0; b < n/(2*m); b++ {
		base := 2 * m * b
		for i := 0; i < m; i++ {
			addCInPlace(d0[base+i], one)       // 上半列 diag 0:+1
			addCInPlace(dp[base+i], w[i])      // 上半列 diag +m:w_i
			addCInPlace(dm[base+m+i], one)     // 下半列 diag −m:+1
			addCInPlace(d0[base+m+i], negw[i]) // 下半列 diag 0:−w_i
		}
	}
	return diags
}

// composeDiagsBig:對角線卷積 C = A·B(A 後作用):
//
//	C_d[t] = Σ_{d1+d2≡d} A_{d1}[t]·B_{d2}[(t+d1) mod n]
func composeDiagsBig(A, B map[int][]*bignum.Complex, n int, prec uint) map[int][]*bignum.Complex {
	C := map[int][]*bignum.Complex{}
	for d1, va := range A {
		for d2, vb := range B {
			off := (d1 + d2) % n
			vc, ok := C[off]
			if !ok {
				vc = zeroVec(n, prec)
				C[off] = vc
			}
			for t := 0; t < n; t++ {
				addCInPlace(vc[t], mulC(va[t], vb[(t+d1)%n], prec))
			}
		}
	}
	return C
}

// StageDiagsBig:S_i = 基本 stage [K_{i-1}, K_i) 的積,再乘 scaling^(1/d)
// (bignum.Pow 與 lattigo dft.go 同款攤分)
func StageDiagsBig(params ckks.Parameters, cfg S2CConfig, i int) map[int][]*bignum.Complex {
	logn := params.LogMaxSlots()
	n := 1 << logn
	prec := params.EncodingPrecision()
	roots := ckks.GetRootsBigComplex(n<<2, prec)

	start := 0
	for _, k := range cfg.Ks[:i-1] {
		start += k
	}
	diags := elemStageDiagsBig(logn, start, roots, prec)
	for t := start + 1; t < start+cfg.Ks[i-1]; t++ {
		diags = composeDiagsBig(elemStageDiagsBig(logn, t, roots, prec), diags, n, prec)
	}

	if cfg.Scaling <= 0 {
		panic(fmt.Sprintf("S2CConfig.Scaling = %v:必須是正的乘法常數(如 2^-5),不是 log2 指數", cfg.Scaling))
	}
	scaling := new(big.Float).SetPrec(prec).SetFloat64(cfg.Scaling)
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
// Part 3:BSGS 索引(d = g + b;g = giant、b = baby)
// ---------------------------------------------------------------------------

// myBSGSIndex:index[g] = 該 giant 群的 baby 清單(升冪);giants/babies 為去重
// 升冪清單(含 0,取 key 時跳過 0)。
func myBSGSIndex(diags []int, slots, N1 int) (index map[int][]int, giants, babies []int) {
	index = map[int][]int{}
	gset, bset := map[int]bool{}, map[int]bool{}
	for _, d := range diags {
		d &= slots - 1
		b := d & (N1 - 1) // N1 為 2 的冪 → d mod N1
		g := d - b
		index[g] = append(index[g], b)
		gset[g] = true
		bset[b] = true
	}
	for g := range gset {
		giants = append(giants, g)
	}
	for b := range bset {
		babies = append(babies, b)
	}
	sort.Ints(giants)
	sort.Ints(babies)
	return
}

// ---------------------------------------------------------------------------
// Part 4:預計算(硬體上 = 離線常數;lattigo 是在 NewEvaluator 時做)
// ---------------------------------------------------------------------------

type S2CStage struct {
	N1       int
	LevelQ   int                 // 編碼 level(dft 慣例:所有 stage 同 = startLevel)
	LevelP   int                 // = params.MaxLevelP()
	Scale    rlwe.Scale          // 這層明文 scale(= 該 stage 要吃的 prime)
	MetaData *rlwe.MetaData      // Embed 用:IsBatched + IsNTT + IsMontgomery
	Index    map[int][]int       // giant g -> baby 清單
	Giants   []int               // 升冪(含 0)
	Babies   []int               // 升冪(含 0)
	Vec      map[int]ringqp.Poly // diag offset -> 編碼後明文(已 rot_{-g}、NTT、Montgomery、Q∪P)
}

type S2CPrecomp struct {
	Cfg        S2CConfig
	StartLevel int
	Stages     []*S2CStage
}

// rotateIntoBig:out[t] = v[(t+rot) mod n](向左旋 rot 格)
func rotateIntoBig(v []*bignum.Complex, rot int, out []*bignum.Complex) {
	n := len(v)
	rot = ((rot % n) + n) % n
	copy(out, v[rot:])
	copy(out[n-rot:], v[:rot])
}

// PrepareS2C:生成 + 編碼所有 stage 的對角線明文(一次)。
// 同一 giant 群的對角線 g+b 先整條旋 rot = −g(配合評估時「先乘後 giant 旋轉」),
// 再 Embed 成 NTT+Montgomery、Q 和 P limb 都有(MultSum 在 QP 基底做,
// 這就是 DH 讓 pt 多付 P limb EMA 的原因)。
func PrepareS2C(params ckks.Parameters, ecd *ckks.Encoder, cfg S2CConfig,
	startLevel int) (*S2CPrecomp, error) {

	if len(cfg.Ks) != len(cfg.N1s) {
		return nil, fmt.Errorf("len(Ks)=%d != len(N1s)=%d", len(cfg.Ks), len(cfg.N1s))
	}
	cols := params.MaxSlots()
	levelP := params.MaxLevelP()
	ringQP := params.RingQP().AtLevel(startLevel, levelP)

	pre := &S2CPrecomp{Cfg: cfg, StartLevel: startLevel}
	buf := zeroVec(cols, params.EncodingPrecision())

	for i := 1; i <= len(cfg.Ks); i++ {

		diags := StageDiagsBig(params, cfg, i)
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

// ---------------------------------------------------------------------------
// Part 5:rotation keys
// ---------------------------------------------------------------------------

// NewS2CEvaluatorDH:rotation key 是「帶新鮮隨機數的密文」,同 sk 重生兩次 bit
// 不同 —— 要逐 bit 重現 lattigo 就必須撿 evk 的原物件;缺的才用 sk 補生。
func NewS2CEvaluatorDH(params ckks.Parameters, sk *rlwe.SecretKey, pre *S2CPrecomp,
	reuse rlwe.EvaluationKeySet) *ckks.Evaluator {

	set := map[uint64]bool{}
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

// ---------------------------------------------------------------------------
// Part 6:評估本體
// ---------------------------------------------------------------------------

func MyS2C_DHManual(params ckks.Parameters, ckksEval *ckks.Evaluator,
	ctIn *rlwe.Ciphertext, pre *S2CPrecomp) (*rlwe.Ciphertext, error) {

	ct := ctIn.CopyNew()

	for _, st := range pre.Stages {

		levelQ := ct.Level()
		levelP := st.LevelP

		// ① Decompose / ModUp:c1 拆成 β 個 digit、ModUp 到 Q∪P、NTT 域。
		//    每 stage 一次,所有 baby 共用(1st hoisting)。
		beta := params.BaseRNSDecompositionVectorSize(levelQ, levelP)
		ringQPd := params.RingQP().AtLevel(levelQ, levelP)
		buffDecompQP := make([]ringqp.Poly, beta)
		for j := range buffDecompQP {
			buffDecompQP[j] = ringQPd.NewPoly()
		}
		ckksEval.DecomposeNTT(levelQ, levelP, levelP+1, ct.Value[1], ct.IsNTT, buffDecompQP)

		// ② baby Permute(hoisted lazy):digit ⊙ galois key 累加 + index 重排,
		//    結果留在 QP 基底(不 ModDown = 2nd hoisting)。evk streaming 的大頭。
		ctPreRot := map[int]*rlwe.Element[ringqp.Poly]{}
		for _, b := range st.Babies {
			if b == 0 {
				continue
			}
			el := rlwe.NewElementExtended(params, 1, levelQ, levelP)
			if err := ckksEval.AutomorphismHoistedLazy(levelQ, ct, buffDecompQP,
				params.GaloisElement(b), el); err != nil {
				return nil, fmt.Errorf("AutomorphismHoistedLazy(baby %d): %w", b, err)
			}
			ctPreRot[b] = el
		}

		// ③+④ 自己寫的 BSGS 雙層迴圈
		out := ckks.NewCiphertext(params, 1, levelQ)
		if err := myBSGS(params, ckksEval, ct, st, ctPreRot, out); err != nil {
			return nil, err
		}

		// ⑤ Rescale:吃掉這個 stage 的 prime,scale 回到輸入值
		if err := ckksEval.Rescale(out, out); err != nil {
			return nil, err
		}
		ct = out
	}

	//ct.IsBatched = false
	return ct, nil
}

// myBSGS —— BSGS 雙層迴圈,直接照公式寫:
//
//	out = Σ_g rot_g( Σ_b pt_{g,b} ⊙ baby_b(ct) )
//
// 取整(不可交換的運算)只發生在三種位置,和 lattigo 完全相同:
//
//	(a) 每個 g≠0 群:c1 內和 ModDown 一次(giant key-switch 前)
//	(b) 收尾:輸出累加器 c0、c1 各 ModDown 一次(把一路帶著的 P 除掉)
//
// 其餘(逐點乘加、permutation、跨群加總)都是精確模運算,順序不影響數值,
// 所以這個「自己的寫法」與 lattigo 逐 bit 等價 —— 同設定 + 同 keys 時 diff = 0。
//
// 細節:b=0 的 baby 不經 key-switch(就是 ct 本身),但其他項都帶著 P 的因子
// (galois key 是 P-scaled),所以先把 ct 乘 P 對齊,最後再一起除回來。
func myBSGS(params ckks.Parameters, eval *ckks.Evaluator, ctIn *rlwe.Ciphertext,
	st *S2CStage, ctPreRot map[int]*rlwe.Element[ringqp.Poly],
	opOut *rlwe.Ciphertext) error {

	*opOut.MetaData = *ctIn.MetaData
	opOut.Scale = opOut.Scale.Mul(st.Scale) // 乘了明文 → scale 乘上去(之後 Rescale 除掉)

	levelQ := opOut.Level()
	if l := ctIn.Level(); l < levelQ {
		levelQ = l
	}
	if st.LevelQ < levelQ {
		levelQ = st.LevelQ
	}
	levelP := st.LevelP

	ringQP := params.RingQP().AtLevel(levelQ, levelP)
	ringQ := ringQP.RingQ
	ringP := ringQP.RingP
	opOut.Resize(opOut.Degree(), levelQ)

	// b=0 的 baby:P·ct(對齊 QP 元素的 scale)
	ctP0 := ringQ.NewPoly()
	ctP1 := ringQ.NewPoly()
	ctP0.CopyLvl(levelQ, ctIn.Value[0])
	ctP1.CopyLvl(levelQ, ctIn.Value[1])
	ringQ.MulScalarBigint(ctP0, ringP.ModulusAtLevel[levelP], ctP0)
	ringQ.MulScalarBigint(ctP1, ringP.ModulusAtLevel[levelP], ctP1)

	inner0, inner1 := ringQP.NewPoly(), ringQP.NewPoly() // giant 群內和(QP)
	rot0, rot1 := ringQP.NewPoly(), ringQP.NewPoly()     // giant 旋轉後(QP)
	acc0, acc1 := ringQP.NewPoly(), ringQP.NewPoly()     // 輸出累加器(QP)
	ksOut := &rlwe.Element[ringqp.Poly]{}                // giant key-switch 的輸出(QP)
	ksOut.Value = []ringqp.Poly{ringQP.NewPoly(), ringQP.NewPoly()}
	ksOut.MetaData = &rlwe.MetaData{}
	ksOut.IsNTT = true

	// ======================= OUTER LOOP:giant 群 =======================
	for _, g := range st.Giants {

		// ---------------- INNER LOOP:③ MultSum ----------------
		// inner = Σ_b pt_{g,b} ⊙ baby_b:純 QP 逐點乘加,零 NTT、零取整
		inner0.Q.Zero()
		inner0.P.Zero()
		inner1.Q.Zero()
		inner1.P.Zero()
		for _, b := range st.Index[g] {
			pt := st.Vec[g+b]
			if b == 0 {
				// baby 0 = ct 本身(已乘 P;只有 Q 部分)
				ringQ.MulCoeffsMontgomeryThenAdd(pt.Q, ctP0, inner0.Q)
				ringQ.MulCoeffsMontgomeryThenAdd(pt.Q, ctP1, inner1.Q)
			} else {
				ringQP.MulCoeffsMontgomeryThenAdd(pt, ctPreRot[b].Value[0], inner0)
				ringQP.MulCoeffsMontgomeryThenAdd(pt, ctPreRot[b].Value[1], inner1)
			}
		}

		if g == 0 {
			// giant 0 不用旋轉,直接併進輸出累加器
			ringQP.Add(acc0, inner0, acc0)
			ringQP.Add(acc1, inner1, acc1)
			continue
		}

		// ---------------- ④ 這一群唯一的一次取整 ----------------
		// c1 內和從 QP 除 P 回 Q(giant 的 key-switch 要吃 Q 域的 c1)
		eval.ModDownQPtoQNTT(levelQ, levelP, inner1.Q, inner1.P, inner1.Q)

		// ---------------- giant 的 key-switch + permutation ----------------
		galEl := params.GaloisElement(g)
		evk, err := eval.CheckAndGetGaloisKey(galEl)
		if err != nil {
			return fmt.Errorf("CheckAndGetGaloisKey(giant %d): %w", g, err)
		}
		// GadgetProductLazy:inner1 ⊙ giant key,輸出留在 QP(延後除 P 到收尾)
		if err := eval.GadgetProductLazy(levelQ, inner1.Q, &evk.GadgetCiphertext, ksOut); err != nil {
			return fmt.Errorf("GadgetProductLazy(giant %d): %w", g, err)
		}
		// c0 分量:內和直接併進 key-switch 輸出的 c0
		ringQP.Add(ksOut.Value[0], inner0, ksOut.Value[0])

		// giant permutation(NTT 域的 index 重排,精確運算)後併進輸出累加器
		idx := eval.AutomorphismIndex(galEl)
		ringQP.AutomorphismNTTWithIndex(ksOut.Value[0], idx, rot0)
		ringQP.AutomorphismNTTWithIndex(ksOut.Value[1], idx, rot1)
		ringQP.Add(acc0, rot0, acc0)
		ringQP.Add(acc1, rot1, acc1)
	}

	// ---------------- 收尾:把一路帶著的 P 因子除掉(各一次取整)----------------
	eval.ModDownQPtoQNTT(levelQ, levelP, acc0.Q, acc0.P, opOut.Value[0])
	eval.ModDownQPtoQNTT(levelQ, levelP, acc1.Q, acc1.P, opOut.Value[1])

	return nil
}
