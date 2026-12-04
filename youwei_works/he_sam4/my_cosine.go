// my_cosine.go — Han–Ki 離散 cos 近似(CosDiscrete)係數產生器,自己的實作
//
// 演算法出處:Han & Ki, "Better Bootstrapping for Approximate Homomorphic
// Encryption"(CT-RSA 2020, eprint 2019/688),原始 C++:
// github.com/DohyeongKi/better-homomorphic-sine-evaluation
//
// 【bit-exact 注意】這裡的目標是跟 lattigo utils/cosine 產生「逐 bit 相同」的
// 256-bit 係數,所以三個函式(myGenDegrees / myGenNodes / myCosSolve)的
// big.Float 運算「順序」與「精度配置」都刻意跟參考實作一字不差——
// 包括哪些變數用 256-bit(bignum.NewFloat(·, 256))、哪些用 new(big.Float)
// (零值,精度由第一次運算的運算元決定)、哪些用 SetInt64(precision 64)。
// big.Float 的捨入取決於接收者精度,亂改看似無害的寫法會讓尾巴的 bit 跑掉。
// 驗證:verify_evalmod.go 的 VerifyMyMod1Params 會把 31 個係數跟 mod1 lib
// 逐一 Cmp,必須全部 == 0。
//
// 數學結構(對照 mod1_quant.py 的 Python 版):
//  1. myGenDegrees:把總次數 degree 依「各整數 strip 的誤差上界」貪婪分配到
//     K 個 strip(強制 deg[0] 偶數的處理在 genNodes),回傳每 strip 節點數。
//  2. myGenNodes:每個 strip i ∈ {±1..±(K−1)} 放 deg[i] 個 Chebyshev 節點
//     i ± cos(πj/deg)·(1/dev),中央 strip 對稱放;並算 y = f(node),
//     f(x) = cos(2π(x−1/4)/2^r)。
//  3. myCosSolve:Newton 差商內插 → 在 [−K/2^r, K/2^r] 的 totdeg 個 Chebyshev
//     取樣點重取值 → 解上三角線性系統(部分選主元),轉成 Chebyshev 基底係數。
//
// 回傳 totdeg 個 *big.Float 係數(Chebyshev 基底,變數 u = x/(K/2^r));
// 之後 evalmod.go 會做偶次項篩選 + sqrt2pi 摺入。
package main

import (
	"math"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

const myCosEncodingPrecision = uint(256)

var (
	myLog2TwoPi = math.Log2(2 * math.Pi)
	myAQuarter  = bignum.NewFloat(0.25, myCosEncodingPrecision)
	myPi        = bignum.Pi(myCosEncodingPrecision)
)

// MyApproximateCos 計算 cos(2πx/2^scnum) 在 [-K,K] 上、以整數 strip(寬 ±1/dev)
// 為節點區的 Chebyshev 基底近似,次數 degree。dev = 2^LogMessageRatio。
func MyApproximateCos(K, degree int, dev float64, scnum int) []*big.Float {

	// 各 strip 的節點數配額與總次數
	deg, totdeg := myGenDegrees(degree, K, dev)

	// 產生節點與函數值
	nodes, y := myGenNodes(deg, dev, totdeg, K, scnum)

	// 解線性系統,回傳 Chebyshev 係數
	return myCosSolve(totdeg, K, scnum, nodes, y)[:totdeg]
}

// y = cos(2π(x − 0.25)/r)。注意:會就地修改 x(跟參考實作相同的副作用)。
func myCos2PiXMinusQuarterOverR(x, r *big.Float) (y *big.Float) {
	y = bignum.NewFloat(2.0, myCosEncodingPrecision)
	y.Mul(y, myPi)

	x.Sub(x, myAQuarter)
	x.Quo(x, r)

	y.Mul(y, x)

	return bignum.Cos(y)
}

func myMaxIndex(array []float64) (maxind int) {
	max := array[0]
	for i := 1; i < len(array); i++ {
		if array[i] > max {
			maxind = i
			max = array[i]
		}
	}
	return
}

// myGenDegrees:貪婪分配每個 strip 的節點數,使誤差上界(log2 域)最平衡。
// 全程 float64(跟參考實作一致——這段只決定「整數配額」,不影響係數精度)。
func myGenDegrees(degree, K int, dev float64) ([]int, int) {

	var degbdd = degree + 1
	var totdeg = 2*K - 1
	var err = 1.0 / dev

	var deg = make([]int, K)
	for i := 0; i < K; i++ {
		deg[i] = 1
	}

	var bdd = make([]float64, K)
	var temp = float64(0)
	for i := 1; i <= (2*K - 1); i++ {
		temp -= math.Log2(float64(i))
	}
	temp += (2*float64(K) - 1) * myLog2TwoPi
	temp += math.Log2(err)

	for i := 0; i < K; i++ {
		bdd[i] = temp
		for j := 1; j <= K-1-i; j++ {
			bdd[i] += math.Log2(float64(j) + err)
		}
		for j := 1; j <= K-1+i; j++ {
			bdd[i] += math.Log2(float64(j) + err)
		}
	}

	var maxiter = 200
	for iter := 0; iter < maxiter; iter++ {
		if totdeg >= degbdd {
			break
		}
		var maxi = myMaxIndex(bdd)

		if maxi != 0 {
			// 非中央 strip:一次加一對節點(±i 對稱),totdeg += 2
			if totdeg+2 > degbdd {
				break
			}

			for i := 0; i < K; i++ {
				bdd[i] -= math.Log2(float64(totdeg + 1))
				bdd[i] -= math.Log2(float64(totdeg + 2))
				bdd[i] += 2.0 * myLog2TwoPi

				if i != maxi {
					bdd[i] += math.Log2(math.Abs(float64(i-maxi)) + err)
					bdd[i] += math.Log2(float64(i+maxi) + err)
				} else {
					bdd[i] += math.Log2(err) - 1.0
					bdd[i] += math.Log2(2.0*float64(i) + err)
				}
			}

			totdeg += 2
		} else {
			// 中央 strip:一次加一個節點
			bdd[0] -= math.Log2(float64(totdeg + 1))
			bdd[0] += math.Log2(err) - 1.0
			bdd[0] += myLog2TwoPi
			for i := 1; i < K; i++ {
				bdd[i] -= math.Log2(float64(totdeg + 1))
				bdd[i] += myLog2TwoPi
				bdd[i] += math.Log2(float64(i) + err)
			}

			totdeg++
		}

		deg[maxi]++
	}

	return deg, totdeg
}

// myGenNodes:依配額在每個 strip 產生節點(256-bit),並求 y = f(node)。
func myGenNodes(deg []int, dev float64, totdeg, K, scnum int) ([]*big.Float, []*big.Float) {

	var scfac = bignum.NewFloat(1<<scnum, myCosEncodingPrecision)

	// strip 半寬 1/dev
	var intersize = bignum.NewFloat(1.0/dev, myCosEncodingPrecision)

	var nodes = make([]*big.Float, totdeg)
	for i := range nodes {
		nodes[i] = bignum.NewFloat(0, myCosEncodingPrecision)
	}

	// deg[0] 為奇數時預留中央 0 節點的位置(index 0 保持 0)
	var cnt int
	if deg[0]%2 != 0 {
		cnt++
	}

	// 外圍 strips:[±(K−1)] ... [±1]
	tmp := new(big.Float)
	for i := K - 1; i > 0; i-- {

		twodegi := bignum.NewFloat(2*deg[i], myCosEncodingPrecision)
		iF := bignum.NewFloat(i, myCosEncodingPrecision)

		for j := 0; j < deg[i]; j++ {

			tmp.Mul(myPi, new(big.Float).SetInt64(int64((2 * j))))
			tmp.Quo(tmp, twodegi)
			tmp.Mul(bignum.Cos(tmp), intersize)

			//  i + cos(π·2j/(2·deg[i]))·(1/dev)
			nodes[cnt].Add(iF, tmp)
			cnt++

			// −i − cos(π·2j/(2·deg[i]))·(1/dev)
			nodes[cnt].Neg(nodes[cnt-1])
			cnt++
		}
	}

	// 中央 strip [±nodes]
	twodegi := new(big.Float).SetInt64(int64(2 * deg[0]))
	for j := 0; j < deg[0]/2; j++ {

		tmp.Mul(myPi, new(big.Float).SetInt64(int64((2 * j))))
		tmp.Quo(tmp, twodegi)
		tmp.Mul(bignum.Cos(tmp), intersize)

		nodes[cnt].Set(tmp)
		cnt++

		nodes[cnt].Neg(nodes[cnt-1])
		cnt++
	}

	// y[i] = cos(2π(node−1/4)/2^r)(注意會就地平移 nodes[i],與參考實作相同)
	var y = make([]*big.Float, totdeg)
	for i := 0; i < totdeg; i++ {
		y[i] = myCos2PiXMinusQuarterOverR(nodes[i], scfac)
	}

	return nodes, y
}

// myCosSolve:Newton 差商 → Chebyshev 取樣 → 上三角系統求解(部分選主元)。
func myCosSolve(totdeg, K, scnum int, nodes, y []*big.Float) []*big.Float {

	scfac := bignum.NewFloat(float64(int(1<<scnum)), myCosEncodingPrecision)

	tmp := new(big.Float)

	// Newton 差商表(就地):y[i] ← (y[i+1]−y[i]) / (nodes[i+j]−nodes[i])
	for j := 1; j < totdeg; j++ {
		for i := 0; i < totdeg-j; i++ {
			y[i].Sub(y[i+1], y[i])
			tmp.Sub(nodes[i+j], nodes[i])
			y[i].Quo(y[i], tmp)
		}
	}

	totdeg++

	// Chebyshev 取樣點 x[i] = (K/2^r)·cos(πi/(totdeg−1))
	var x = make([]*big.Float, totdeg)
	for i := 0; i < totdeg; i++ {
		x[i] = bignum.NewFloat(float64(K), myCosEncodingPrecision)
		x[i].Quo(x[i], scfac)
		tmp.Mul(new(big.Float).SetInt64(int64(i)), myPi)
		tmp.Quo(tmp, new(big.Float).SetInt64(int64(totdeg-1)))
		x[i].Mul(x[i], bignum.Cos(tmp))
	}

	// 在取樣點展開 Newton 形式:p[i] = N(x[i])
	var p = make([]*big.Float, totdeg)
	for i := 0; i < totdeg; i++ {
		p[i] = new(big.Float).Set(y[0])
		for j := 1; j < totdeg-1; j++ {
			tmp.Sub(x[i], nodes[j])
			p[i].Mul(p[i], tmp)
			p[i].Add(p[i], y[j])
		}
	}

	// 建 T[i][j] = T_j(x[i]/(K/2^r))(Chebyshev 遞迴)
	var T = make([][]*big.Float, totdeg)
	for i := 0; i < totdeg; i++ {
		T[i] = make([]*big.Float, totdeg)
	}

	KBig := new(big.Float).SetInt64(int64(K))

	for i := 0; i < totdeg; i++ {

		T[i][0] = bignum.NewFloat(1.0, myCosEncodingPrecision)
		T[i][1] = new(big.Float).Set(x[i])

		tmp.Quo(KBig, scfac)
		T[i][1].Quo(T[i][1], tmp)

		for j := 2; j < totdeg; j++ {
			T[i][j] = bignum.NewFloat(2.0, myCosEncodingPrecision)

			tmp.Quo(KBig, scfac)
			tmp.Quo(x[i], tmp)
			T[i][j].Mul(T[i][j], tmp)
			T[i][j].Mul(T[i][j], T[i][j-1])
			T[i][j].Sub(T[i][j], T[i][j-2])
		}
	}

	// 高斯消去(部分選主元,順序與參考實作完全一致)
	var maxabs = new(big.Float)
	var maxindex int
	for i := 0; i < totdeg-1; i++ {

		maxabs.Abs(T[i][i])
		maxindex = i
		for j := i + 1; j < totdeg; j++ {
			tmp.Abs(T[j][i])
			if tmp.Cmp(maxabs) == 1 {
				maxabs.Abs(T[j][i])
				maxindex = j
			}
		}

		if i != maxindex {
			for j := i; j < totdeg; j++ {
				T[maxindex][j], T[i][j] = T[i][j], T[maxindex][j]
			}
			p[maxindex], p[i] = p[i], p[maxindex]
		}

		for j := i + 1; j < totdeg; j++ {
			T[i][j].Quo(T[i][j], T[i][i])
		}

		p[i].Quo(p[i], T[i][i])
		T[i][i] = bignum.NewFloat(1.0, myCosEncodingPrecision)

		for j := i + 1; j < totdeg; j++ {
			tmp.Mul(T[j][i], p[i])
			p[j].Sub(p[j], tmp)
			for l := i + 1; l < totdeg; l++ {
				tmp.Mul(T[j][i], T[i][l])
				T[j][l].Sub(T[j][l], tmp)
			}
			T[j][i] = bignum.NewFloat(0.0, myCosEncodingPrecision)
		}
	}

	// 回代取係數
	var c = make([]*big.Float, totdeg)
	c[totdeg-1] = p[totdeg-1]
	for i := totdeg - 2; i >= 0; i-- {
		c[i] = new(big.Float).Set(p[i])
		for j := i + 1; j < totdeg; j++ {
			tmp.Mul(T[i][j], c[j])
			c[i].Sub(c[i], tmp)
		}
	}

	return c
}
