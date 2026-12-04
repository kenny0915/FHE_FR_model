// pm_mask.go — PMCM packing 的 mask 重建規則(逐字對應 fenc512_compile.py 的 mask_dw / mask_diag / mask_fc)
//
// slot(y, x, c) = (y*8 + x)*512 + c;position 有效 = y < 7 且 x < 7。
// term = (src, out, R, G):out[out] += rot( Σ rot(src, R) ⊙ mask , G )。
// mask 的索引 i' = 輸出 slot i + G;總位移 s = R + G。
//
//	dw   mask[i]  = Wdw[c, dy+3, dx+3]  若 (y, x) 與 (y+dy, x+dx) 都在真實 7x7 內,否則 0(G = 0)
//	diag mask[i'] = M[j*512 + c_out, k*512 + c_out + s]  若 0 <= c_out + s < 512 且 position 有效,否則 0
//	fc   mask[i'] = Wfc[c_out, (c_out + s)*49 + y*7 + x]  同上條件
//
// 全為 0 的 mask 在 Python 端就不會輸出成 term,所以這裡不需要再檢查。
package main

import "fmt"

type Layout struct {
	Slots, C, Side, Real, NPos int
	valid                      []bool // valid[pos]
}

func NewLayout(pf *PlanFile) *Layout {
	l := &Layout{Slots: pf.Slots, C: pf.C, Side: pf.Side, Real: pf.Real, NPos: pf.Side * pf.Side}
	if l.NPos*l.C != l.Slots {
		panic(fmt.Sprintf("layout: %d positions x %d channels != %d slots", l.NPos, l.C, l.Slots))
	}
	l.valid = make([]bool, l.NPos)
	for p := 0; p < l.NPos; p++ {
		l.valid[p] = p/l.Side < l.Real && p%l.Side < l.Real
	}
	return l
}

func (l *Layout) ValidPos(p int) bool { return l.valid[p] }

// MaskDW — Wdw 攤平 (512, 7, 7)。
func (l *Layout) MaskDW(wdw []float64, dy, dx int) []float64 {
	m := make([]float64, l.Slots)
	for i := 0; i < l.Slots; i++ {
		p, c := i/l.C, i%l.C
		y, x := p/l.Side, p%l.Side
		sy, sx := y+dy, x+dx
		if y < l.Real && x < l.Real && sy >= 0 && sy < l.Real && sx >= 0 && sx < l.Real {
			m[i] = wdw[c*49+(dy+3)*7+(dx+3)]
		}
	}
	return m
}

// MaskDiag — M 攤平 (nout*512, ncol);列 j*512 + c_out、欄 k*512 + c_in。
func (l *Layout) MaskDiag(M []float64, ncol, j, k, R, G int) []float64 {
	s := R + G
	m := make([]float64, l.Slots)
	for ip := 0; ip < l.Slots; ip++ {
		i := ((ip-G)%l.Slots + l.Slots) % l.Slots
		p, cout := i/l.C, i%l.C
		cin := cout + s
		if cin >= 0 && cin < l.C && l.valid[p] {
			m[ip] = M[(j*l.C+cout)*ncol+k*l.C+cin]
		}
	}
	return m
}

// MaskFC — Wfc 攤平 (512, 512*49);欄 = c_in*49 + y*7 + x。
func (l *Layout) MaskFC(W []float64, R, G int) []float64 {
	s := R + G
	ncol := l.C * l.Real * l.Real
	m := make([]float64, l.Slots)
	for ip := 0; ip < l.Slots; ip++ {
		i := ((ip-G)%l.Slots + l.Slots) % l.Slots
		p, cout := i/l.C, i%l.C
		cin := cout + s
		if cin >= 0 && cin < l.C && l.valid[p] {
			y, x := p/l.Side, p%l.Side
			m[ip] = W[cout*ncol+cin*l.Real*l.Real+y*l.Real+x]
		}
	}
	return m
}

// ChanVec — per-channel 常數(vals[k*512 + c])放到 slot 向量,pad position = 0(= Python chan_vec)。
func (l *Layout) ChanVec(vals []float64, k int) []float64 {
	v := make([]float64, l.Slots)
	for i := 0; i < l.Slots; i++ {
		p, c := i/l.C, i%l.C
		if l.valid[p] {
			v[i] = vals[k*l.C+c]
		}
	}
	return v
}

// Terms — 把一個 op 的 term 表轉成 ExecMaskedRot 的 mrTerm(mask 現算)。
func (l *Layout) Terms(op *Op, W []float64, ncol int) ([]mrTerm, error) {
	terms := make([]mrTerm, 0, len(op.Terms))
	for ti, t := range op.Terms {
		if len(t) < 4 {
			return nil, fmt.Errorf("%s: term %d 長度 %d", op.Name, ti, len(t))
		}
		src, out, R, G := t[0], t[1], t[2], t[3]
		var lazy func() []float64
		switch op.Kind {
		case "dw":
			if len(t) < 6 {
				return nil, fmt.Errorf("%s: dw term %d 缺 dy/dx", op.Name, ti)
			}
			dy, dx := t[4], t[5]
			lazy = func() []float64 { return l.MaskDW(W, dy, dx) }
		case "diag":
			j, k, r, g := out, src, R, G
			lazy = func() []float64 { return l.MaskDiag(W, ncol, j, k, r, g) }
		case "fc":
			r, g := R, G
			lazy = func() []float64 { return l.MaskFC(W, r, g) }
		default:
			return nil, fmt.Errorf("%s: kind %q 沒有 mask 規則", op.Name, op.Kind)
		}
		terms = append(terms, mrTerm{Src: src, Out: out, R: R, G: G, Lazy: lazy})
	}
	return terms, nil
}
