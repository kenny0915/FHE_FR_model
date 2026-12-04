package main

// Batch the original QP BSGS arithmetic by rotation, so a single resident
// evaluation key serves all independent ciphertexts. No extra ModDown occurs.
import (
	"fmt"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func batchTransformStage(p ckks.Parameters, ev *ckks.Evaluator, cts []*rlwe.Ciphertext, st *S2CStage) ([]*rlwe.Ciphertext, error) {
	return batchTransformStageLoad(p, ev, cts, st, func(k int) ringqp.Poly { return st.Vec[k] })
}

func batchTransformStageLoad(p ckks.Parameters, ev *ckks.Evaluator, cts []*rlwe.Ciphertext, st *S2CStage, load func(int) ringqp.Poly) ([]*rlwe.Ciphertext, error) {
	lq, lp := cts[0].Level(), st.LevelP
	rq := p.RingQP().AtLevel(lq, lp)
	q, rp := rq.RingQ, rq.RingP
	type pair struct{ a, b ringqp.Poly }
	acc := make([]map[int]*pair, len(cts))
	decomp := make([][]ringqp.Poly, len(cts))
	beta := p.BaseRNSDecompositionVectorSize(lq, lp)
	for i, ct := range cts {
		if ct.Level() != lq {
			return nil, fmt.Errorf("batch transform mismatched levels")
		}
		acc[i] = map[int]*pair{}
		for _, g := range st.Giants {
			acc[i][g] = &pair{rq.NewPoly(), rq.NewPoly()}
		}
		decomp[i] = make([]ringqp.Poly, beta)
		for k := range decomp[i] {
			decomp[i][k] = rq.NewPoly()
		}
		ev.DecomposeNTT(lq, lp, lp+1, ct.Value[1], ct.IsNTT, decomp[i])
	}
	has := map[int][]int{}
	for _, g := range st.Giants {
		for _, b := range st.Index[g] {
			has[b] = append(has[b], g)
		}
	}
	rots := make([]*rlwe.Element[ringqp.Poly], len(cts))
	for i := range rots {
		rots[i] = rlwe.NewElementExtended(p, 1, lq, lp)
	}
	c0, c1 := q.NewPoly(), q.NewPoly()
	for _, b := range st.Babies {
		if b != 0 {
			for i, ct := range cts {
				if e := ev.AutomorphismHoistedLazy(lq, ct, decomp[i], p.GaloisElement(b), rots[i]); e != nil {
					return nil, e
				}
			}
		}
		for _, g := range has[b] {
			pt := load(g + b)
			for i, ct := range cts {
				a := acc[i][g]
				if b == 0 {
					q.MulScalarBigint(ct.Value[0], rp.ModulusAtLevel[lp], c0)
					q.MulScalarBigint(ct.Value[1], rp.ModulusAtLevel[lp], c1)
					q.MulCoeffsMontgomeryThenAdd(pt.Q, c0, a.a.Q)
					q.MulCoeffsMontgomeryThenAdd(pt.Q, c1, a.b.Q)
				} else {
					rq.MulCoeffsMontgomeryThenAdd(pt, rots[i].Value[0], a.a)
					rq.MulCoeffsMontgomeryThenAdd(pt, rots[i].Value[1], a.b)
				}
			}
		}
	}
	decomp = nil
	rots = nil
	final := make([]pair, len(cts))
	for i := range final {
		final[i] = pair{rq.NewPoly(), rq.NewPoly()}
	}
	ks := rlwe.NewElementExtended(p, 1, lq, lp)
	r0, r1 := rq.NewPoly(), rq.NewPoly()
	for _, g := range st.Giants {
		if g == 0 {
			for i := range cts {
				a := acc[i][g]
				rq.Add(final[i].a, a.a, final[i].a)
				rq.Add(final[i].b, a.b, final[i].b)
				delete(acc[i], g)
			}
			continue
		}
		gal := p.GaloisElement(g)
		key, e := ev.CheckAndGetGaloisKey(gal)
		if e != nil {
			return nil, e
		}
		index := ev.AutomorphismIndex(gal)
		for i := range cts {
			a := acc[i][g]
			ev.ModDownQPtoQNTT(lq, lp, a.b.Q, a.b.P, a.b.Q)
			if e = ev.GadgetProductLazy(lq, a.b.Q, &key.GadgetCiphertext, ks); e != nil {
				return nil, e
			}
			rq.Add(ks.Value[0], a.a, ks.Value[0])
			rq.AutomorphismNTTWithIndex(ks.Value[0], index, r0)
			rq.AutomorphismNTTWithIndex(ks.Value[1], index, r1)
			rq.Add(final[i].a, r0, final[i].a)
			rq.Add(final[i].b, r1, final[i].b)
			delete(acc[i], g)
		}
	}
	out := make([]*rlwe.Ciphertext, len(cts))
	for i, ct := range cts {
		o := ckks.NewCiphertext(p, 1, lq)
		*o.MetaData = *ct.MetaData
		o.Scale = ct.Scale.Mul(st.Scale)
		ev.ModDownQPtoQNTT(lq, lp, final[i].a.Q, final[i].a.P, o.Value[0])
		ev.ModDownQPtoQNTT(lq, lp, final[i].b.Q, final[i].b.P, o.Value[1])
		if e := ev.Rescale(o, o); e != nil {
			return nil, e
		}
		out[i] = o
	}
	return out, nil
}
