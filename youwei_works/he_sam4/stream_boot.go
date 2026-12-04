package main

// This changes residency only: original high-precision constants, QP BSGS,
// rescale locations and restricted-Q0/P0 encapsulation arithmetic are retained.
import (
	"bufio"
	"fmt"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"sort"
	"sync"
)

type demandKeys struct {
	mu      sync.Mutex
	params  ckks.Parameters
	sk      *rlwe.SecretKey
	allowed map[uint64]bool
	current *rlwe.GaloisKey
}

func (d *demandKeys) GetGaloisKeysList() []uint64 {
	a := make([]uint64, 0, len(d.allowed))
	for g := range d.allowed {
		a = append(a, g)
	}
	sort.Slice(a, func(i, j int) bool { return a[i] < a[j] })
	return a
}
func (d *demandKeys) GetRelinearizationKey() (*rlwe.RelinearizationKey, error) {
	return nil, fmt.Errorf("transform does not relinearize")
}
func (d *demandKeys) GetGaloisKey(g uint64) (*rlwe.GaloisKey, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if !d.allowed[g] {
		return nil, fmt.Errorf("unexpected transform automorphism %d", g)
	}
	if d.current == nil || d.current.GaloisElement != g {
		d.current = nil
		d.current = rlwe.NewKeyGenerator(d.params).GenGaloisKeyNew(g, d.sk)
	}
	return d.current, nil
}
func demandEval(p ckks.Parameters, sk *rlwe.SecretKey, st *S2CStage) *ckks.Evaluator {
	d := &demandKeys{params: p, sk: sk, allowed: map[uint64]bool{}}
	for _, a := range [][]int{st.Babies, st.Giants} {
		for _, r := range a {
			if r != 0 {
				d.allowed[p.GaloisElement(r)] = true
			}
		}
	}
	return ckks.NewEvaluator(p, d)
}

type stageHeader struct {
	N1, LevelQ, LevelP      int
	Scale                   rlwe.Scale
	MetaData                *rlwe.MetaData
	Index                   map[int][]int
	Giants, Babies, Offsets []int
	SHA                     string
}

func stageBase(dir, kind string, i int) string {
	return filepath.Join(dir, fmt.Sprintf("%s_%d", kind, i))
}
func saveStage(base string, st *S2CStage) {
	f, e := os.Create(base + ".bin.tmp")
	must(e)
	b := bufio.NewWriterSize(f, 1<<20)
	var offsets []int
	for k := range st.Vec {
		offsets = append(offsets, k)
	}
	sort.Ints(offsets)
	for _, k := range offsets {
		_, e = st.Vec[k].WriteTo(b)
		must(e)
	}
	must(b.Flush())
	must(f.Close())
	must(os.Rename(base+".bin.tmp", base+".bin"))
	writeJSON(base+".json", stageHeader{st.N1, st.LevelQ, st.LevelP, st.Scale, st.MetaData, st.Index, st.Giants, st.Babies, offsets, hashFile(base + ".bin")})
}
func loadStage(base string) *S2CStage {
	var h stageHeader
	readJSON(base+".json", &h)
	if hashFile(base+".bin") != h.SHA {
		panic("public bootstrap constant cache hash mismatch")
	}
	st := &S2CStage{N1: h.N1, LevelQ: h.LevelQ, LevelP: h.LevelP, Scale: h.Scale, MetaData: h.MetaData, Index: h.Index, Giants: h.Giants, Babies: h.Babies, Vec: map[int]ringqp.Poly{}}
	f, e := os.Open(base + ".bin")
	must(e)
	defer f.Close()
	b := bufio.NewReaderSize(f, 1<<20)
	for _, k := range h.Offsets {
		var v ringqp.Poly
		_, e = v.ReadFrom(b)
		must(e)
		st.Vec[k] = v
	}
	return st
}

// Keep one public encoded polynomial resident, instead of the whole ~1GB stage.
type stageReader struct {
	f         *os.File
	buf       *bufio.Reader
	positions map[int]int64
	size      int64
	pt        ringqp.Poly
}

func streamStage(base string) (*S2CStage, *stageReader) {
	var h stageHeader
	readJSON(base+".json", &h)
	if hashFile(base+".bin") != h.SHA {
		panic("public stage checksum")
	}
	f, e := os.Open(base + ".bin")
	must(e)
	info, e := f.Stat()
	must(e)
	if len(h.Offsets) == 0 || info.Size()%int64(len(h.Offsets)) != 0 {
		panic("nonuniform public polynomial cache")
	}
	r := &stageReader{f: f, buf: bufio.NewReaderSize(f, 1<<20), positions: map[int]int64{}, size: info.Size() / int64(len(h.Offsets))}
	for i, k := range h.Offsets {
		r.positions[k] = int64(i) * r.size
	}
	st := &S2CStage{N1: h.N1, LevelQ: h.LevelQ, LevelP: h.LevelP, Scale: h.Scale, MetaData: h.MetaData, Index: h.Index, Giants: h.Giants, Babies: h.Babies}
	return st, r
}
func (r *stageReader) Load(k int) ringqp.Poly {
	off, ok := r.positions[k]
	if !ok {
		panic("unknown public diagonal")
	}
	r.buf.Reset(io.NewSectionReader(r.f, off, r.size))
	n, e := r.pt.ReadFrom(r.buf)
	must(e)
	if n != r.size {
		panic("public polynomial size mismatch")
	}
	return r.pt
}
func buildStage(p ckks.Parameters, cfg S2CConfig, kind string, i, start int) *S2CStage {
	fmt.Printf("PREPARE_BOOT_STAGE %s %d\n", kind, i)
	var diags map[int][]*bignum.Complex
	if kind == "c2s" {
		diags = C2SStageDiagsBig(p, C2SConfig{cfg.Ks, cfg.N1s, cfg.Scaling}, i)
	} else {
		diags = StageDiagsBig(p, cfg, i)
	}
	var idx []int
	for k := range diags {
		idx = append(idx, k)
	}
	sort.Ints(idx)
	st := &S2CStage{N1: cfg.N1s[i-1], LevelQ: start, LevelP: p.MaxLevelP(), Scale: rlwe.NewScale(p.Q()[start-i+1]), Vec: map[int]ringqp.Poly{}}
	st.Index, st.Giants, st.Babies = myBSGSIndex(idx, p.MaxSlots(), st.N1)
	st.MetaData = &rlwe.MetaData{PlaintextMetaData: rlwe.PlaintextMetaData{LogDimensions: ring.Dimensions{Cols: p.LogMaxSlots()}, Scale: st.Scale, IsBatched: true}, CiphertextMetaData: rlwe.CiphertextMetaData{IsNTT: true, IsMontgomery: true}}
	rq := p.RingQP().AtLevel(start, p.MaxLevelP())
	ecd := ckks.NewEncoder(p)
	buf := zeroVec(p.MaxSlots(), p.EncodingPrecision())
	for _, g := range st.Giants {
		for _, b := range st.Index[g] {
			k := g + b
			v := rq.NewPoly()
			rotateIntoBig(diags[k], (-g)&(p.MaxSlots()-1), buf)
			must(ecd.Embed(buf, st.MetaData, v))
			st.Vec[k] = v
		}
	}
	return st
}
func prepareBootCache(p ckks.Parameters, c BTSConfig, dir string) {
	must(os.MkdirAll(dir, 0755))
	// W12 Plain: gap=10, original kappa=1 and output log scale=32.
	specs := []struct {
		kind  string
		cfg   S2CConfig
		start int
	}{
		{"s2c", S2CConfig{c.S2CKs, c.S2CN1s, 1}, c.S2CStartLevel()},
		{"c2s", S2CConfig{c.C2SKs, c.C2SN1s, SlimC2SScaling(p, c.C2SIntervalK, c.EvalModLogQ)}, p.MaxLevel()},
	}
	for _, s := range specs {
		for i := 1; i <= len(s.cfg.Ks); i++ {
			base := stageBase(dir, s.kind, i)
			if _, e := os.Stat(base + ".json"); e == nil {
				continue
			}
			st := buildStage(p, s.cfg, s.kind, i, s.start)
			saveStage(base, st)
			st = nil
			runtime.GC()
			debug.FreeOSMemory()
		}
	}
}

type streamBoot struct {
	p      ckks.Parameters
	c      BTSConfig
	sk     *rlwe.SecretKey
	dir    string
	helper *MyBootHelper
	mod    [4]*MyMod1Evaluator
}

// Operand order is PW1 output, aligned DW, skip, and previous residual.
const dwWorkingLogScale = 39

var bootstrapRatios = [4]int{6, 1, 7, 7}
var btsOutputLogScales = [4]int{28, dwWorkingLogScale, 28, 28}

func bootstrapScale(p ckks.Parameters, ratio int) rlwe.Scale {
	return rlwe.NewScale(p.Q()[0]).Div(rlwe.NewScale(uint64(1) << ratio))
}

func newStreamBoot(p ckks.Parameters, c BTSConfig, sk *rlwe.SecretKey, dir string) *streamBoot {
	kg := rlwe.NewKeyGenerator(p)
	ev := ckks.NewEvaluator(p, rlwe.NewMemEvaluationKeySet(kg.GenRelinearizationKeyNew(sk)))
	dt, sd := GenMyEncapsulationKeys(p, sk, c.EphemeralH)
	if dt.LevelQ() != 0 || dt.LevelP() != 0 {
		panic("restricted encapsulation contract")
	}
	boot := &streamBoot{p: p, c: c, sk: sk, dir: dir, helper: NewMyBootHelper(p, ev, MyBootConfig{Mod1LogScale: c.EvalModLogQ, LogSlots: p.LogMaxSlots()}, dt, sd)}
	for i, ratio := range bootstrapRatios {
		outputBits := btsOutputLogScales[i]
		mod := NewMyMod1Evaluator(p, ev, MyMod1Config{LevelQ: p.MaxLevel() - len(c.C2SKs), LogScale: c.EvalModLogQ, Mod1Type: c.Mod1Type, Mod1Degree: c.Mod1Degree, DoubleAngle: c.DoubleAngle, K: c.K, LogMessageRatio: ratio, OutputLogScale: outputBits, EvalMethod: MyMethodPS})
		// Apply this factor once, after constructing the unscaled polynomial.
		mod.P.MyMod1Config.Scaling = rlwe.NewScale(uint64(1) << outputBits).Div(bootstrapScale(p, ratio)).Float64()
		boot.mod[i] = mod
	}
	return boot
}
func (b *streamBoot) transform(kind string, cts []*rlwe.Ciphertext) []*rlwe.Ciphertext {
	for i := 1; i <= 3; i++ {
		base := stageBase(b.dir, kind, i)
		st, reader := streamStage(base)
		eval := demandEval(b.p, b.sk, st)
		var e error
		cts, e = batchTransformStageLoad(b.p, eval, cts, st, reader.Load)
		must(e)
		must(reader.f.Close())
		reader = nil
		if kind == "c2s" && i == 3 {
			gal := b.p.GaloisElementForComplexConjugation()
			d := &demandKeys{params: b.p, sk: b.sk, allowed: map[uint64]bool{gal: true}}
			ce := ckks.NewEvaluator(b.p, d)
			for j, ct := range cts {
				o, e := ce.ConjugateNew(ct)
				must(e)
				must(ce.Add(o, ct, o))
				cts[j] = o
			}
		}
		fmt.Printf("BOOT_TRANSFORM %s %d cts=%d heapMB=%.1f\n", kind, i, len(cts), MemMB())
		st = nil
		eval = nil
		runtime.GC()
		debug.FreeOSMemory()
	}
	return cts
}
func (b *streamBoot) BootstrapBatch(input []*rlwe.Ciphertext) []*rlwe.Ciphertext {
	if len(input) != len(bootstrapRatios) {
		panic("bootstrap requires all four operands")
	}
	cts := make([]*rlwe.Ciphertext, len(input))
	for i, ct := range input {
		if ct.Level() < b.c.S2CStartLevel() || ct.Scale.Cmp(bootstrapScale(b.p, bootstrapRatios[i])) != 0 {
			panic("bootstrap input level/scale")
		}
		cts[i] = ct.CopyNew()
		cts[i].Resize(1, b.c.S2CStartLevel())
	}
	cts = b.transform("s2c", cts)
	for i, ct := range cts {
		b.helper.cfg.LogMessageRatio = bootstrapRatios[i]
		v, _, e := b.helper.MyScaleDown(ct)
		must(e)
		cts[i], e = b.helper.MyModUp(v)
		must(e)
	}
	cts = b.transform("c2s", cts)
	for i, ct := range cts {
		v, s, e := b.mod[i].MyEvalSine(ct)
		must(e)
		cts[i] = b.mod[i].Step6_Relabel(v, s)
		expected := rlwe.NewScale(uint64(1) << btsOutputLogScales[i])
		if cts[i].Level() != b.c.OutputLevel() || cts[i].Scale.Cmp(expected) != 0 {
			panic("unexpected bootstrap output level or scale")
		}
	}
	return cts
}
