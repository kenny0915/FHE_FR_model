package main

import (
	"bufio"
	"crypto/sha256"
	_ "embed"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"io"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"time"
)

var root = flag.String("root", "export", "matched cyclic-QAT integer export")
var out = flag.String("out", "results", "isolated experiment output")
var cache = flag.String("boot-cache", "public_cache", "public transform cache for the exact SAM4 profile")
var workers = flag.Int("workers", 4, "mask workers")
var stopAfter = flag.String("stop-after", "", "diagnostic prefix only; never a full result")
var mode = flag.String("mode", "run", "run, analyze, smoke, prepare, folded-probe")

//go:embed profile.json
var profileJSON []byte

type scaleBudget struct {
	PW2 int `json:"pw2_bits"`
	DW  int `json:"dw_bits"`
	PW1 int `json:"pw1_bits"`
	Sum int `json:"total_bits"`
}

func hashFile(p string) string {
	f, e := os.Open(p)
	must(e)
	defer f.Close()
	h := sha256.New()
	_, e = io.Copy(h, f)
	must(e)
	return hex.EncodeToString(h.Sum(nil))
}
func readJSON(p string, v any) { b, e := os.ReadFile(p); must(e); must(json.Unmarshal(b, v)) }
func writeJSON(p string, v any) {
	b, e := json.MarshalIndent(v, "", "  ")
	must(e)
	must(os.WriteFile(p+".tmp", b, 0600))
	must(os.Rename(p+".tmp", p))
}
func wipe(b []byte) {
	for i := range b {
		b[i] = 0
	}
}
func tensor(b *BinFile, n string) []float64 { v, _, e := b.GetByName(n); must(e); return v }
func readCT(p string) *rlwe.Ciphertext {
	f, e := os.Open(p)
	must(e)
	defer f.Close()
	ct := &rlwe.Ciphertext{}
	_, e = ct.ReadFrom(bufio.NewReaderSize(f, 1<<20))
	must(e)
	return ct
}
func writeCT(p string, ct *rlwe.Ciphertext) {
	f, e := os.Create(p + ".tmp")
	must(e)
	b := bufio.NewWriterSize(f, 1<<20)
	_, e = ct.WriteTo(b)
	must(e)
	must(b.Flush())
	must(f.Close())
	must(os.Rename(p+".tmp", p))
}
func bootConfig() BTSConfig {
	return BTSConfig{LogN: 16, LogDefaultScale: 28, Q0Log: 39, S2CLogQ: 28, EvalModLogQ: 39, EvalModLimbs: 8, SlotLogQ: 28, SlotLimbs: 12, C2SLogQ: 39, LogP: []int{39, 39, 39, 39, 39}, H: 192, EphemeralH: 32, LogMessageRatio: 6, S2CKs: []int{4, 5, 6}, S2CN1s: []int{8, 256, 8192}, C2SKs: []int{5, 5, 5}, C2SN1s: []int{8192, 512, 16}, C2SIntervalK: 16, Mod1Type: MyCosContinuous, Mod1Degree: 31, DoubleAngle: 3, K: 16, Mode: BTSModePlain}
}
func parameters() (ckks.Parameters, BTSConfig) {
	c := bootConfig()
	var chain struct{ Q, P []uint64 }
	must(json.Unmarshal(profileJSON, &chain))
	p, e := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{LogN: c.LogN, Q: chain.Q, P: chain.P, LogDefaultScale: c.LogDefaultScale, Xs: ring.Ternary{H: c.H}})
	must(e)
	if p.MaxLevel() != 26 || p.PCount() != 5 || c.OutputLevel() != 15 {
		panic("unexpected W12 limb counts")
	}
	for i, q := range p.Q() {
		width := 39
		if i >= 1 && i <= c.OutputLevel() {
			width = 28
		}
		checkMontgomeryLimb(q, width, c.LogN)
	}
	for _, modulus := range p.P() {
		checkMontgomeryLimb(modulus, 39, c.LogN)
	}
	return p, c
}

func checkMontgomeryLimb(prime uint64, width, logN int) {
	shift := max(logN+1, (width+1)/2)
	if bits.Len64(prime) != width || bits.TrailingZeros64(prime-1) < shift {
		panic("unexpected Montgomery limb width or shift")
	}
}
func logScale(c *rlwe.Ciphertext) float64 { return math.Log2(c.Scale.Float64()) }
func chanVec(v []float64) []float64 {
	a := make([]float64, 32768)
	for i := range a {
		a[i] = v[i%512]
	}
	return a
}

type stage struct {
	Name, Reference, Kind string
	CtPaths               []string
	Level                 int
	LogScale, Seconds     float64
	Error                 *Metrics `json:",omitempty"`
}
type report struct {
	Status, ModelSHA, ExportSHA, BinarySHA, InputSession                                                string
	Q, P                                                                                                []uint64
	Stages                                                                                              []stage
	InputEncryptCalls, ForwardDecryptCalls, IntermediateEncryptCalls                                    int
	MainLinearRescales, MainProductRescales, MainSkipAffineRescales, MainBootstrapNormalizationRescales int
	ParallelURescales, ResidualAlignmentRescales, ParallelBootstrapNormalizationRescales                int
	BootstrapBatches, CiphertextBootstraps, ResumeCount                                                 int
	Seconds                                                                                             float64
	Embedding                                                                                           []float64          `json:",omitempty"`
	Geometry                                                                                            map[string]float64 `json:",omitempty"`
}
type progress struct {
	NextBlock         int
	Current, Previous string
	Report            report
	Elapsed           float64
	RelinSHA          string
}
type session struct {
	ID, BinarySHA, ExportSHA, SecretSHA string
	Inputs, InputSHA                    []string
}
type engine struct {
	budget   scaleBudget
	p        ckks.Parameters
	c        BTSConfig
	sk       *rlwe.SecretKey
	x        *ConvExecutor
	w, g     *BinFile
	boundary map[string]Op
	l        *Layout
	r        report
	tag      string
	start    time.Time
	elapsed  float64
}

func (d *engine) persist() { writeJSON(filepath.Join(*out, "run.json"), d.r) }
func (d *engine) record(n, ref, kind string, cts ...*rlwe.Ciphertext) {
	s := stage{Name: n, Reference: ref, Kind: kind, Level: cts[0].Level(), LogScale: logScale(cts[0]), Seconds: d.elapsed + time.Since(d.start).Seconds()}
	for j, ct := range cts {
		p := filepath.Join(*out, "trace", fmt.Sprintf("%s_%03d_%s_%d.ct", d.tag, len(d.r.Stages), n, j))
		writeCT(p, ct)
		s.CtPaths = append(s.CtPaths, p)
	}
	d.r.Stages = append(d.r.Stages, s)
	d.persist()
	fmt.Printf("STAGE_DONE %s L%d scale=%.9f elapsed=%.1f\n", n, s.Level, s.LogScale, s.Seconds)
	if *stopAfter == n {
		d.r.Status = "PREFIX_ONLY"
		d.persist()
		panic("requested diagnostic prefix; not a full-model result")
	}
}
func (d *engine) checkpoint(next int, current, previous *rlwe.Ciphertext) {
	cp := progress{NextBlock: next, Report: d.r, Elapsed: d.elapsed + time.Since(d.start).Seconds(), RelinSHA: hashFile(filepath.Join(*out, "relin.bin"))}
	// Boundary ciphertexts are immutable snapshots; keep original metadata and noise.
	last := d.r.Stages[len(d.r.Stages)-1]
	cp.Current = last.CtPaths[0]
	if previous != nil {
		cp.Previous = filepath.Join(*out, "trace", fmt.Sprintf("%s_checkpoint_%d_previous.ct", d.tag, next))
		writeCT(cp.Previous, previous)
	}
	writeJSON(filepath.Join(*out, "checkpoint.json"), cp)
	fmt.Printf("CHECKPOINT next_block=%d\n", next)
}
func sessionInput(p ckks.Parameters, c BTSConfig, exportSHA, binSHA string) (*rlwe.SecretKey, []*rlwe.Ciphertext, string) {
	path := filepath.Join(*out, "session.json")
	secret := filepath.Join(*out, "protected_secret.dpapi")
	if _, e := os.Stat(path); e == nil {
		var s session
		readJSON(path, &s)
		if s.ExportSHA != exportSHA || s.BinarySHA != binSHA || hashFile(secret) != s.SecretSHA {
			panic("session binding mismatch")
		}
		sealed, e := os.ReadFile(secret)
		must(e)
		raw, e := unprotectCheckpointBytes(sealed)
		must(e)
		sk := &rlwe.SecretKey{}
		must(sk.UnmarshalBinary(raw))
		wipe(raw)
		input := make([]*rlwe.Ciphertext, len(s.Inputs))
		for i, f := range s.Inputs {
			if hashFile(f) != s.InputSHA[i] {
				panic("input ciphertext mismatch")
			}
			input[i] = readCT(f)
		}
		return sk, input, s.ID
	}
	sk := rlwe.NewKeyGenerator(p).GenSecretKeyNew()
	g, e := LoadBin(filepath.Join(*root, "golden.json"), filepath.Join(*root, "golden.bin"))
	must(e)
	v := tensor(g, "packed.input")
	enc := ckks.NewEncoder(p)
	crypt := rlwe.NewEncryptor(p, sk)
	s := session{ID: fmt.Sprintf("session_%d", time.Now().UnixNano()), ExportSHA: exportSHA, BinarySHA: binSHA}
	input := make([]*rlwe.Ciphertext, 2)
	for i := range input {
		pt := ckks.NewPlaintext(p, c.OutputLevel())
		must(enc.Encode(v[i*32768:(i+1)*32768], pt))
		input[i], e = crypt.EncryptNew(pt)
		must(e)
		f := filepath.Join(*out, fmt.Sprintf("original_input_%d.ct", i))
		writeCT(f, input[i])
		s.Inputs = append(s.Inputs, f)
		s.InputSHA = append(s.InputSHA, hashFile(f))
	}
	raw, e := sk.MarshalBinary()
	must(e)
	sealed, e := protectCheckpointBytes(raw)
	must(e)
	wipe(raw)
	must(os.WriteFile(secret, sealed, 0600))
	s.SecretSHA = hashFile(secret)
	writeJSON(path, s)
	return sk, input, s.ID
}
func saveRelin(p string, k *rlwe.RelinearizationKey) {
	f, e := os.Create(p)
	must(e)
	b := bufio.NewWriterSize(f, 1<<20)
	_, e = k.WriteTo(b)
	must(e)
	must(b.Flush())
	must(f.Close())
}
func loadRelin(p string) *rlwe.RelinearizationKey {
	f, e := os.Open(p)
	must(e)
	defer f.Close()
	k := &rlwe.RelinearizationKey{}
	_, e = k.ReadFrom(bufio.NewReaderSize(f, 1<<20))
	must(e)
	return k
}

const skipPlaintextLogScale = 17
const minNormalizationPlaintextLogScale = 16
const minIntermediateNormalizationLogScale = 38

func (d *engine) affine(n int, current, previous *rlwe.Ciphertext) *rlwe.Ciphertext {
	level := current.Level()
	if previous != nil && previous.Level() < level {
		level = previous.Level()
	}
	// Give each learned skip multiplier at least this much encoding precision.
	// Preserve the full scale through DW and PW1 so the affine uses no extra limb.
	sourceScale := current.Scale
	if previous != nil && previous.Scale.Cmp(sourceScale) > 0 {
		sourceScale = previous.Scale
	}
	productScale := sourceScale.Mul(rlwe.NewScale(uint64(1) << skipPlaintextLogScale))
	var sum *rlwe.Ciphertext
	for j, src := range []*rlwe.Ciphertext{current, previous} {
		if src == nil {
			continue
		}
		v := tensor(d.w, fmt.Sprintf("block%d.s%d", n, j))
		if allZero(v) {
			continue
		}
		ct := d.x.Eval.DropLevelNew(src, src.Level()-level)
		pt := ckks.NewPlaintext(d.p, level)
		pt.Scale = productScale.Div(src.Scale)
		must(d.x.Ecd.Encode(chanVec(v), pt))
		a, e := d.x.Eval.MulNew(ct, pt)
		must(e)
		a.Scale = productScale
		if sum == nil {
			sum = a
		} else {
			must(d.x.Eval.Add(sum, a, sum))
		}
	}
	if sum == nil {
		panic("zero learned skip input")
	}
	d.record(fmt.Sprintf("block%d.input", n), fmt.Sprintf("block%d.input", n), "skip_affine", sum)
	return sum
}
func allZero(v []float64) bool {
	for _, x := range v {
		if x != 0 {
			return false
		}
	}
	return true
}
func (d *engine) integerTerms(n int, part string, bits, lift int) []mrTerm {
	name := fmt.Sprintf("block%d.%s", n, part)
	coeff := tensor(d.w, name+".coeff")
	decoded := tensor(d.w, name+".decoded")
	rows := len(coeff) / 1024
	ts := make([]mrTerm, 0, rows)
	for i := 0; i < rows; i++ {
		a := coeff[i*1024 : (i+1)*1024]
		if allZero(a) {
			continue
		}
		r, g := 0, 0
		if part == "dw" {
			r = -i * 512
		} else {
			diag := i - 511
			r = ((diag % 32) + 32) % 32
			g = diag - r
		}
		values := decoded[i*512 : (i+1)*512]
		gg := g
		lazy := func() []float64 {
			v := make([]float64, 32768)
			for k := range v {
				v[k] = values[((k-gg)%512+512)%512]
			}
			return v
		}
		ts = append(ts, mrTerm{Src: 0, Out: 0, R: r, G: g, Coefficients: a, CoefficientBits: bits, LiftBits: lift, PreRotate: g, Lazy: lazy})
	}
	return ts
}
func (d *engine) integerLinear(n int, part string, in *rlwe.Ciphertext, bits, lift int, rescale bool) *rlwe.Ciphertext {
	name := fmt.Sprintf("block%d.%s", n, part)
	scale := rlwe.NewScale(math.Exp2(float64(bits + lift)))
	ct, e := d.x.execIntegerMaskedRot(name, in, scale, d.integerTerms(n, part, bits, lift))
	must(e)
	if rescale {
		must(d.x.Eval.Rescale(ct, ct))
		d.r.MainLinearRescales++
	}
	must(d.x.AddVecs([]*rlwe.Ciphertext{ct}, [][]float64{chanVec(tensor(d.w, name+".bias"))}))
	d.record(name, name, "linear_integer", ct)
	d.x.ReleaseKeys()
	return ct
}
func (d *engine) boundaryLinear(stem bool, input ...*rlwe.Ciphertext) *rlwe.Ciphertext {
	name, key, ncol := "fc", "head", 512*49
	if stem {
		name, key, ncol = "stem.conv", "stem", 1024
	}
	op := d.boundary[name]
	w := tensor(d.w, key+".w")
	if stem {
		padded := make([]float64, 512*1024)
		for i := 0; i < 512; i++ {
			copy(padded[i*1024:i*1024+768], w[i*768:(i+1)*768])
		}
		w = padded
	}
	ts, e := d.l.Terms(&op, w, ncol)
	must(e)
	d.x.Cfg.ExactPlaintextScale = nil
	d.x.Cfg.PlaintextScale = 0
	d.x.Cfg.DeferRescale = !stem
	if !stem {
		// The final segment's ciphertext carries a higher scale. Use the full
		// head prime for the masks and preserve that ciphertext scale.
		scale := rlwe.NewScale(d.p.Q()[input[0].Level()])
		d.x.Cfg.ExactPlaintextScale = &scale
	}
	result, e := d.x.ExecMaskedRot(name, input, 1, ts)
	must(e)
	ct := result[0]
	d.r.MainLinearRescales++
	if !stem {
		must(d.x.Eval.Rescale(ct, ct))
		d.x.SetSteps("head fold", ct.Level(), op.Fold)
		for _, r := range op.Fold {
			rt, e := d.x.Eval.RotateNew(ct, r)
			must(e)
			must(d.x.Eval.Add(ct, rt, ct))
		}
	}
	bias := tensor(d.w, key+".b")
	v := make([]float64, 32768)
	if stem {
		v = d.l.ChanVec(bias, 0)
	} else {
		copy(v, bias)
	}
	must(d.x.AddVecs([]*rlwe.Ciphertext{ct}, [][]float64{v}))
	ref := "embedding"
	if stem {
		ref = "stem"
	}
	d.record(name, ref, "linear_boundary", ct)
	d.x.ReleaseKeys()
	return ct
}
func (d *engine) normalize(ct *rlwe.Ciphertext, target rlwe.Scale, main bool) *rlwe.Ciphertext {
	out := ct.CopyNew()
	if out.Scale.Cmp(target) == 0 {
		return out
	}
	startLevel := out.Level()
	s2cLevel := d.c.S2CStartLevel()
	minPlaintextScale := rlwe.NewScale(uint64(1) << minNormalizationPlaintextLogScale)
	for {
		if out.Level() <= s2cLevel {
			panic("bootstrap normalization exhausted the compute window")
		}
		prime := rlwe.NewScale(d.p.Q()[out.Level()])
		ptScale := target.Mul(prime).Div(out.Scale)
		if ptScale.Cmp(minPlaintextScale) >= 0 {
			must(alignValueScale(d.p, d.x.Eval, d.x.Ecd, out, target))
			break
		}
		// Stop a provisional rescale from rounding at a low scale. ScaleUp
		// multiplies both the coefficients and their scale by the same integer.
		nextLogScale := math.Log2(out.Scale.Div(prime).Float64())
		if boost := int(math.Ceil(minIntermediateNormalizationLogScale - nextLogScale)); boost > 0 {
			must(d.x.Eval.ScaleUp(out, rlwe.NewScale(uint64(1)<<boost), out))
		}
		must(d.x.Eval.Rescale(out, out))
		fmt.Printf("BTS_NORMALIZE_INTERMEDIATE L%d scale=2^%.4f\n", out.Level(), logScale(out))
	}
	used := startLevel - out.Level()
	if main {
		d.r.MainBootstrapNormalizationRescales += used
	} else {
		d.r.ParallelBootstrapNormalizationRescales += used
	}
	fmt.Printf("BTS_NORMALIZE L%d→L%d scale=2^%.4f→2^%.4f rescale=%d\n", startLevel, out.Level(), logScale(ct), logScale(out), used)
	return out
}
func (d *engine) bootstrap(n int, g, u, skip, retained *rlwe.Ciphertext) (*rlwe.Ciphertext, *rlwe.Ciphertext, *rlwe.Ciphertext, *rlwe.Ciphertext) {
	all := []*rlwe.Ciphertext{g, u, skip, retained}
	for i, ct := range all {
		all[i] = d.normalize(ct, bootstrapScale(d.p, bootstrapRatios[i]), i == 0)
	}
	for _, ct := range all {
		if ct.Level() < 3 {
			panic("insufficient level for bootstrap")
		}
	}
	d.x.ReleaseKeys()
	d.w.Data = nil
	d.x.Eval = nil
	d.x.Ecd = nil
	runtime.GC()
	debug.FreeOSMemory()
	b := newStreamBoot(d.p, d.c, d.sk, *cache)
	all = b.BootstrapBatch(all)
	b = nil
	runtime.GC()
	debug.FreeOSMemory()
	d.x.Eval = ckks.NewEvaluator(d.p, rlwe.NewMemEvaluationKeySet(d.x.rlk))
	d.x.Ecd = ckks.NewEncoder(d.p)
	var e error
	d.w, e = LoadBin(filepath.Join(*root, "weights.json"), filepath.Join(*root, "weights.bin"))
	must(e)
	d.r.BootstrapBatches++
	d.r.CiphertextBootstraps += 4
	pre := fmt.Sprintf("block%d", n)
	d.record("bts."+pre+".g", pre+".pw1", "bootstrap", all[0])
	d.record("bts."+pre+".u", pre+".dw", "bootstrap", all[1])
	d.record("bts."+pre+".skip", pre+".input", "bootstrap", all[2])
	d.record("bts."+pre+".previous", fmt.Sprintf("block%d.res", n-1), "bootstrap", all[3])
	return all[0], all[1], all[2], all[3]
}
func (d *engine) residual(n int, branch, skip *rlwe.Ciphertext) *rlwe.Ciphertext {
	s := skip.CopyNew()
	if s.Scale.Cmp(branch.Scale) != 0 {
		ratio := branch.Scale.Div(s.Scale).Float64()
		k := math.Round(math.Log2(ratio))
		if k >= 0 && k <= 40 && math.Abs(ratio/math.Exp2(k)-1) < 1e-12 {
			must(d.x.Eval.ScaleUp(s, rlwe.NewScale(math.Exp2(k)), s))
		} else {
			must(alignValueScale(d.p, d.x.Eval, d.x.Ecd, s, branch.Scale))
			d.r.ResidualAlignmentRescales++
		}
	}
	if s.Scale.Cmp(branch.Scale) != 0 {
		if math.Abs(s.Scale.Div(branch.Scale).Float64()-1) > 1e-12 {
			panic("residual scale mismatch")
		}
		s.Scale = branch.Scale
	}
	if s.Level() < branch.Level() {
		panic("residual alignment requires an unplanned main-path level")
	}
	s = d.x.Eval.DropLevelNew(s, s.Level()-branch.Level())
	v, e := d.x.Eval.AddNew(branch, s)
	must(e)
	name := fmt.Sprintf("block%d.res", n)
	d.record(name, name, "residual", v)
	return v
}

func (d *engine) forward(input []*rlwe.Ciphertext) {
	var state, previous *rlwe.Ciphertext
	startBlock := 0
	cpPath := filepath.Join(*out, "checkpoint.json")
	if _, e := os.Stat(cpPath); e == nil {
		var cp progress
		readJSON(cpPath, &cp)
		if cp.Report.BinarySHA != d.r.BinarySHA || cp.Report.ExportSHA != d.r.ExportSHA || cp.RelinSHA != hashFile(filepath.Join(*out, "relin.bin")) {
			panic("checkpoint binding mismatch")
		}
		d.r = cp.Report
		d.r.ResumeCount++
		d.r.Status = "RUNNING"
		state = readCT(cp.Current)
		if cp.Previous != "" {
			previous = readCT(cp.Previous)
		}
		startBlock = cp.NextBlock
		d.elapsed = cp.Elapsed
		d.x.rlk = loadRelin(filepath.Join(*out, "relin.bin"))
		d.x.ReleaseKeys()
		fmt.Printf("RESTORED original ciphertext checkpoint next_block=%d\n", startBlock)
	} else {
		saveRelin(filepath.Join(*out, "relin.bin"), d.x.rlk)
		d.record("input", "packed.input", "input", input...)
		state = d.boundaryLinear(true, input...)
		d.checkpoint(0, state, nil)
	}
	for n := startBlock; n < 24; n++ {
		retained := state
		skip := d.affine(n, state, previous)
		u := d.integerLinear(n, "dw", skip, d.budget.DW, 0, false)
		lift := 0
		if n == 0 {
			lift = d.budget.PW2
		}
		g := d.integerLinear(n, "pw1", u, d.budget.PW1, lift, true)
		ua := u.CopyNew()
		afterRescale := ua.Scale.Div(rlwe.NewScale(d.p.Q()[ua.Level()]))
		boost := max(0, int(math.Ceil(float64(dwWorkingLogScale)-math.Log2(afterRescale.Float64()))))
		if boost > 0 {
			must(d.x.Eval.ScaleUp(ua, rlwe.NewScale(math.Exp2(float64(boost))), ua))
		}
		must(d.x.Eval.Rescale(ua, ua))
		d.r.ParallelURescales++
		if ua.Level() != g.Level() || logScale(ua) < dwWorkingLogScale-1e-12 {
			panic("unexpected DW level or scale")
		}
		d.record(fmt.Sprintf("block%d.u_aligned", n), fmt.Sprintf("block%d.dw", n), "parallel_u", ua)
		if n >= 1 && (n-1)%3 == 0 {
			g, ua, skip, retained = d.bootstrap(n, g, ua, skip, retained)
		}
		product, e := d.x.Eval.MulRelinNew(ua, g)
		must(e)
		// The bilinear activation consumes its own limb before the next
		// PW2 -> skip affine -> DW -> PW1 group begins.
		must(d.x.Eval.Rescale(product, product))
		d.r.MainProductRescales++
		d.record(fmt.Sprintf("block%d.product", n), fmt.Sprintf("block%d.product", n), "product", product)
		pw2Lift := 0
		if n == 23 {
			pw2Lift = d.budget.Sum - d.budget.PW2
		}
		branch := d.integerLinear(n, "pw2", product, d.budget.PW2, pw2Lift, n == 23)
		state = d.residual(n, branch, skip)
		previous = retained
		d.checkpoint(n+1, state, previous)
	}
	d.boundaryLinear(false, state)
	d.r.Status = "FORWARD_COMPLETE_ANALYZING"
	d.r.Seconds = d.elapsed + time.Since(d.start).Seconds()
	d.persist()
	d.analyze()
	d.r.Status = "COMPLETE"
	d.r.Seconds = d.elapsed + time.Since(d.start).Seconds()
	d.persist()
	fmt.Printf("FULL_MODEL_COMPLETE seconds=%.1f\n", d.r.Seconds)
}
func (d *engine) analyze() {
	enc, dec := ckks.NewEncoder(d.p), rlwe.NewDecryptor(d.p, d.sk)
	decodedFile, err := os.Create(filepath.Join(*out, "decoded.bin.tmp"))
	must(err)
	decodedWriter := bufio.NewWriterSize(decodedFile, 1<<20)
	type decodedEntry struct {
		Name                      string
		Offset, Count, Rows, Cols int
	}
	var decodedIndex []decodedEntry
	decodedOffset := 0
	all := NewLayout(&PlanFile{Slots: 32768, C: 512, Side: 8, Real: 8})
	for i := range d.r.Stages {
		s := &d.r.Stages[i]
		var got [][]complex128
		for _, path := range s.CtPaths {
			v := make([]complex128, 32768)
			must(enc.Decode(dec.DecryptNew(readCT(path)), v))
			got = append(got, v)
		}
		ref := tensor(d.g, s.Reference)
		if s.Reference == "embedding" {
			got = [][]complex128{got[0][:512]}
			d.r.Embedding = make([]float64, 512)
			for j, v := range got[0] {
				d.r.Embedding[j] = real(v)
			}
			d.r.Geometry = geometry(d.r.Embedding, ref)
		}
		decodedIndex = append(decodedIndex, decodedEntry{Name: s.Name, Offset: decodedOffset, Count: len(got) * len(got[0]), Rows: len(got), Cols: len(got[0])})
		for _, row := range got {
			raw := make([]byte, len(row)*16)
			for j, v := range row {
				binary.LittleEndian.PutUint64(raw[j*16:], math.Float64bits(real(v)))
				binary.LittleEndian.PutUint64(raw[j*16+8:], math.Float64bits(imag(v)))
			}
			_, err = decodedWriter.Write(raw)
			must(err)
			decodedOffset += len(row)
		}
		var want [][]float64
		for off := 0; off < len(ref); off += len(got[0]) {
			want = append(want, ref[off:off+len(got[0])])
		}
		m := measure(got, want, all)
		s.Error = &m
		d.persist()
		snr := 0.
		if m.Valid.SNR != nil {
			snr = *m.Valid.SNR
		}
		fmt.Printf("ERROR %s SNR=%.5f RMSE=%.8g\n", s.Name, snr, m.Valid.RMSE)
	}
	must(decodedWriter.Flush())
	must(decodedFile.Close())
	must(os.Rename(filepath.Join(*out, "decoded.bin.tmp"), filepath.Join(*out, "decoded.bin")))
	writeJSON(filepath.Join(*out, "decoded.json"), decodedIndex)

}
func geometry(a, b []float64) map[string]float64 {
	var aa, bb, dot, err float64
	for i := range a {
		aa += a[i] * a[i]
		bb += b[i] * b[i]
		dot += a[i] * b[i]
		err += math.Pow(a[i]-b[i], 2)
	}
	na, nb := math.Sqrt(aa), math.Sqrt(bb)
	var delta float64
	for i := range a {
		delta += math.Pow(a[i]/na-b[i]/nb, 2)
	}
	return map[string]float64{"cosine": dot / (na * nb), "normalized_l2": math.Sqrt(delta), "relative_l2": math.Sqrt(err / bb), "fp_norm": nb, "he_norm": na}
}
func main() {
	flag.Parse()
	*root, _ = filepath.Abs(*root)
	*out, _ = filepath.Abs(*out)
	*cache, _ = filepath.Abs(*cache)
	must(os.MkdirAll(filepath.Join(*out, "trace"), 0700))
	runtime.GOMAXPROCS(*workers)
	debug.SetMemoryLimit(2800 << 20)
	debug.SetGCPercent(25)
	exe, e := os.Executable()
	must(e)
	p, c := parameters()
	if *mode == "prepare" {
		prepareBootCache(p, c, *cache)
		return
	}
	if *mode == "folded-probe" {
		foldedProbe(p, c, *root, *cache)
		return
	}
	var summary struct {
		ModelSHA string `json:"checkpoint_sha256"`
		Budget   scaleBudget
	}
	readJSON(filepath.Join(*root, "export_summary.json"), &summary)
	if summary.Budget.Sum != c.LogDefaultScale || summary.Budget.PW2+summary.Budget.DW+summary.Budget.PW1 != summary.Budget.Sum {
		panic("export scale budget is incompatible with the compute profile")
	}
	if *mode == "smoke" {
		bootstrapSmoke(p, c, summary.Budget, *root, *cache)
		return
	}
	r := report{Status: "RUNNING", ModelSHA: summary.ModelSHA, ExportSHA: hashFile(filepath.Join(*root, "export_summary.json")), BinarySHA: hashFile(exe), Q: p.Q(), P: p.P(), InputEncryptCalls: 2}
	if _, e := os.Stat(filepath.Join(*out, "run.json")); e == nil {
		var old report
		readJSON(filepath.Join(*out, "run.json"), &old)
		if old.Status == "COMPLETE" {
			fmt.Println("ALREADY_COMPLETE")
			return
		}
	}
	release, e := checkpointLease(r.ExportSHA)
	must(e)
	defer release()
	sk, input, id := sessionInput(p, c, r.ExportSHA, r.BinarySHA)
	r.InputSession = id
	w, e := LoadBin(filepath.Join(*root, "weights.json"), filepath.Join(*root, "weights.bin"))
	must(e)
	g, e := LoadBin(filepath.Join(*root, "golden.json"), filepath.Join(*root, "golden.bin"))
	must(e)
	d := &engine{budget: summary.Budget, p: p, c: c, sk: sk, w: w, g: g, r: r, tag: fmt.Sprintf("attempt%d", time.Now().UnixNano()), start: time.Now(), l: NewLayout(&PlanFile{Slots: 32768, C: 512, Side: 8, Real: 7})}
	readJSON(filepath.Join(*root, "boundary_plan.json"), &d.boundary)
	d.x = NewConvExecutor(p, sk, ConvExecConfig{Slots: 32768, Workers: *workers, KeyChunk: 2, KeyLevelQ: c.OutputLevel()})
	writeJSON(filepath.Join(*out, "parameters.json"), map[string]any{
		"Q": p.Q(), "P": p.P(), "logQP": p.LogQP(), "logN": p.LogN(),
		"weight_bits":                summary.Budget,
		"bootstrap_after_pw1_blocks": []int{1, 4, 7, 10, 13, 16, 19, 22},
		"bootstrap_operands":         []string{"g", "u_aligned", "skip_input", "retained_previous_block"},
		"log_message_ratios":         bootstrapRatios, "bootstrap_output_log_scales": btsOutputLogScales,
		"skip_plaintext_log_scale_floor":             skipPlaintextLogScale,
		"normalization_plaintext_log_scale_floor":    minNormalizationPlaintextLogScale,
		"normalization_intermediate_log_scale_floor": minIntermediateNormalizationLogScale,
		"public_cache": *cache,
	})
	if *mode == "analyze" {
		readJSON(filepath.Join(*out, "run.json"), &d.r)
		if d.r.Status != "FORWARD_COMPLETE_ANALYZING" {
			panic("only completed encrypted forwards may be analyzed")
		}
		d.analyze()
		d.r.Status = "COMPLETE"
		d.persist()
		return
	}
	if *mode != "run" {
		panic("unsupported mode")
	}
	d.forward(input)
}
