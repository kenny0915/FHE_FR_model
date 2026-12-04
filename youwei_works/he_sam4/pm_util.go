// pm_util.go — 對拍統計、secret key / 密文 checkpoint 的存取
//
// 【來源】DiffStats / VecStats / FitStats 取自 IResNet50/go/fenc_sim.go,MaxAbsDiff 取自 fenc_pack.go,
// SaveSK / LoadSK 取自 fenc_ckpt.go;SaveCkpt / LoadCkpt 改成以 BTS boundary(block 名)為單位。
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// DiffStats — 兩組向量的誤差統計(max、rms、超過 tol 的個數、最差的 ct)。
func DiffStats(tag string, got, want [][]float64, tol float64) {
	var mx, sum float64
	var n, bad, worstCt, worstAt int
	var mxWant float64
	for i := range got {
		for k := range got[i] {
			d := math.Abs(got[i][k] - want[i][k])
			mxWant = math.Max(mxWant, math.Abs(want[i][k]))
			sum += d * d
			n++
			if d > tol {
				bad++
			}
			if d > mx {
				mx, worstCt, worstAt = d, i, k
			}
		}
	}
	fmt.Printf("    [probe %-28s] max|diff|=%.3e(log2 %.1f) rms=%.3e  >%.0e: %d/%d  |want|max=%.4f  worst ct%d slot%d got=%.5f want=%.5f\n",
		tag, mx, math.Log2(mx), math.Sqrt(sum/float64(n)), tol, bad, n, mxWant,
		worstCt, worstAt, got[worstCt][worstAt], want[worstCt][worstAt])
}

// VecStats — 向量的 max|v| 與 rms(看權重/mask 量級用,查不用估)。
func VecStats(v []float64) (mx, rms float64) {
	var sum float64
	for _, a := range v {
		if math.Abs(a) > mx {
			mx = math.Abs(a)
		}
		sum += a * a
	}
	return mx, math.Sqrt(sum / float64(len(v)))
}

// FitStats — got ≈ a·want + b 的最小平方擬合 + 殘差 rms、max;看誤差是「比例型」還是「噪聲型」。
func FitStats(tag string, got, want [][]float64) {
	var sx, sy, sxx, sxy float64
	var n float64
	for i := range got {
		for k := range got[i] {
			x, y := want[i][k], got[i][k]
			sx += x
			sy += y
			sxx += x * x
			sxy += x * y
			n++
		}
	}
	a := (n*sxy - sx*sy) / (n*sxx - sx*sx)
	b := (sy - a*sx) / n
	var res2, mxRes, mxDiff float64
	for i := range got {
		for k := range got[i] {
			x, y := want[i][k], got[i][k]
			r := y - (a*x + b)
			res2 += r * r
			mxRes = math.Max(mxRes, math.Abs(r))
			mxDiff = math.Max(mxDiff, math.Abs(y-x))
		}
	}
	fmt.Printf("    [fit %-24s] got ≈ %.6f·want + %.3e   殘差 rms=%.3e max=%.3e   原始 max|got−want|=%.3e\n",
		tag, a, b, math.Sqrt(res2/n), mxRes, mxDiff)
}

// MaxAbsDiff — 兩向量最大絕對差(對拍用)。
func MaxAbsDiff(a, b []float64) (float64, int) {
	var mx float64
	at := -1
	for i := range a {
		d := a[i] - b[i]
		if d < 0 {
			d = -d
		}
		if d > mx {
			mx, at = d, i
		}
	}
	return mx, at
}

// SaveSK / LoadSK
func SaveSK(dir string, sk *rlwe.SecretKey) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	b, err := sk.MarshalBinary()
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "sk.bin"), b, 0o600)
}

func LoadSK(dir string) (*rlwe.SecretKey, error) {
	b, err := os.ReadFile(filepath.Join(dir, "sk.bin"))
	if err != nil {
		return nil, err
	}
	sk := &rlwe.SecretKey{}
	if err := sk.UnmarshalBinary(b); err != nil {
		return nil, fmt.Errorf("LoadSK: %w", err)
	}
	return sk, nil
}

type ckptMeta struct {
	Block string `json:"block"` // 存檔時最後做完的 op 前綴(blockN),含它的 BTS
	Level int    `json:"level"`
	Ncts  int    `json:"ncts"`
}

// SaveCkpt — 存一個 boundary 的密文(幹線 1 顆)。
func SaveCkpt(dir, block string, cts []*rlwe.Ciphertext) error {
	t0 := time.Now()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	meta := ckptMeta{Block: block, Level: cts[0].Level(), Ncts: len(cts)}
	mb, _ := json.Marshal(meta)
	if err := os.WriteFile(filepath.Join(dir, block+".json"), mb, 0o644); err != nil {
		return err
	}
	var total int
	for i, ct := range cts {
		b, err := ct.MarshalBinary()
		if err != nil {
			return fmt.Errorf("SaveCkpt %s ct %d: %w", block, i, err)
		}
		total += len(b)
		if err := os.WriteFile(filepath.Join(dir, fmt.Sprintf("%s.ct%d.bin", block, i)), b, 0o644); err != nil {
			return err
		}
	}
	fmt.Printf("[ckpt] %s 存檔:%d 顆 ct @ L%d,%.0f MB,%v → %s/\n",
		block, len(cts), meta.Level, float64(total)/1e6, time.Since(t0).Round(time.Second), dir)
	return nil
}

// LoadCkpt — 讀回一個 boundary 的密文。
func LoadCkpt(dir, block string) ([]*rlwe.Ciphertext, ckptMeta, error) {
	var meta ckptMeta
	mb, err := os.ReadFile(filepath.Join(dir, block+".json"))
	if err != nil {
		return nil, meta, err
	}
	if err := json.Unmarshal(mb, &meta); err != nil {
		return nil, meta, err
	}
	cts := make([]*rlwe.Ciphertext, meta.Ncts)
	for i := range cts {
		b, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("%s.ct%d.bin", block, i)))
		if err != nil {
			return nil, meta, err
		}
		ct := &rlwe.Ciphertext{}
		if err := ct.UnmarshalBinary(b); err != nil {
			return nil, meta, fmt.Errorf("LoadCkpt %s ct %d: %w", block, i, err)
		}
		cts[i] = ct
	}
	fmt.Printf("[ckpt] 讀回 %s:%d 顆 ct @ L%d\n", block, len(cts), meta.Level)
	return cts, meta, nil
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func ok(b bool) string {
	if b {
		return "✓"
	}
	return "✗"
}
