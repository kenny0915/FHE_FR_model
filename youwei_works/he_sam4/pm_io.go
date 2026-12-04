// pm_io.go — 讀 fenc512_compile.py 的輸出(plan / weights / golden / fenc_config)
//
// 【定位】Go 端只「照表執行」:所有數值都來自 Python 匯出的檔案。格式見 fenc512_compile.py 檔頭 §四:
//
//	plans/plan.json          {"slots","C","H","side","real","nblk","ops":[Op...]}
//	plans/weights.json/.bin  {"tensors":[{name,shape,offset,count}]} + float64 LE
//	golden/golden.json/.bin  同上(input、packed.input、slot.<op>、embedding)
//	plans/fenc_config.json   window、boundary、level、κ
//
// Bin 檔的 offset / count 單位都是「float64 個數」,不是 byte。
// (BinFile 與 IResNet50/go/fenc_io.go 相同。)
package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// Op — plan 裡的一個運算。Terms 的每列 = [src, out, R, G] (diag / fc) 或 [src, out, R, G, dy, dx] (dw)。
type Op struct {
	Name    string  `json:"name"`
	Kind    string  `json:"kind"` // diag | dw | square | res | bts | fc
	InCt    int     `json:"in_ct"`
	OutCt   int     `json:"out_ct"`
	NCt     int     `json:"n_ct"`
	Levels  int     `json:"levels"`
	LevelIn int     `json:"level_in"`
	Wid     *int    `json:"wid"`
	BiasWid *int    `json:"bias_wid"`
	PostWid *int    `json:"post_wid"` // square 之後加的 per-channel 常數(只有 stem.square)
	Baby    int     `json:"baby"`
	Giant   int     `json:"giant"`
	Terms   [][]int `json:"terms"`
	Fold    []int   `json:"fold"` // fc:把 64 個 position 加到 position 0 的旋轉步距
}

type PlanFile struct {
	Slots int  `json:"slots"`
	C     int  `json:"C"`
	H     int  `json:"H"`
	Side  int  `json:"side"`
	Real  int  `json:"real"`
	Nblk  int  `json:"nblk"`
	Ops   []Op `json:"ops"`
}

func LoadPlan(path string) (*PlanFile, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	pf := &PlanFile{}
	if err := json.Unmarshal(raw, pf); err != nil {
		return nil, fmt.Errorf("LoadPlan(%s): %w", path, err)
	}
	return pf, nil
}

// FencConfig — plans/fenc_config.json(fenc512_compile.py 寫出):window、boundary、level、κ。
type FencConfig struct {
	Window     int      `json:"window"`
	S2CStart   int      `json:"s2c_start"`
	FreshLevel int      `json:"fresh_level"`
	MaxLevel   int      `json:"max_level"`
	LogQ       int      `json:"logQ"`
	LogQP      int      `json:"logQP"`
	BTSCalls   int      `json:"bts_calls"`
	CtBTS      int      `json:"ct_bootstraps"`
	Boundaries []string `json:"bts_boundaries"`
	FinalLevel int      `json:"final_level"`
	Kappa      float64  `json:"kappa"`
	Blocks     []string `json:"blocks"`
}

func LoadFencConfig(path string) (*FencConfig, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("LoadFencConfig: %w", err)
	}
	var c FencConfig
	if err := json.Unmarshal(b, &c); err != nil {
		return nil, fmt.Errorf("LoadFencConfig(%s): %w", path, err)
	}
	if c.Window <= 0 {
		return nil, fmt.Errorf("LoadFencConfig(%s): window 缺漏", path)
	}
	return &c, nil
}

// ---------------------------------------------------------------------------
// Bin(json 索引 + float64 LE)
// ---------------------------------------------------------------------------

type BinEntry struct {
	Name   string `json:"name"`
	Shape  []int  `json:"shape"`
	Offset int    `json:"offset"` // float64 個數
	Count  int    `json:"count"`
}

type BinFile struct {
	Entries []BinEntry
	Data    []float64
	byName  map[string]int
}

// LoadBin 讀 {json, bin} 一對。整個 bin 讀進記憶體(weights.bin ≈ 515 MB)。
func LoadBin(jsonPath, binPath string) (*BinFile, error) {
	raw, err := os.ReadFile(jsonPath)
	if err != nil {
		return nil, err
	}
	var idx struct {
		Tensors []BinEntry `json:"tensors"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, fmt.Errorf("LoadBin(%s): %w", jsonPath, err)
	}
	b, err := os.ReadFile(binPath)
	if err != nil {
		return nil, err
	}
	if len(b)%8 != 0 {
		return nil, fmt.Errorf("LoadBin(%s): size %d 不是 8 的倍數", binPath, len(b))
	}
	data := make([]float64, len(b)/8)
	for i := range data {
		data[i] = math.Float64frombits(binary.LittleEndian.Uint64(b[8*i:]))
	}
	bf := &BinFile{Entries: idx.Tensors, Data: data, byName: map[string]int{}}
	for i, e := range idx.Tensors {
		if e.Offset+e.Count > len(data) {
			return nil, fmt.Errorf("LoadBin: entry %q 超出 bin(%d+%d > %d)", e.Name, e.Offset, e.Count, len(data))
		}
		bf.byName[e.Name] = i
	}
	return bf, nil
}

// Get 依 index 取張量(攤平、row-major,與 numpy 同序);回傳的是 Data 的切片,不要改。
func (b *BinFile) Get(i int) []float64 {
	e := b.Entries[i]
	return b.Data[e.Offset : e.Offset+e.Count]
}

func (b *BinFile) GetByName(name string) ([]float64, *BinEntry, error) {
	i, ok := b.byName[name]
	if !ok {
		return nil, nil, fmt.Errorf("BinFile: 沒有 %q", name)
	}
	return b.Get(i), &b.Entries[i], nil
}

func (b *BinFile) Has(name string) bool { _, ok := b.byName[name]; return ok }

// Shape 依 index 取形狀。
func (b *BinFile) Shape(i int) []int { return b.Entries[i].Shape }

// GetRows — 二維張量(rows×cols 攤平)切成每列一個切片。
func (b *BinFile) GetRows(name string, cols int) ([][]float64, error) {
	flat, _, err := b.GetByName(name)
	if err != nil {
		return nil, err
	}
	n := len(flat) / cols
	rows := make([][]float64, n)
	for i := range rows {
		rows[i] = flat[i*cols : (i+1)*cols]
	}
	return rows, nil
}
