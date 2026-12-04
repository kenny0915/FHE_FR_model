package main

import (
	"fmt"
	"math"
	"path/filepath"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func bootstrapSmoke(p ckks.Parameters, c BTSConfig, budget scaleBudget, export, cache string) {
	g, err := LoadBin(filepath.Join(export, "golden.json"), filepath.Join(export, "golden.bin"))
	must(err)
	key := rlwe.NewKeyGenerator(p).GenSecretKeyNew()
	enc, encrypt, decrypt := ckks.NewEncoder(p), rlwe.NewEncryptor(p, key), rlwe.NewDecryptor(p, key)
	names := []string{"block1.pw1", "block1.dw", "block1.input", "block0.res"}
	input := make([]*rlwe.Ciphertext, len(names))
	for i, name := range names {
		pt := ckks.NewPlaintext(p, c.S2CStartLevel()+1)
		bits := float64(budget.Sum) + 0.10
		if i >= 2 {
			bits += float64(budget.PW2)
		}
		pt.Scale = rlwe.NewScale(math.Exp2(bits))
		must(enc.Encode(tensor(g, name), pt))
		input[i], err = encrypt.EncryptNew(pt)
		must(err)
	}
	boot := newStreamBoot(p, c, key, cache)
	for i, ct := range input {
		must(alignValueScale(p, boot.helper.eval, enc, ct, bootstrapScale(p, bootstrapRatios[i])))
	}
	for i, ct := range boot.BootstrapBatch(input) {
		got := make([]complex128, p.MaxSlots())
		must(enc.Decode(decrypt.DecryptNew(ct), got))
		metric := measure([][]complex128{got}, [][]float64{tensor(g, names[i])}, NewLayout(&PlanFile{Slots: 32768, C: 512, Side: 8, Real: 8}))
		fmt.Printf("BTS_SMOKE %s ratio=2^%d L%d scale=2^%.6f rmse=%.9g max_error=%.9g\n", names[i], bootstrapRatios[i], ct.Level(), logScale(ct), metric.Valid.RMSE, metric.Valid.MaxAbs)
	}
}
