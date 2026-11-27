// A CPU-only conformance oracle using the exact Lattigo v6.2.0 dependency
// of the user's triple-hoisting research. No keys or ciphertexts are created.
package main

import (
	"encoding/json"
	"fmt"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"math"
	"os"
)

type Case struct {
	Slots        []float64 `json:"slots"`
	Scale        float64   `json:"scale"`
	Coefficients []int64   `json:"coefficients"`
}

func must(e error) {
	if e != nil {
		panic(e)
	}
}
func main() {
	var cases []Case
	b, e := os.ReadFile(os.Args[1])
	must(e)
	must(json.Unmarshal(b, &cases))
	p, e := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: 16, LogQ: []int{52}, LogDefaultScale: 32})
	must(e)
	enc := ckks.NewEncoder(p)
	checked, mismatch, offStride := 0, 0, 0
	maxDecoded := 0.0
	for _, c := range cases {
		v := make([]float64, 32768)
		for i := range v {
			v[i] = c.Slots[i%len(c.Slots)]
		}
		pt := ckks.NewPlaintext(p, 0)
		pt.Scale = rlwe.NewScale(c.Scale)
		must(enc.Encode(v, pt))
		poly := p.RingQ().NewPoly()
		p.RingQ().INTT(pt.Value, poly)
		stride := 65536 / len(c.Coefficients)
		for i, x := range poly.Coeffs[0] {
			signed := int64(x)
			if x > p.Q()[0]/2 {
				signed = -int64(p.Q()[0] - x)
			}
			if i%stride == 0 {
				if signed != c.Coefficients[i/stride] {
					mismatch++
				}
				checked++
			} else if signed != 0 {
				offStride++
			}
		}
		decoded := make([]float64, 32768)
		must(enc.Decode(pt, decoded))
		for i := range decoded {
			maxDecoded = math.Max(maxDecoded, math.Abs(decoded[i]-v[i]))
		}
	}
	report := map[string]any{"library": "Lattigo v6.2.0", "ring_degree": 65536,
		"cases": len(cases), "coefficients_checked": checked, "coefficient_mismatches": mismatch,
		"nonzero_off_stride": offStride, "max_slot_roundtrip_error": maxDecoded,
		"passed": mismatch == 0 && offStride == 0}
	out, e := json.MarshalIndent(report, "", "  ")
	must(e)
	fmt.Println(string(out))
	if mismatch != 0 || offStride != 0 {
		os.Exit(1)
	}
}
