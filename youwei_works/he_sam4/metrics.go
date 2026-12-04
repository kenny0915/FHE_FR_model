package main

import "math"

// Main SNR compares real output with real golden. Imaginary error is separately
// retained, including a complex-valued SNR, and is propagated between layers.
type Stats struct {
	Count          int      `json:"count"`
	SignalRMS      float64  `json:"signal_rms"`
	RMSE           float64  `json:"rmse"`
	MaxAbs         float64  `json:"max_abs_error"`
	ImagRMS        float64  `json:"imag_rms"`
	SNR            *float64 `json:"snr_db"`
	ComplexSNR     *float64 `json:"complex_snr_db"`
	RelativeDigits *float64 `json:"effective_relative_decimal_digits"`
	AbsoluteOrder  *float64 `json:"absolute_rmse_decimal_order"`
	WorstOrder     *float64 `json:"absolute_max_error_decimal_order"`
	State          string   `json:"snr_state"`
}
type Metrics struct {
	Valid   Stats `json:"valid"`
	Padding Stats `json:"padding"`
}

func fp(x float64) *float64 { return &x }

type rmsAccumulator struct{ scale, sum float64 }

func (r *rmsAccumulator) add(v float64) {
	a := math.Abs(v)
	if a == 0 {
		return
	}
	if r.scale < a {
		q := r.scale / a
		r.sum = 1 + r.sum*q*q
		r.scale = a
	} else {
		q := a / r.scale
		r.sum += q * q
	}
}
func (r rmsAccumulator) rms(n int) float64 {
	if n == 0 || r.scale == 0 {
		return 0
	}
	return r.scale * math.Sqrt(r.sum/float64(n))
}
func finishRMS(s *Stats, signal, noise, im rmsAccumulator) {
	s.SignalRMS = signal.rms(s.Count)
	s.RMSE = noise.rms(s.Count)
	s.ImagRMS = im.rms(s.Count)
	if s.SignalRMS == 0 {
		s.State = "zero_reference"
	} else if s.RMSE == 0 {
		s.State = "exact_real"
	} else {
		s.State = "finite"
		s.SNR = fp(20 * (math.Log10(s.SignalRMS) - math.Log10(s.RMSE)))
		s.RelativeDigits = fp(*s.SNR / 20)
	}
	peak := math.Max(s.RMSE, s.ImagRMS)
	if s.SignalRMS > 0 && peak > 0 {
		r, i := s.RMSE/peak, s.ImagRMS/peak
		s.ComplexSNR = fp(20 * (math.Log10(s.SignalRMS) - math.Log10(peak) - .5*math.Log10(r*r+i*i)))
	}
	if s.RMSE > 0 {
		s.AbsoluteOrder = fp(-math.Log10(s.RMSE))
	}
	if s.MaxAbs > 0 {
		s.WorstOrder = fp(-math.Log10(s.MaxAbs))
	}
}
func finish(s *Stats, signal, noise, imag float64) {
	if s.Count == 0 {
		return
	}
	n := float64(s.Count)
	s.SignalRMS = math.Sqrt(signal / n)
	s.RMSE = math.Sqrt(noise / n)
	s.ImagRMS = math.Sqrt(imag / n)
	if signal == 0 {
		s.State = "zero_reference"
	} else if noise == 0 {
		s.State = "exact_real"
	} else {
		s.State = "finite"
		s.SNR = fp(10 * math.Log10(signal/noise))
		s.RelativeDigits = fp(*s.SNR / 20)
	}
	if signal > 0 && noise+imag > 0 {
		s.ComplexSNR = fp(10 * math.Log10(signal/(noise+imag)))
	}
	if s.RMSE > 0 {
		s.AbsoluteOrder = fp(-math.Log10(s.RMSE))
	}
	if s.MaxAbs > 0 {
		s.WorstOrder = fp(-math.Log10(s.MaxAbs))
	}
}
func measure(got [][]complex128, want [][]float64, l *Layout) Metrics {
	var m Metrics
	var p, e, im [2]rmsAccumulator
	for j := range got {
		for i, z := range got[j] {
			r := 0
			if !l.ValidPos(i / l.C) {
				r = 1
			}
			s := &m.Valid
			if r == 1 {
				s = &m.Padding
			}
			d := real(z) - want[j][i]
			if math.IsNaN(d) || math.IsInf(d, 0) || math.IsNaN(imag(z)) || math.IsInf(imag(z), 0) {
				panic("nonfinite output")
			}
			s.Count++
			s.MaxAbs = math.Max(s.MaxAbs, math.Abs(d))
			p[r].add(want[j][i])
			e[r].add(d)
			im[r].add(imag(z))
		}
	}
	finishRMS(&m.Valid, p[0], e[0], im[0])
	finishRMS(&m.Padding, p[1], e[1], im[1])
	return m
}
func asComplex(v [][]float64) [][]complex128 {
	out := make([][]complex128, len(v))
	for j := range v {
		out[j] = make([]complex128, len(v[j]))
		for i, x := range v[j] {
			out[j][i] = complex(x, 0)
		}
	}
	return out
}
func cloneComplex(v [][]complex128) [][]complex128 {
	out := make([][]complex128, len(v))
	for j := range v {
		out[j] = append([]complex128(nil), v[j]...)
	}
	return out
}
func squareComplex(v [][]complex128) [][]complex128 {
	out := cloneComplex(v)
	for j := range out {
		for i := range out[j] {
			out[j][i] *= out[j][i]
		}
	}
	return out
}

type Comparison struct {
	Quantization Metrics `json:"plain_wq_vs_fp"`
	HEExtra      Metrics `json:"he_wq_vs_plain_wq"`
	Total        Metrics `json:"he_wq_vs_fp"`
}

func compare(v [][]complex128, g8, gfp [][]float64, l *Layout) Comparison {
	return Comparison{measure(asComplex(g8), gfp, l), measure(v, g8, l), measure(v, gfp, l)}
}
