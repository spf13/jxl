package jxl

import (
	"math/rand/v2"
	"testing"
)

// TestWPKernels runs the weighted predictor's dispatched predict and update
// beside the portable Go ones over random rows of random samples, bit depths
// up to 31 bits and random headers, and requires identical predictions,
// properties and state. The small-error cases cover the tabulated weights
// the default coefficients use.
func TestWPKernels(t *testing.T) {
	rng := rand.New(rand.NewPCG(139, 149))

	for iter := range 300 {
		bits := 1 + rng.IntN(31)
		if iter%2 == 0 {
			bits = 1 + rng.IntN(4)
		}

		xsize := 1 + rng.IntN(40)
		h := weightedHeader{
			p1c: rng.Uint32N(32), p2c: rng.Uint32N(32),
			p3ca: rng.Uint32N(32), p3cb: rng.Uint32N(32), p3cc: rng.Uint32N(32),
			p3cd: rng.Uint32N(32), p3ce: rng.Uint32N(32),
			w0: rng.Uint32N(16), w1: rng.Uint32N(16), w2: rng.Uint32N(16), w3: rng.Uint32N(16),
		}
		if iter%3 == 0 {
			h = defaultWeightedHeader()
		}

		var fast, slow wpState

		fast.reset(&h, xsize)
		slow.reset(&h, xsize)

		sample := func() int32 {
			lo, hi := int64(-1)<<(bits-1), int64(1)<<(bits-1)-1
			if rng.IntN(4) == 0 {
				return int32([]int64{lo, hi, 0, -1, 1}[rng.IntN(5)])
			}

			return int32(lo + rng.Int64N(hi-lo+1))
		}

		for y := range 6 {
			fast.beginRow(y)
			slow.beginRow(y)

			for x := range xsize {
				d := predData{
					left: sample(), top: sample(), toptop: sample(), topleft: sample(),
					topright: sample(), leftleft: sample(), toprightright: sample(),
				}

				p1, q1 := fast.predictAndProperty(x, &d)
				p2, q2 := slow.predictAndPropertyGo(x, &d)

				if p1 != p2 || q1 != q2 {
					t.Fatalf("iter %d (%d,%d): predict (%d,%d), want (%d,%d)", iter, x, y, p1, q1, p2, q2)
				}

				v := sample()
				if rng.IntN(2) == 0 {
					v = int32(max(min(p2, 1<<30), -1<<30))
				}

				fast.updateErrors(v, x)
				slow.updateErrorsGo(v, x)

				if fast.prediction != slow.prediction || fast.pred != slow.pred {
					t.Fatalf("iter %d (%d,%d): prediction state differs", iter, x, y)
				}

				for i := range slow.errors {
					if fast.errors[i] != slow.errors[i] || fast.predErrors[i] != slow.predErrors[i] {
						t.Fatalf("iter %d (%d,%d): error state differs at %d", iter, x, y, i)
					}
				}
			}
		}
	}
}
