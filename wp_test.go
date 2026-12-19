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

// FuzzWPKernels fuzzes the weighted predictor's dispatched kernels against the
// portable Go references over arbitrary headers, weights, widths, bit depths
// and pixel streams. On amd64 with assembly enabled the dispatched kernels are
// wpPredict and wpUpdateAVX2; on other builds they are the Go references, so
// the target compiles and runs everywhere.
func FuzzWPKernels(f *testing.F) {
	// Samples come from the little-endian words of the stream, one per pixel.
	seed := []byte{0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0xff, 0xff, 0xff, 0xff,
		0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x40}

	f.Add(uint32(16), uint32(10), uint32(7), uint32(7), uint32(7), uint32(0), uint32(0),
		uint32(13), uint32(12), uint32(12), uint32(12), 8, 16, seed)
	f.Add(uint32(0), uint32(0), uint32(0), uint32(0), uint32(0), uint32(0), uint32(0),
		uint32(0), uint32(0), uint32(0), uint32(0), 1, 1, seed[:4])
	f.Add(uint32(31), uint32(31), uint32(31), uint32(31), uint32(31), uint32(31), uint32(31),
		uint32(15), uint32(15), uint32(15), uint32(15), 31, 40, seed)

	f.Fuzz(func(t *testing.T, p1c, p2c, p3ca, p3cb, p3cc, p3cd, p3ce, w0, w1, w2, w3 uint32,
		bits, xsize int, pix []byte) {
		h := weightedHeader{
			p1c: p1c & 31, p2c: p2c & 31,
			p3ca: p3ca & 31, p3cb: p3cb & 31, p3cc: p3cc & 31, p3cd: p3cd & 31, p3ce: p3ce & 31,
			w0: w0 & 15, w1: w1 & 15, w2: w2 & 15, w3: w3 & 15,
		}

		bits = max(1, min(bits, 31))
		xsize = max(1, min(xsize, 64))

		var fast, slow wpState

		fast.reset(&h, xsize)
		slow.reset(&h, xsize)

		mask := int32(uint32(1)<<bits - 1)
		center := int32(uint32(1) << (bits - 1))

		sample := func(i int) int32 {
			var v int32

			if o := i * 4 % (len(pix) + 1); o+4 <= len(pix) {
				v = int32(uint32(pix[o]) | uint32(pix[o+1])<<8 | uint32(pix[o+2])<<16 | uint32(pix[o+3])<<24)
			}

			return v&mask - center
		}

		for y := range 2 {
			fast.beginRow(y)
			slow.beginRow(y)

			for x := range xsize {
				d := predData{
					left: sample(x), top: sample(x + 1), toptop: sample(x + 2),
					topleft: sample(x + 3), topright: sample(x + 4),
					leftleft: sample(x + 5), toprightright: sample(x + 6),
				}

				p1, q1 := fast.predictAndProperty(x, &d)
				p2, q2 := slow.predictAndPropertyGo(x, &d)

				if p1 != p2 || q1 != q2 {
					t.Fatalf("header %+v bits %d xsize %d (%d,%d): predict (%d,%d), want (%d,%d)",
						h, bits, xsize, x, y, p1, q1, p2, q2)
				}

				v := sample(x + 7)

				fast.updateErrors(v, x)
				slow.updateErrorsGo(v, x)

				if fast.prediction != slow.prediction || fast.pred != slow.pred {
					t.Fatalf("header %+v bits %d xsize %d (%d,%d): prediction state differs",
						h, bits, xsize, x, y)
				}

				for i := range slow.errors {
					if fast.errors[i] != slow.errors[i] || fast.predErrors[i] != slow.predErrors[i] {
						t.Fatalf("header %+v bits %d xsize %d (%d,%d): error state differs at %d",
							h, bits, xsize, x, y, i)
					}
				}

				for i := range slow.curErr {
					if fast.curErr[i] != slow.curErr[i] || fast.prevErr[i] != slow.prevErr[i] ||
						fast.curPE[i] != slow.curPE[i] || fast.prevPE[i] != slow.prevPE[i] {
						t.Fatalf("header %+v bits %d xsize %d (%d,%d): row window differs at %d",
							h, bits, xsize, x, y, i)
					}
				}
			}
		}
	})
}
