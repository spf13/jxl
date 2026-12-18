package jxl

import (
	"math/bits"
	"math/rand/v2"
	"testing"
)

// refErrorWeight is the pre-lookup formulation of errorWeight, kept here as
// an independent oracle for the tabulated path.
func refErrorWeight(err, w uint32) uint32 {
	shift := uint32(bits.Len64(uint64(err)+1) - 1)
	if shift > 5 {
		shift -= 5
	} else {
		shift = 0
	}

	return 4 + ((w * divLookup[(err>>shift)&63]) >> shift)
}

// refPredictAndProperty reproduces predictAndProperty with refErrorWeight, so
// the tabulated small-error path can be compared against the original
// arithmetic over identical predictor state.
func refPredictAndProperty(s *wpState, x, y int, d *predData) (int64, int32) {
	xsize := s.xsize
	curRow, prevRow := xsize+1, 0
	if y&1 != 0 {
		curRow, prevRow = 0, xsize+1
	}

	posNE := x
	if x+1 < xsize {
		posNE = x + 1
	}

	posNW := max(x-1, 0)

	prevPE := s.predErrors[prevRow : prevRow+xsize+1]
	errN := &prevPE[x]
	errNE := &prevPE[posNE]
	errNW := &prevPE[posNW]

	wt0 := refErrorWeight(errN[0]+errNE[0]+errNW[0], s.w[0])
	wt1 := refErrorWeight(errN[1]+errNE[1]+errNW[1], s.w[1])
	wt2 := refErrorWeight(errN[2]+errNE[2]+errNW[2], s.w[2])
	wt3 := refErrorWeight(errN[3]+errNE[3]+errNW[3], s.w[3])

	curErr := s.errors[curRow : curRow+xsize+1]
	prevErr := s.errors[prevRow : prevRow+xsize+1]

	teW := int64(curErr[x])
	teN := int64(prevErr[1+x])
	teNW := int64(prevErr[1+posNW])
	teNE := int64(prevErr[1+posNE])
	sumWN := teN + teW

	p := teW
	ap := absInt64(p)
	if a := absInt64(teN); a > ap {
		p, ap = teN, a
	}
	if a := absInt64(teNW); a > ap {
		p, ap = teNW, a
	}
	if absInt64(teNE) > ap {
		p = teNE
	}

	n := int64(d.top) << predExtraBits
	w := int64(d.left) << predExtraBits
	ne := int64(d.topright) << predExtraBits
	nw := int64(d.topleft) << predExtraBits
	nn := int64(d.toptop) << predExtraBits

	p0 := w + ne - n
	p1 := n - (((sumWN + teNE) * s.p1c) >> 5)
	p2 := w - (((sumWN + teNW) * s.p2c) >> 5)
	p3 := n - ((teNW*s.p3c[0] + teN*s.p3c[1] + teNE*s.p3c[2] +
		(nn-n)*s.p3c[3] + (nw-w)*s.p3c[4]) >> 5)

	total := uint64(wt0) + uint64(wt1) + uint64(wt2) + uint64(wt3)
	logWeight := uint32(bits.Len64(total) - 1)
	sh := logWeight - 4

	w0s := int64(wt0 >> sh)
	w1s := int64(wt1 >> sh)
	w2s := int64(wt2 >> sh)
	w3s := int64(wt3 >> sh)

	weightSum := w0s + w1s + w2s + w3s
	sum := (weightSum >> 1) - 1 + w0s*p0 + w1s*p1 + w2s*p2 + w3s*p3

	pred := (sum * int64(divLookup[(weightSum-1)&63])) >> 24

	if ((teN ^ teW) | (teN ^ teNW)) <= 0 {
		mx := max(w, max(ne, n))
		mn := min(w, min(ne, n))
		pred = max(mn, min(mx, pred))
	}

	s.prediction = [4]int64{p0, p1, p2, p3}
	s.pred = pred

	return (pred + predictionRound) >> predExtraBits, int32(p)
}

func TestErrorWeightTables(t *testing.T) {
	for e := 0; e <= 512; e++ {
		if got, want := errorWeight(uint32(e), 12), refErrorWeight(uint32(e), 12); got != want {
			t.Fatalf("errorWeight(%d, 12) = %d, want %d", e, got, want)
		}

		if got, want := errorWeight(uint32(e), 13), refErrorWeight(uint32(e), 13); got != want {
			t.Fatalf("errorWeight(%d, 13) = %d, want %d", e, got, want)
		}

		if e < len(errWeight12) {
			if got, want := errWeight12[e], refErrorWeight(uint32(e), 12); got != want {
				t.Fatalf("errWeight12[%d] = %d, want %d", e, got, want)
			}

			if got, want := errWeight13[e], refErrorWeight(uint32(e), 13); got != want {
				t.Fatalf("errWeight13[%d] = %d, want %d", e, got, want)
			}
		}
	}

	for _, e := range []uint32{62, 63, 64, 126, 127, 128, 254, 255, 256, 257} {
		if got, want := errorWeight(e, 13), refErrorWeight(e, 13); got != want {
			t.Fatalf("errorWeight(%d, 13) = %d, want %d", e, got, want)
		}

		if e < 256 {
			if got, want := errWeight13[e], refErrorWeight(e, 13); got != want {
				t.Fatalf("errWeight13[%d] = %d, want %d", e, got, want)
			}
		}
	}
}

// TestErrorWeightLargeSums covers neighbor sums that overflow uint32 or leave
// the table range, so the fallback stays in use.
func TestErrorWeightLargeSums(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))

	for range 4096 {
		sum := r.Uint32() + r.Uint32() + r.Uint32()
		for _, w := range []uint32{13, 12, 7, 0, 15} {
			if got, want := errorWeight(sum, w), refErrorWeight(sum, w); got != want {
				t.Fatalf("errorWeight(%d, %d) = %d, want %d", sum, w, got, want)
			}
		}
	}
}

// TestPredictAndPropertyParity runs the predictor over error rows that stay
// inside the table range and rows that do not, for default and custom
// weights, and requires the tabulated path to match the reference arithmetic
// exactly, including the stashed subpredictions and pred.
func TestPredictAndPropertyParity(t *testing.T) {
	const (
		xsize = 96
		y     = 1
	)

	for _, tc := range []struct {
		name  string
		head  weightedHeader
		scale func(*rand.Rand) uint64
		deflt bool
	}{
		{"default-small", defaultWeightedHeader(), func(r *rand.Rand) uint64 { return uint64(r.IntN(84)) }, true},
		{"default-large", defaultWeightedHeader(), func(r *rand.Rand) uint64 { return uint64(r.Uint32()) }, true},
		{"custom-small", weightedHeader{p1c: 16, p2c: 10, w0: 9, w1: 11, w2: 13, w3: 3},
			func(r *rand.Rand) uint64 { return uint64(r.IntN(84)) }, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got, want wpState

			got.reset(&tc.head, xsize)
			want.reset(&tc.head, xsize)

			if got.defaultW != tc.deflt {
				t.Fatalf("defaultW = %v, want %v", got.defaultW, tc.deflt)
			}

			r := rand.New(rand.NewPCG(3, 4))
			for i := range got.predErrors {
				for k := range got.predErrors[i] {
					e := tc.scale(r)
					got.predErrors[i][k] = uint32(e)
					want.predErrors[i][k] = uint32(e)
				}
			}
			for i := range got.errors {
				e := int32(r.Uint32() % 2048)
				got.errors[i] = e
				want.errors[i] = e
			}

			neighbor := func(x int) *predData {
				return &predData{
					left:          int32(r.IntN(4096)) - 2048,
					top:           int32(r.IntN(4096)) - 2048,
					topleft:       int32(r.IntN(4096)) - 2048,
					topright:      int32(r.IntN(4096)) - 2048,
					leftleft:      int32(r.IntN(4096)) - 2048,
					toptop:        int32(r.IntN(4096)) - 2048,
					toprightright: int32(r.IntN(4096)) - 2048,
				}
			}

			got.beginRow(y)
			want.beginRow(y)

			for x := range xsize {
				d1 := neighbor(x)
				d2 := *d1

				gp, gprop := got.predictAndProperty(x, d1)
				wp, wprop := refPredictAndProperty(&want, x, y, &d2)

				if gp != wp || gprop != wprop {
					t.Fatalf("x=%d: pred %d prop %d, want pred %d prop %d", x, gp, gprop, wp, wprop)
				}
				if got.prediction != want.prediction || got.pred != want.pred {
					t.Fatalf("x=%d: prediction %v pred %d, want %v pred %d",
						x, got.prediction, got.pred, want.prediction, want.pred)
				}

				correct := int32(r.IntN(4096) - 2048)
				got.updateErrors(correct, x)
				want.updateErrors(correct, x)

				if !equalInt32(got.errors, want.errors) || !equalUint32x4(got.predErrors, want.predErrors) {
					t.Fatalf("x=%d: tracked errors diverge", x)
				}
			}
		})
	}
}

func equalUint32x4(a, b [][4]uint32) bool {
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}

	return true
}

func equalInt32(a, b []int32) bool {
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}

	return true
}
