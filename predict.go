package jxl

import "math/bits"

const (
	predZero = iota
	predWest
	predNorth
	predAvgWestNorth
	predSelect
	predGradient
	predWeighted
	predNorthEast
	predNorthWest
	predWestWest
	predAvgWestNorthWest
	predAvgNorthNorthWest
	predAvgNorthNorthEast
	predAvgAll
	numPredictors
)

type predData struct {
	left          int32
	top           int32
	toptop        int32
	topleft       int32
	topright      int32
	leftleft      int32
	toprightright int32
}

func clampedGradient(left, top, topleft int64) int64 {
	lo, hi := min(left, top), max(left, top)
	grad := left + top - topleft

	if topleft < lo {
		grad = hi
	}
	if topleft > hi {
		return lo
	}

	return grad
}

func predSelectOne(left, top, topleft int64) int64 {
	p := left + top - topleft

	if absInt64(p-left) < absInt64(p-top) {
		return left
	}

	return top
}

func absInt64(v int64) int64 {
	m := v >> 63

	return (v ^ m) - m
}

func predictOne(p uint8, d predData, wp int64) int64 {
	if p == predWeighted {
		return wp
	}
	if p == predZero {
		return 0
	}

	return predictOneSlow(p, d)
}

func predictOneSlow(p uint8, d predData) int64 {
	switch p {
	case predGradient:
		return clampedGradient(int64(d.left), int64(d.top), int64(d.topleft))
	case predWest:
		return int64(d.left)
	case predNorth:
		return int64(d.top)
	case predSelect:
		return predSelectOne(int64(d.left), int64(d.top), int64(d.topleft))
	case predWestWest:
		return int64(d.leftleft)
	case predNorthEast:
		return int64(d.topright)
	case predNorthWest:
		return int64(d.topleft)
	case predAvgWestNorth:
		return (int64(d.top) + int64(d.left)) / 2
	case predAvgWestNorthWest:
		return (int64(d.left) + int64(d.topleft)) / 2
	case predAvgNorthNorthWest:
		return (int64(d.top) + int64(d.topleft)) / 2
	case predAvgNorthNorthEast:
		return (int64(d.top) + int64(d.topright)) / 2
	default:
		return (6*int64(d.top) - 2*int64(d.toptop) + 7*int64(d.left) +
			int64(d.leftleft) + int64(d.toprightright) + 3*int64(d.topright) + 8) / 16
	}
}

const (
	wpNumPredictors = 4
	predExtraBits   = 3
	predictionRound = (1 << predExtraBits >> 1) - 1
)

var divLookup = [64]uint32{
	16777216, 8388608, 5592405, 4194304, 3355443, 2796202, 2396745, 2097152,
	1864135, 1677721, 1525201, 1398101, 1290555, 1198372, 1118481, 1048576,
	986895, 932067, 883011, 838860, 798915, 762600, 729444, 699050,
	671088, 645277, 621378, 599186, 578524, 559240, 541200, 524288,
	508400, 493447, 479349, 466033, 453438, 441505, 430185, 419430,
	409200, 399457, 390167, 381300, 372827, 364722, 356962, 349525,
	342392, 335544, 328965, 322638, 316551, 310689, 305040, 299593,
	294337, 289262, 284359, 279620, 275036, 270600, 266305, 262144,
}

type weightedHeader struct {
	p1c, p2c                     uint32
	p3ca, p3cb, p3cc, p3cd, p3ce uint32
	w0, w1, w2, w3               uint32
}

func defaultWeightedHeader() weightedHeader {
	return weightedHeader{
		p1c: 16, p2c: 10, p3ca: 7, p3cb: 7, p3cc: 7, p3cd: 0, p3ce: 0,
		w0: 0xd, w1: 0xc, w2: 0xc, w3: 0xc,
	}
}

func (h *weightedHeader) read(r *bitReader) {
	*h = defaultWeightedHeader()

	if r.bit() {
		return
	}

	h.p1c = uint32(r.bits(5))
	h.p2c = uint32(r.bits(5))
	h.p3ca = uint32(r.bits(5))
	h.p3cb = uint32(r.bits(5))
	h.p3cc = uint32(r.bits(5))
	h.p3cd = uint32(r.bits(5))
	h.p3ce = uint32(r.bits(5))
	h.w0 = uint32(r.bits(4))
	h.w1 = uint32(r.bits(4))
	h.w2 = uint32(r.bits(4))
	h.w3 = uint32(r.bits(4))
}

// errWeight12 and errWeight13 tabulate errorWeight for the two default
// predictor weights (13 and 12) over every error below 256. Small
// prediction errors dominate real images, so the four neighbor sums index
// these tables directly instead of running the log-and-reciprocal
// arithmetic per sample.
var errWeight12, errWeight13 = func() (t12, t13 [256]uint32) {
	for e := range t12 {
		t12[e] = errorWeight(uint32(e), 12)
		t13[e] = errorWeight(uint32(e), 13)
	}

	return t12, t13
}()

type wpState struct {
	prediction [wpNumPredictors]int64
	pred       int64
	xsize      int
	predErrors [][wpNumPredictors]uint32
	errors     []int32
	// Row-local windows over predErrors and errors, refreshed once per row by
	// beginRow so the per-pixel predictor and error update index them
	// directly instead of reslicing.
	curPE, prevPE   [][wpNumPredictors]uint32
	curErr, prevErr []int32
	w               [4]uint32
	p1c, p2c        int64
	p3c             [5]int64
	defaultW        bool
}

func (s *wpState) reset(h *weightedHeader, xsize int) {
	n := (xsize + 1) * 2

	if cap(s.predErrors) < n {
		s.predErrors = make([][wpNumPredictors]uint32, n)
		s.errors = make([]int32, n)
	}

	s.predErrors = s.predErrors[:n]
	s.errors = s.errors[:n]

	clear(s.predErrors)
	clear(s.errors)

	s.xsize = xsize
	s.w = [4]uint32{h.w0, h.w1, h.w2, h.w3}
	s.defaultW = s.w == [4]uint32{13, 12, 12, 12}
	s.p1c = int64(h.p1c)
	s.p2c = int64(h.p2c)
	s.p3c = [5]int64{int64(h.p3ca), int64(h.p3cb), int64(h.p3cc), int64(h.p3cd), int64(h.p3ce)}
}

// defaultCoefs reports whether the predictor runs with the default
// coefficients and weights, the shape decodeChannelNear specializes for.
func (s *wpState) defaultCoefs() bool {
	return s.defaultW && s.p3c == [5]int64{7, 7, 7, 0, 0}
}

// beginRow points the row-local windows at the error rows for row y. The two
// error rows alternate by y parity: the current row for an even y is the
// second window and for an odd y the first.
func (s *wpState) beginRow(y int) {
	curRow, prevRow := s.xsize+1, 0
	if y&1 != 0 {
		curRow, prevRow = 0, s.xsize+1
	}

	s.curPE = s.predErrors[curRow : curRow+s.xsize+1]
	s.prevPE = s.predErrors[prevRow : prevRow+s.xsize+1]
	s.curErr = s.errors[curRow : curRow+s.xsize+1]
	s.prevErr = s.errors[prevRow : prevRow+s.xsize+1]
}

func errorWeight(err, w uint32) uint32 {
	shift := uint32(bits.Len64(uint64(err)+1) - 1)
	if shift > 5 {
		shift -= 5
	} else {
		shift = 0
	}

	return 4 + ((w * divLookup[(err>>shift)&63]) >> shift)
}

func (s *wpState) predictAndPropertyGo(x int, d *predData) (int64, int32) {
	posNE := x
	if x+1 < s.xsize {
		posNE = x + 1
	}

	posNW := max(x-1, 0)

	prevPE := s.prevPE
	errN := &prevPE[x]
	errNE := &prevPE[posNE]
	errNW := &prevPE[posNW]

	e0 := errN[0] + errNE[0] + errNW[0]
	e1 := errN[1] + errNE[1] + errNW[1]
	e2 := errN[2] + errNE[2] + errNW[2]
	e3 := errN[3] + errNE[3] + errNW[3]

	var wt0, wt1, wt2, wt3 uint32

	if s.defaultW && (e0|e1|e2|e3) < 256 {
		wt0 = errWeight13[uint8(e0)]
		wt1 = errWeight12[uint8(e1)]
		wt2 = errWeight12[uint8(e2)]
		wt3 = errWeight12[uint8(e3)]
	} else {
		wt0 = errorWeight(e0, s.w[0])
		wt1 = errorWeight(e1, s.w[1])
		wt2 = errorWeight(e2, s.w[2])
		wt3 = errorWeight(e3, s.w[3])
	}

	curErr := s.curErr
	prevErr := s.prevErr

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

func (s *wpState) updateErrorsGo(correct int32, x int) {
	val := int64(correct) << predExtraBits
	s.curErr[x+1] = int32(s.pred - val)

	e0 := uint32((absInt64(s.prediction[0]-val) + predictionRound) >> predExtraBits)
	e1 := uint32((absInt64(s.prediction[1]-val) + predictionRound) >> predExtraBits)
	e2 := uint32((absInt64(s.prediction[2]-val) + predictionRound) >> predExtraBits)
	e3 := uint32((absInt64(s.prediction[3]-val) + predictionRound) >> predExtraBits)

	s.curPE[x] = [4]uint32{e0, e1, e2, e3}

	prev := &s.prevPE[x+1]
	prev[0] += e0
	prev[1] += e1
	prev[2] += e2
	prev[3] += e3
}
