package jxl

import (
	"math"
	"sync"
)

func mirror1(i, n int) int {
	if i < 0 {
		return 0
	}
	if i >= n {
		return n - 1
	}

	return i
}

func gaborishRow(orow, trow, mrow, brow []float32, w, xa, xb int, w0, w1, w2 float32) {
	for x := xa; x < xb; x++ {
		l := mirror1(x-1, w)
		r := mirror1(x+1, w)

		orow[x] = mrow[x]*w0 +
			(trow[x]+mrow[l]+brow[x]+mrow[r])*w1 +
			(trow[l]+trow[r]+brow[l]+brow[r])*w2
	}
}

// gabKernel holds gaborish's per-plane constants.
type gabKernel struct {
	w0, w1, w2 float32
	x0, x1     int
	k          [3][8]float32
}

func newGabKernel(w int, weight1, weight2 float32) *gabKernel {
	total := 1 + weight1*4 + weight2*4
	g := &gabKernel{w0: 1 / total, w1: weight1 / total, w2: weight2 / total}

	if gaborishAsm != nil && w >= 24 {
		if e := (w - 1) &^ 7; e > 8 {
			g.x0, g.x1 = 8, e

			for i := range 8 {
				g.k[0][i], g.k[1][i], g.k[2][i] = g.w0, g.w1, g.w2
			}
		}
	}

	return g
}

// rows writes gaborish rows [y0, y1) of plane into out.
func (g *gabKernel) rows(plane, out []float32, w, h, y0, y1 int) {
	for y := y0; y < y1; y++ {
		top := mirror1(y-1, h) * w
		mid := y * w
		bot := mirror1(y+1, h) * w

		trow := plane[top : top+w]
		mrow := plane[mid : mid+w]
		brow := plane[bot : bot+w]
		orow := out[mid : mid+w]

		if g.x0 >= g.x1 {
			gaborishRow(orow, trow, mrow, brow, w, 0, w, g.w0, g.w1, g.w2)

			continue
		}

		gaborishAsm(&orow[g.x0], &trow[g.x0], &mrow[g.x0], &brow[g.x0], g.x1-g.x0, &g.k)
		gaborishRow(orow, trow, mrow, brow, w, 0, g.x0, g.w0, g.w1, g.w2)
		gaborishRow(orow, trow, mrow, brow, w, g.x1, w, g.w0, g.w1, g.w2)
	}
}

func gaborish(plane, scratch []float32, w, h, threads int, weight1, weight2 float32) []float32 {
	g := newGabKernel(w, weight1, weight2)

	overRows(threads, h, func(y0, y1 int) { g.rows(plane, scratch, w, h, y0, y1) })

	return scratch
}

func mirror(v, s int) int {
	for {
		switch {
		case v < 0:
			v = -v - 1
		case v >= s:
			v = s*2 - v - 1
		default:
			return v
		}
	}
}

const (
	epfMinSigma    = -3.90524291751269967465540850526868
	epfInvSigmaNum = -1.1715728752538099024
)

const epfRadius = 3

type epfPlanes struct {
	planes  [][]float32
	scales  []float32
	sigma   []float32
	sw      int
	w, h    int
	threads int

	arena *arena
	xoff  []int
	yoff  []int
	out   [][]float32
}

func (e *epfPlanes) init() {
	e.xoff = make([]int, e.w+2*epfRadius)
	for i := range e.xoff {
		e.xoff[i] = mirror(i-epfRadius, e.w)
	}

	e.yoff = make([]int, e.h+2*epfRadius)
	for i := range e.yoff {
		e.yoff[i] = mirror(i-epfRadius, e.h) * e.w
	}

	e.out = make([][]float32, len(e.planes))
	for i := range e.out {
		e.out[i] = e.arena.getDirty(e.w * e.h)
	}
}

func (e *epfPlanes) sigmaAt(x, y int) float32 {
	return e.sigma[(y>>3)*e.sw+(x>>3)]
}

func epfSadMul(x, y int, sm, bsm float32) float32 {
	if y%blockDim == 0 || y%blockDim == blockDim-1 ||
		x%blockDim == 0 || x%blockDim == blockDim-1 {
		return bsm
	}

	return sm
}

func (e *epfPlanes) pass1(sigmaScale, borderSadMul float32) {
	p := e.pass1Setup(sigmaScale, borderSadMul)

	overRows(e.threads, e.h, func(y0, y1 int) { p.rows(y0, y1) })

	e.planes, e.out = e.out, e.planes
}

// pass1Run is EPF pass 1 bound to its source and destination planes.
type pass1Run struct {
	e        *epfPlanes
	out      [][]float32
	sm, bsm  float32
	ax0, ax1 int
	dst, src [3]*float32
}

func (e *epfPlanes) pass1Setup(sigmaScale, borderSadMul float32) *pass1Run {
	sm := sigmaScale * 1.65
	bsm := sm * borderSadMul

	out := e.out

	ax0, ax1 := 0, 0

	if epf1Asm != nil {
		ax0, ax1 = e.asmSpan(2)
	}

	var dst, src [3]*float32

	if ax0 < ax1 {
		for c := range 3 {
			dst[c], src[c] = &out[c][0], &e.planes[c][0]
		}
	}

	return &pass1Run{e: e, out: out, sm: sm, bsm: bsm, ax0: ax0, ax1: ax1, dst: dst, src: src}
}

// rows computes pass-1 output rows [y0, y1).
func (p *pass1Run) rows(y0, y1 int) {
	e, out, sm, bsm, ax0, ax1 := p.e, p.out, p.sm, p.bsm, p.ax0, p.ax1
	dst, src := p.dst, p.src

	var sads [4]float32

	var rows, xs [7]int

	var mul [8]float32

	band := func(y, xa, xb int) {
		for x := xa; x < xb; x++ {
			for i := range xs {
				xs[i] = e.xoff[x+i]
			}

			sigma := e.sigmaAt(x, y)

			if epfMinSigma > sigma {
				for c := range e.planes {
					out[c][y*e.w+x] = e.planes[c][rows[3]+xs[3]]
				}

				continue
			}

			sads = [4]float32{}

			for c := range e.planes {
				pl := e.planes[c]
				s := e.scales[c]

				p20 := pl[rows[1]+xs[3]]
				p11 := pl[rows[2]+xs[2]]
				p21 := pl[rows[2]+xs[3]]
				p31 := pl[rows[2]+xs[4]]
				p02 := pl[rows[3]+xs[1]]
				p12 := pl[rows[3]+xs[2]]
				p22 := pl[rows[3]+xs[3]]
				p32 := pl[rows[3]+xs[4]]
				p42 := pl[rows[3]+xs[5]]
				p13 := pl[rows[4]+xs[2]]
				p23 := pl[rows[4]+xs[3]]
				p33 := pl[rows[4]+xs[4]]
				p24 := pl[rows[5]+xs[3]]

				sads[0] += s * (absF(p20-p21) + absF(p11-p12) + absF(p22-p21) +
					absF(p31-p32) + absF(p22-p23))
				sads[1] += s * (absF(p11-p21) + absF(p02-p12) + absF(p22-p12) +
					absF(p22-p32) + absF(p13-p23))
				sads[2] += s * (absF(p31-p21) + absF(p22-p12) + absF(p22-p32) +
					absF(p42-p32) + absF(p33-p23))
				sads[3] += s * (absF(p22-p21) + absF(p13-p12) + absF(p22-p23) +
					absF(p33-p32) + absF(p24-p23))
			}

			invSigma := sigma * epfSadMul(x, y, sm, bsm)
			w := float32(1)

			for i := range sads {
				sads[i] = max(sads[i]*invSigma+1, 0)
				w += sads[i]
			}

			for c := range e.planes {
				pl := e.planes[c]

				v := pl[rows[3]+xs[3]] +
					sads[3]*pl[rows[4]+xs[3]] +
					sads[2]*pl[rows[3]+xs[4]] +
					sads[1]*pl[rows[3]+xs[2]] +
					sads[0]*pl[rows[2]+xs[3]]

				out[c][y*e.w+x] = v / w
			}
		}
	}

	for y := y0; y < y1; y++ {
		for i := range rows {
			rows[i] = e.yoff[y+i]
		}

		if ax0 >= ax1 || y < 2 || y > e.h-3 {
			band(y, 0, e.w)

			continue
		}

		for i := range mul {
			mul[i] = epfSadMul(i, y, sm, bsm)
		}

		epf1Asm(&dst, &src, e.w, &e.sigma[0], e.sw, &mul[0], &e.scales[0], y, ax0, ax1)

		band(y, 0, ax0)
		band(y, ax1, e.w)
	}
}

func (e *epfPlanes) asmSpan(reach int) (int, int) {
	if len(e.planes) != 3 || e.w < 24 {
		return 0, 0
	}

	x1 := (e.w - reach) &^ 7
	if x1 <= 8 {
		return 0, 0
	}

	return 8, x1
}

func (e *epfPlanes) consts(k *[6][8]float32) {
	for i := range 8 {
		k[0][i], k[1][i], k[2][i] = e.scales[0], e.scales[1], e.scales[2]
		k[3][i] = 1
		k[4][i] = math.Float32frombits(0x7fffffff)
	}
}

func (e *epfPlanes) ptrs(dst, src *[3]*float32) {
	for c := range 3 {
		dst[c], src[c] = &e.out[c][0], &e.planes[c][0]
	}
}

func (e *epfPlanes) pass2(sigmaScale, borderSadMul float32) {
	sm := sigmaScale * 1.65
	bsm := sm * borderSadMul

	out := e.out

	offsets := [4][2]int{{0, -1}, {-1, 0}, {1, 0}, {0, 1}}

	ax0, ax1 := 0, 0

	var dst, src [3]*float32

	var k [6][8]float32

	if epf2Asm != nil {
		if ax0, ax1 = e.asmSpan(1); ax0 < ax1 {
			e.ptrs(&dst, &src)
			e.consts(&k)
		}
	}

	overRows(e.threads, e.h, func(y0, y1 int) {
		acc := make([]float32, len(e.planes))

		var rows, xs [7]int

		kb := k

		band := func(y, xa, xb int) {
			for x := xa; x < xb; x++ {
				for i := range xs {
					xs[i] = e.xoff[x+i]
				}

				sigma := e.sigmaAt(x, y)

				if epfMinSigma > sigma {
					for c := range e.planes {
						out[c][y*e.w+x] = e.planes[c][rows[3]+xs[3]]
					}

					continue
				}

				invSigma := sigma * epfSadMul(x, y, sm, bsm)
				w := float32(1)

				for c := range e.planes {
					acc[c] = e.planes[c][rows[3]+xs[3]]
				}

				for _, o := range offsets {
					var sad float32

					for c := range e.planes {
						pl := e.planes[c]
						sad += absF(pl[rows[o[1]+3]+xs[o[0]+3]]-pl[rows[3]+xs[3]]) * e.scales[c]
					}

					weight := max(sad*invSigma+1, 0)
					w += weight

					for c := range e.planes {
						acc[c] += weight * e.planes[c][rows[o[1]+3]+xs[o[0]+3]]
					}
				}

				for c := range e.planes {
					out[c][y*e.w+x] = acc[c] / w
				}
			}
		}

		for y := y0; y < y1; y++ {
			for i := range rows {
				rows[i] = e.yoff[y+i]
			}

			if ax0 >= ax1 || y < 1 || y > e.h-2 {
				band(y, 0, e.w)

				continue
			}

			for i := range kb[5] {
				kb[5][i] = epfSadMul(i, y, sm, bsm)
			}

			epf2Asm(&dst, &src, e.w, &e.sigma[0], e.sw, &kb, y, ax0, ax1)

			band(y, 0, ax0)
			band(y, ax1, e.w)
		}
	})

	e.planes, e.out = e.out, e.planes
}

func absF(v float32) float32 {
	return math.Float32frombits(math.Float32bits(v) &^ (1 << 31))
}

// gabStrip is the number of rows gaborishPass1 filters before running the
// EPF pass-1 rows they unlock, so both stages work on rows still in cache.
const gabStrip = 16

// gaborishPass1 runs gaborish on src into e.planes and then EPF pass 1, band
// by band, instead of as two full-frame passes. Pass 1 writes its output
// back into src, whose rows are dead once gaborish has read them: inside a
// band pass 1 trails gaborish by two rows, and the two rows at each inner
// band edge, which neighbouring bands still read, are filtered in a second
// phase after every band finishes. Each output row is computed by the same
// row functions as gaborish and pass1, so the result is identical. On
// return e.planes holds the pass-1 output (src) and e.out the gaborish
// planes, as after pass1.
func (e *epfPlanes) gaborishPass1(src [][]float32, gab []*gabKernel, sigmaScale, borderSadMul float32) {
	e.out = src

	p := e.pass1Setup(sigmaScale, borderSadMul)
	w, h := e.w, e.h

	n := min(e.threads, h/minRowsPerWorker)
	if n < 1 {
		n = 1
	}

	chunk := divCeil(h, n)

	// inner returns the pass-1 rows of band [y0, y1) that need only gaborish
	// rows of the same band: all of them at the image edges, where pass 1
	// mirrors, and all but two rows at an inner band edge.
	inner := func(y0, y1 int) (int, int) {
		lo, hi := y0, y1
		if y0 > 0 {
			lo = min(y0+2, y1)
		}
		if y1 < h {
			hi = y1 - 2
		}

		return lo, max(lo, hi)
	}

	bands := func(fn func(y0, y1 int)) {
		var wg sync.WaitGroup

		for y0 := 0; y0 < h; y0 += chunk {
			y1 := min(y0+chunk, h)

			if n == 1 {
				fn(y0, y1)

				continue
			}

			wg.Add(1)

			go func() {
				defer wg.Done()

				fn(y0, y1)
			}()
		}

		wg.Wait()
	}

	bands(func(y0, y1 int) {
		lo, hi := inner(y0, y1)
		done := lo

		for s := y0; s < y1; s += gabStrip {
			se := min(s+gabStrip, y1)

			for c, g := range gab {
				g.rows(src[c], e.planes[c], w, h, s, se)
			}

			// Pass-1 row y reads gaborish rows y-2..y+2, mirrored at the
			// bottom edge, so after rows [y0, se) it can run up to se-2.
			limit := hi
			if se < h {
				limit = min(hi, se-2)
			}

			if done < limit {
				p.rows(done, limit)
				done = limit
			}
		}
	})

	bands(func(y0, y1 int) {
		lo, hi := inner(y0, y1)

		if y0 < lo {
			p.rows(y0, lo)
		}

		if hi < y1 {
			p.rows(hi, y1)
		}
	})

	e.planes, e.out = e.out, e.planes
}
