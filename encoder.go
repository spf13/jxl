package jxl

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"io"
	"math"
	"sync"
)

func encodeFilter() restorationFilter {
	f := defaultRestorationFilter()
	f.gab = false
	f.epfIters = 0

	return f
}

func newEncodeFrame(m *imageMetadata, t *customTransformData, w, h int) (*frame, error) {
	f := &frame{predictor: predGradient}

	f.hdr.width, f.hdr.height = uint32(w), uint32(h)
	f.hdr.encoding = encVarDCT
	f.hdr.upsampling = 1
	f.hdr.groupSizeShift = 1
	f.hdr.pass.numPasses = 1
	f.hdr.xQMScale, f.hdr.bQMScale = 3, 2
	f.hdr.isLast = true
	f.hdr.flags = flagSkipAdaptiveLFSmoothing
	f.hdr.filter = encodeFilter()
	f.hdr.ecUpsampling = make([]uint32, len(m.extraChannels))
	f.hdr.ecBlending = make([]blendingInfo, len(m.extraChannels))

	for i := range f.hdr.ecUpsampling {
		f.hdr.ecUpsampling[i] = 1
	}

	f.lfQuant.factors = lfQuantDefault
	f.vardct = newVarDCT(f, t.opsin.quant, nil)

	v := f.vardct

	v.dq.tables = libraryTables
	v.bctx = blockContextMap{contextMap: defaultBlockContextMap, numLFContexts: 1, numContexts: 15}
	v.cmap = defaultColorCorrelation()
	v.numHistograms = 1
	v.xdm = powf(1/1.25, float32(f.hdr.xQMScale)-2)
	v.bdm = powf(1/1.25, float32(f.hdr.bQMScale)-2)

	v.passes = make([]varDCTPass, 1)

	for o := range numOrders {
		for c := range 3 {
			v.passes[0].orders[3*o+c] = naturalOrders[o]
		}
	}

	return f, nil
}

// fillXYB converts src to the padded XYB planes. Block rows are independent,
// so up to threads goroutines convert bands of them; every sample goes through
// the same arithmetic in the same order, so the planes do not depend on the
// thread count. A source that is not safe to read concurrently, one over an
// arbitrary image.Image.At, is read from one goroutine; the passes below that
// only touch the planes still band.
func (f *frame) fillXYB(fwd *xybForward, src rowSource, w, h, threads int) {
	v := f.vardct
	stride := v.bw * blockDim
	rows := v.bh * blockDim

	readThreads := threads
	if !src.safe {
		readThreads = 1
	}

	rowBufs := make([][3][]float32, bandWorkers(readThreads, v.bh, xybBandBlocks))

	overBands(readThreads, v.bh, xybBandBlocks, func(wk, by0, by1 int) {
		row := &rowBufs[wk]

		if row[0] == nil {
			for c := range 3 {
				row[c] = make([]float32, w)
			}
		}

		for y := by0 * blockDim; y < min(by1*blockDim, h); y++ {
			o := y * stride

			src.rows(y, row)

			for x := range w {
				r, g, b := row[0][x], row[1][x], row[2][x]

				v.pixels[0][o+x] = (fwd.inv[0]*r + fwd.inv[1]*g + fwd.inv[2]*b - fwd.scaledBias[0]) /
					fwd.intensityScale
				v.pixels[1][o+x] = (fwd.inv[3]*r + fwd.inv[4]*g + fwd.inv[5]*b - fwd.scaledBias[1]) /
					fwd.intensityScale
				v.pixels[2][o+x] = (fwd.inv[6]*r + fwd.inv[7]*g + fwd.inv[8]*b - fwd.scaledBias[2]) /
					fwd.intensityScale
			}

			for c := range 3 {
				edge := v.pixels[c][o+w-1]

				for x := w; x < stride; x++ {
					v.pixels[c][o+x] = edge
				}
			}
		}
	})

	// The rows below the image repeat its last row; they straddle at most
	// one band boundary, so copy them once every band is converted.
	for y := h; y < rows; y++ {
		o := y * stride

		for c := range 3 {
			copy(v.pixels[c][o:o+stride], v.pixels[c][(h-1)*stride:h*stride])
		}
	}

	// A band spans whole block rows, a multiple of 64 samples, so cbrtPlane
	// takes the same vector path on every band as on the whole plane.
	overBands(threads, v.bh, xybBandBlocks, func(_, by0, by1 int) {
		lo, hi := by0*blockDim*stride, by1*blockDim*stride

		for c := range 3 {
			cbrtPlane(v.pixels[c][lo:hi])
		}

		for i := lo; i < hi; i++ {
			l := v.pixels[0][i] + fwd.biasCbrt[0]
			m := v.pixels[1][i] + fwd.biasCbrt[1]

			v.pixels[0][i] = (l - m) / 2
			v.pixels[1][i] = (l + m) / 2
			v.pixels[2][i] += fwd.biasCbrt[2]
		}
	})
}

func (f *frame) blockToScratch(s *dctScratch, t hfTransform, bx, by int, lf *[3][]float32) bool {
	v := f.vardct
	cx, cy := t.blocks()
	stride := v.bw * blockDim
	bw, bh := cx*blockDim, cy*blockDim

	for c := range 3 {
		buf := s.block[c][:cx*cy*blockSize]

		for y := range bh {
			copy(buf[y*bw:], v.pixels[c][(by*blockDim+y)*stride+bx*blockDim:][:bw])
		}

		if !transformFromPixels(t, buf, lf[c], s.scratch) {
			return false
		}
	}

	return true
}

// blockRateCost estimates the bits spent on the block rect's AC coefficients
// when it is coded with transform t, and leaves the quantised coefficients in
// s for blockSSECost. It reports +Inf when the transform cannot cover the rect.
func (f *frame) blockRateCost(s *dctScratch, t hfTransform, bx, by int, lf *[3][]float32) float64 {
	v := f.vardct
	cx, cy := t.blocks()
	numCoeffs := cx * cy * blockSize

	if !f.blockToScratch(s, t, bx, by, lf) {
		return math.Inf(1)
	}

	v.quantizeBlock(s, t, v.quant.invGlobalScale(), uint32(v.rawQuant[by*v.bw+bx]),
		v.cmap.yToX(0), v.cmap.yToB(0), numCoeffs, 0)

	order := naturalOrders[hfShapeID[t]]
	rate := 0.0

	for c := range 3 {
		for k := cx * cy; k < numCoeffs; k++ {
			if q := s.coeffs[c][order[k]]; q != 0 {
				rate += 1 + log2Int(uint64(absInt32(q))+1)
			}
		}

		for k := range cx * cy {
			s.coeffs[c][order[k]] = 0
		}
	}

	return rate
}

// blockSSECost measures the pixel error of the quantised block the matching
// blockRateCost call left in s.
func (f *frame) blockSSECost(s *dctScratch, t hfTransform, bx, by int, lf *[3][]float32) float64 {
	v := f.vardct
	cx, cy := t.blocks()
	numCoeffs := cx * cy * blockSize
	bw, bh := cx*blockDim, cy*blockDim
	stride := v.bw * blockDim

	v.dequantBlock(s, t, v.quant.invGlobalScale(), uint32(v.rawQuant[by*v.bw+bx]),
		v.cmap.yToX(0), v.cmap.yToB(0), numCoeffs, 0)

	sse := 0.0

	for c := range 3 {
		transformToPixels(t, lf[c], s.block[c][:numCoeffs], s.scratch)

		for y := range bh {
			row := v.pixels[c][(by*blockDim+y)*stride+bx*blockDim:][:bw]

			for x, want := range row {
				d := float64(s.block[c][y*bw+x] - want)
				sse += d * d
			}
		}
	}

	return sse
}

// blockCost returns the estimated rate and pixel error of coding the block rect
// with transform t.
func (f *frame) blockCost(s *dctScratch, t hfTransform, bx, by int, lf *[3][]float32) (float64, float64) {
	rate := f.blockRateCost(s, t, bx, by, lf)
	if math.IsInf(rate, 1) {
		return rate, 0
	}

	return rate, f.blockSSECost(s, t, bx, by, lf)
}

const (
	transformRateMargin   = 0.7
	adaptiveQuantStrength = 0.2
	adaptiveQuantEffort   = 2
	predictorSearchEffort = 3
	treeLearnEffort       = 5
)

var transformLadder = [...]struct {
	shape  hfTransform
	effort int
}{
	{hfDCT32X32, 4},
	{hfDCT32X16, 5},
	{hfDCT16X32, 5},
	{hfDCT32X8, 6},
	{hfDCT8X32, 6},
	{hfDCT16X16, 3},
	{hfDCT16X8, 7},
	{hfDCT8X16, 7},
}

func transformCandidates(effort int) []hfTransform {
	var out []hfTransform

	for _, c := range transformLadder {
		if c.effort <= effort {
			out = append(out, c.shape)
		}
	}

	return out
}

func (f *frame) regionFree(bx, by, cx, cy int) bool {
	v := f.vardct

	if bx+cx > v.bw || by+cy > v.bh {
		return false
	}

	if bx+cx > (bx/32+1)*32 || by+cy > (by/32+1)*32 {
		return false
	}

	for iy := range cy {
		for ix := range cx {
			if v.transform[(by+iy)*v.bw+bx+ix] != invalidTransform {
				return false
			}
		}
	}

	return true
}

func newLFBuffers() [3][]float32 {
	var lf [3][]float32

	for c := range 3 {
		lf[c] = make([]float32, maxCoeffBlocks*maxCoeffBlocks)
	}

	return lf
}

func (f *frame) chooseTransforms(scratch []dctScratch, candidates []hfTransform) {
	v := f.vardct

	for i := range v.transform {
		v.transform[i] = invalidTransform
	}

	if len(candidates) == 0 {
		for i := range v.transform {
			v.transform[i] = uint8(hfDCT) | 128
		}

		return
	}

	rate8 := make([]float64, v.bw*v.bh)
	sse8 := make([]float64, v.bw*v.bh)

	nw, numGroups := len(scratch), f.hdr.numGroups()

	overTasks(nw, numGroups, func(w, g int) error {
		s, rc, lf := &scratch[w], f.blockGroupRect(g), newLFBuffers()

		for by := range rc.h {
			for bx := range rc.w {
				pos := (rc.y0+by)*v.bw + rc.x0 + bx

				rate8[pos], sse8[pos] = f.blockCost(s, hfDCT, rc.x0+bx, rc.y0+by, &lf)
			}
		}

		return nil
	})

	overTasks(nw, numGroups, func(w, g int) error {
		s, rc, lf := &scratch[w], f.blockGroupRect(g), newLFBuffers()

		for by := range rc.h {
			for bx := range rc.w {
				x, y := rc.x0+bx, rc.y0+by

				if v.transform[y*v.bw+x] != invalidTransform {
					continue
				}

				best, saving := hfDCT, 0.0

				for _, t := range candidates {
					cx, cy := t.blocks()

					if !f.regionFree(x, y, cx, cy) {
						continue
					}

					baseRate, baseSSE := 0.0, 0.0

					for iy := range cy {
						for ix := range cx {
							baseRate += rate8[(y+iy)*v.bw+x+ix]
							baseSSE += sse8[(y+iy)*v.bw+x+ix]
						}
					}

					rate := f.blockRateCost(s, t, x, y, &lf)

					// The rate tests are the cheap half of the acceptance
					// test, so a candidate that fails them never pays for the
					// pixel-domain error it cannot use.
					if !(rate < baseRate*transformRateMargin) || !(baseRate-rate > saving) {
						continue
					}

					if f.blockSSECost(s, t, x, y, &lf) <= baseSSE {
						best, saving = t, baseRate-rate
					}
				}

				cx, cy := best.blocks()

				for iy := range cy {
					for ix := range cx {
						id := uint8(best)

						if ix == 0 && iy == 0 {
							id |= 128
						}

						v.transform[(y+iy)*v.bw+x+ix] = id
					}
				}
			}
		}

		return nil
	})
}

// transformGroup quantizes the blocks of group g into s. With storeLF it also
// records their LF coefficients in v.lf; the second pass leaves v.lf alone, so
// the LF sections can be encoded concurrently with it.
func (f *frame) transformGroup(s *dctScratch, g int, storeLF bool) bool {
	v := f.vardct
	rc := f.blockGroupRect(g)
	lf := newLFBuffers()
	offset := 0

	for by := range rc.h {
		for bx := range rc.w {
			x, y := rc.x0+bx, rc.y0+by
			pos := y*v.bw + x

			if v.transform[pos] < 128 {
				continue
			}

			t := hfTransform(v.transform[pos] & 127)
			cx, cy := t.blocks()
			numCoeffs := cx * cy * blockSize

			if !f.blockToScratch(s, t, x, y, &lf) {
				return false
			}

			if storeLF {
				for c := range 3 {
					for iy := range cy {
						for ix := range cx {
							v.lf[c][(y+iy)*v.bw+x+ix] = lf[c][iy*cx+ix]
						}
					}
				}
			}

			v.quantizeBlock(s, t, v.quant.invGlobalScale(), uint32(v.rawQuant[pos]),
				v.cmap.yToX(0), v.cmap.yToB(0), numCoeffs, offset)

			order := naturalOrders[hfShapeID[t]]

			for c := range 3 {
				for k := range cx * cy {
					s.coeffs[c][offset+int(order[k])] = 0
				}
			}

			offset += numCoeffs
		}
	}

	return true
}

func codedBits(h *histograms, counts [][]uint32, codes *symbolWriter) int {
	total := 0

	for c, cnt := range counts {
		for t, n := range cnt {
			if n == 0 {
				continue
			}

			bits := logSumProbs
			if codes.codes != nil {
				bits = int(codes.codes[c][t].bits)
			} else if f := codes.tables[c].info[t].freq; f != 0 {
				bits = logSumProbs - int(log2Int(uint64(f)))
			}

			total += int(n) * (bits + h.uintConfigs[c].extraBits(uint32(t)))
		}
	}

	return total
}

func reserveGroups(sections []*bitWriter, perGroup []int, bits int) {
	values := 0

	for _, n := range perGroup {
		values += n
	}

	if values == 0 {
		return
	}

	for g, n := range perGroup {
		sections[g].reserve(bits/8*n/values + 64)
	}
}

// lfAlongside runs the LF section stream lf beside fn, the entropy tables and
// the second AC group pass, within the caller's thread budget n. The LF stream
// holds one goroutine, so fn gets n-1 workers and the two never run more than
// n goroutines at once. With one thread, or when fn reads what the LF encode
// writes, the two run in sequence and fn keeps all n.
func lfAlongside(n int, alongside bool, lf func(), fn func(workers int) error) error {
	if !alongside || n < 2 {
		lf()

		return fn(n)
	}

	done := make(chan struct{})

	go func() {
		defer close(done)

		lf()
	}()

	// Join the LF stream even when fn panics: it keeps writing the LF stream
	// and its own workers' state, and a recovering caller must not observe
	// that still in flight.
	defer func() { <-done }()

	return fn(n - 1)
}

func (f *frame) encodeSections(scratch []dctScratch) ([][]byte, error) {
	numLF := f.hdr.numLFGroups()
	numGroups := f.hdr.numGroups()

	nw := len(scratch)
	perWorker := make([][]valueCounts, nw)

	for i := range perWorker {
		perWorker[i] = f.acValues()
	}

	perGroup := make([]int, numGroups)

	err := overTasks(nw, numGroups, func(w, g int) error {
		if !f.transformGroup(&scratch[w], g, true) {
			return ErrUnsupported
		}

		n, err := f.collectACGroup(&scratch[w], g, perWorker[w])
		perGroup[g] = n

		return err
	})
	if err != nil {
		return nil, err
	}

	values := perWorker[0]

	for _, other := range perWorker[1:] {
		for i := range other {
			values[i].merge(&other[i])
		}
	}

	hist, counts := f.finishACHistograms(values)

	sections := make([]*bitWriter, 2+numLF+numGroups)

	for i := range sections {
		sections[i] = &bitWriter{}
	}

	hdr := groupHeader{wp: defaultWeightedHeader()}
	lfTree := channelTree(3, predGradient)
	metaTree := channelTree(4, predGradient)

	f.encodeLFGlobal(sections[0], &groupHeader{wp: defaultWeightedHeader()}, nil, nil)

	// The LF groups are one serial stream of work that only the frame size
	// splits, so it runs beside the AC groups rather than ahead of them. The
	// AC pass reads v.quantLF, which the LF encode writes when LF contexts are
	// in use; only then must it finish first.
	encodeLF := func() {
		for g := range numLF {
			f.encodeVarDCTLF(sections[1+g], g, &hdr, lfTree)
			f.encodeHFMetadata(sections[1+g], g, &hdr, metaTree)
		}
	}

	alongside := nw > 1 && f.vardct.bctx.numLFContexts <= 1

	err = lfAlongside(nw, alongside, encodeLF, func(workers int) error {
		codes := f.encodeHFGlobal(sections[1+numLF], hist, counts)

		if err := sections[1+numLF].err(); err != nil {
			return err
		}

		hist.resize(f.acContexts() + zeroDensityContextLimit - zeroDensityContextCount)

		reserveGroups(sections[2+numLF:], perGroup, codedBits(hist, counts, codes))

		writers := make([]symbolWriter, workers)

		dim := f.hdr.groupDim()
		gx, _ := f.hdr.sizeGroups()
		minShift, maxShift := f.hdr.pass.bracket(0)

		return overTasks(workers, numGroups, func(w, g int) error {
			if !f.transformGroup(&scratch[w], g, false) {
				return ErrUnsupported
			}

			sec := sections[2+numLF+g]

			if err := f.encodeVarDCTGroup(sec, g, &scratch[w], hist, codes, &writers[w], 0); err != nil {
				return err
			}

			if len(f.modular.channels) != 0 {
				f.encodeModularGroup(sec, f.groupRect(g%gx, g/gx, dim), minShift, maxShift,
					1+numLF*3+numQuantTables+g)
			}

			return sec.err()
		})
	})
	if err != nil {
		return nil, err
	}

	for _, sec := range sections {
		if err := sec.err(); err != nil {
			return nil, err
		}
	}

	if f.hdr.numTOCEntries() == 1 {
		var w bitWriter

		for _, sec := range sections {
			w.append(sec)
		}

		return [][]byte{w.bytes()}, w.err()
	}

	out := make([][]byte, len(sections))

	for i, sec := range sections {
		out[i] = sec.bytes()
	}

	return out, nil
}

type encodeParams struct {
	distance float32
	threads  int
	strength float32
	effort   int
	depth    uint32
	color    ColorSpace
	alpha    *alphaSource
}

func encodeVarDCTImage(src rowSource, w, h int, p encodeParams) ([]byte, error) {
	if w <= 0 || h <= 0 {
		return nil, ErrInvalid
	}

	var head fileHeader

	head.size = sizeHeader{xsize: uint32(w), ysize: uint32(h)}
	head.meta = defaultImageMetadata()
	head.transform = defaultCustomTransformData()

	enc, ok := p.color.encoding()
	if !ok {
		return nil, ErrInvalid
	}

	head.meta.color = enc

	if p.depth != 0 {
		head.meta.depth = bitDepth{bitsPerSample: p.depth}
	}

	if p.alpha != nil {
		ec := defaultExtraChannelInfo()
		ec.depth = bitDepth{bitsPerSample: p.alpha.bits}

		head.meta.extraChannels = []extraChannelInfo{ec}
	}

	f, err := newEncodeFrame(&head.meta, &head.transform, w, h)
	if err != nil {
		return nil, err
	}

	if p.alpha != nil {
		f.setAlpha(p.alpha, w, h)
	}

	params := newXYBParams(&head.transform.opsin, head.meta.tone.intensityTarget)

	// The decoder maps XYB onto the target primaries by mat; the encoder needs
	// its exact inverse, so compose the same matrix xybToRGB builds.
	mat, _, ok := xybOutputFor(&head.meta.color, params.mat, head.meta.tone.intensityTarget)
	if !ok {
		return nil, ErrInvalid
	}

	params.mat = mat

	fwd, ok := newXYBForward(&params)
	if !ok {
		return nil, ErrInvalid
	}

	effort := effortLevel(p.effort)
	strength := p.strength

	if effort < adaptiveQuantEffort {
		strength = 0
	}

	threads := numThreads(p.threads)

	f.fillXYB(&fwd, src, w, h, threads)
	f.setQuantField(p.distance, strength, threads)

	scratch := make([]dctScratch, min(threads, f.hdr.numGroups()))

	for i := range scratch {
		scratch[i].alloc(f)
	}

	f.chooseTransforms(scratch, transformCandidates(effort))
	f.adjustQuantField(p.distance)

	body, err := f.encodeSections(scratch)
	if err != nil {
		return nil, err
	}

	var out bitWriter

	head.write(&out)
	f.encode(&out, &head.meta, uint32(w), uint32(h), body)

	if err := out.err(); err != nil {
		return nil, err
	}

	return out.bytes(), nil
}

type sampleSource struct {
	rows  func(y int, dst [][]int32)
	extra int
	bits  uint32
}

func samples8(at func(x, y int) (uint8, uint8, uint8, uint8), extra int) func(int, [][]int32) {
	return func(y int, dst [][]int32) {
		for x := range dst[0] {
			r, g, b, a := at(x, y)

			dst[0][x], dst[1][x], dst[2][x] = int32(r), int32(g), int32(b)

			if extra != 0 {
				dst[3][x] = int32(a)
			}
		}
	}
}

func samples16(at func(x, y int) (uint16, uint16, uint16, uint16), extra int) func(int, [][]int32) {
	return func(y int, dst [][]int32) {
		for x := range dst[0] {
			r, g, b, a := at(x, y)

			dst[0][x], dst[1][x], dst[2][x] = int32(r), int32(g), int32(b)

			if extra != 0 {
				dst[3][x] = int32(a)
			}
		}
	}
}

func imageSamples(m image.Image) sampleSource {
	b := m.Bounds()
	bits := imageDepth(m)

	extra := 0
	if imageAlpha(m) != nil {
		extra = 1
	}

	switch src := m.(type) {
	case *image.NRGBA:
		return sampleSource{samples8(func(x, y int) (uint8, uint8, uint8, uint8) {
			c := src.NRGBAAt(b.Min.X+x, b.Min.Y+y)

			return c.R, c.G, c.B, c.A
		}, extra), extra, bits}
	case *image.RGBA:
		return sampleSource{samples8(func(x, y int) (uint8, uint8, uint8, uint8) {
			c := src.RGBAAt(b.Min.X+x, b.Min.Y+y)

			return unpremul8(c.R, c.A), unpremul8(c.G, c.A), unpremul8(c.B, c.A), c.A
		}, extra), extra, bits}
	case *image.Gray:
		return sampleSource{samples8(func(x, y int) (uint8, uint8, uint8, uint8) {
			v := src.GrayAt(b.Min.X+x, b.Min.Y+y).Y

			return v, v, v, 0xff
		}, extra), extra, bits}
	case *image.NRGBA64:
		return sampleSource{samples16(func(x, y int) (uint16, uint16, uint16, uint16) {
			c := src.NRGBA64At(b.Min.X+x, b.Min.Y+y)

			return c.R, c.G, c.B, c.A
		}, extra), extra, bits}
	case *image.RGBA64:
		return sampleSource{samples16(func(x, y int) (uint16, uint16, uint16, uint16) {
			c := src.RGBA64At(b.Min.X+x, b.Min.Y+y)

			return unpremul16(c.R, c.A), unpremul16(c.G, c.A), unpremul16(c.B, c.A), c.A
		}, extra), extra, bits}
	case *image.Gray16:
		return sampleSource{samples16(func(x, y int) (uint16, uint16, uint16, uint16) {
			v := src.Gray16At(b.Min.X+x, b.Min.Y+y).Y

			return v, v, v, 0xffff
		}, extra), extra, bits}
	default:
		return sampleSource{samples16(func(x, y int) (uint16, uint16, uint16, uint16) {
			c := color.NRGBA64Model.Convert(m.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA64)

			return c.R, c.G, c.B, c.A
		}, extra), extra, 16}
	}
}

func newModularFrame(m *imageMetadata, w, h int) *frame {
	f := &frame{predictor: predGradient}

	f.hdr.width, f.hdr.height = uint32(w), uint32(h)
	f.hdr.encoding = encModular
	f.hdr.upsampling = 1
	f.hdr.groupSizeShift = 1
	f.hdr.pass.numPasses = 1
	f.hdr.isLast = true
	f.hdr.filter = encodeFilter()
	f.hdr.ecUpsampling = make([]uint32, len(m.extraChannels))
	f.hdr.ecBlending = make([]blendingInfo, len(m.extraChannels))

	for i := range f.hdr.ecUpsampling {
		f.hdr.ecUpsampling[i] = 1
	}

	f.lfQuant.factors = lfQuantDefault
	f.modular.bitDepth = m.depth.bitsPerSample

	return f
}

func (f *frame) setModularSamples(src *sampleSource, w, h int) {
	n := 3 + src.extra

	rows := make([][]int32, n)
	f.modular.channels = make([]*modChannel, n)

	for c := range n {
		f.modular.channels[c] = newModChannel(w, h, 0, 0)
	}

	for y := range h {
		for c := range n {
			rows[c] = f.modular.channels[c].row(y)
		}

		src.rows(y, rows)
	}

	f.beginC = f.modular.firstGroupedChannel(f.hdr.groupDim())
}

func (f *frame) encodeModularSections() ([][]byte, error) {
	numLF := f.hdr.numLFGroups()
	numGroups := f.hdr.numGroups()

	sections := make([]*bitWriter, 2+numLF+numGroups)

	for i := range sections {
		sections[i] = &bitWriter{}
	}

	hdr := groupHeader{
		useGlobalTree: true,
		wp:            defaultWeightedHeader(),
		transforms:    []modTransform{{id: xformRCT, rctType: rctYCoCg}},
	}

	groupHdr := groupHeader{useGlobalTree: true, wp: defaultWeightedHeader()}

	tree := f.modularTree(0, len(f.modular.channels))

	dim := f.hdr.groupDim()
	gx, _ := f.hdr.sizeGroups()
	minShift, maxShift := f.hdr.pass.bracket(0)

	groupID := func(g int) int { return 1 + numLF*3 + numQuantTables + g }
	groupAt := func(g int) rect { return f.groupRect(g%gx, g/gx, dim) }

	nw := min(numThreads(f.threads), max(numGroups, 1))
	perWorker := make([][]valueCounts, nw)

	leaves := (len(tree.nodes) + 1) / 2

	for i := range perWorker {
		perWorker[i] = make([]valueCounts, leaves)
	}

	if f.beginC > 0 && !f.modular.countResiduals(&hdr, tree, 0, f.beginC, perWorker[0]) {
		return nil, ErrInvalid
	}

	err := overTasks(nw, numGroups, func(w, g int) error {
		sub := f.modularGroupImage(groupAt(g), minShift, maxShift)

		if len(sub.channels) == 0 {
			return nil
		}

		if !sub.countResiduals(&groupHdr, tree, groupID(g), len(sub.channels), perWorker[w]) {
			return ErrInvalid
		}

		return nil
	})
	if err != nil {
		return nil, err
	}

	values := perWorker[0]

	for _, other := range perWorker[1:] {
		for i := range other {
			values[i].merge(&other[i])
		}
	}

	codes := f.encodeLFGlobal(sections[0], &hdr, tree, values)

	if err := sections[0].err(); err != nil {
		return nil, err
	}

	writers := make([]symbolWriter, nw)

	err = overTasks(nw, numGroups, func(w, g int) error {
		sub := f.modularGroupImage(groupAt(g), minShift, maxShift)

		if len(sub.channels) == 0 {
			return nil
		}

		sec := sections[2+numLF+g]

		groupHdr.write(sec)

		if err := sec.err(); err != nil {
			return err
		}

		sub.encodeSymbols(sec, &groupHdr, tree, groupID(g), len(sub.channels), codes, &writers[w])

		return sec.err()
	})
	if err != nil {
		return nil, err
	}

	for _, sec := range sections {
		if err := sec.err(); err != nil {
			return nil, err
		}
	}

	if f.hdr.numTOCEntries() == 1 {
		var w bitWriter

		for _, sec := range sections {
			w.append(sec)
		}

		return [][]byte{w.bytes()}, w.err()
	}

	out := make([][]byte, len(sections))

	for i, sec := range sections {
		out[i] = sec.bytes()
	}

	return out, nil
}

func encodeModularImage(src *sampleSource, w, h int, p encodeParams) ([]byte, error) {
	if w <= 0 || h <= 0 {
		return nil, ErrInvalid
	}

	var head fileHeader

	head.size = sizeHeader{xsize: uint32(w), ysize: uint32(h)}
	head.meta = defaultImageMetadata()
	head.meta.xybEncoded = false
	head.meta.depth = bitDepth{bitsPerSample: src.bits}
	head.transform = defaultCustomTransformData()

	enc, ok := p.color.encoding()
	if !ok {
		return nil, ErrInvalid
	}

	head.meta.color = enc

	if src.extra != 0 {
		ec := defaultExtraChannelInfo()
		ec.depth = head.meta.depth

		head.meta.extraChannels = []extraChannelInfo{ec}
	}

	f := newModularFrame(&head.meta, w, h)
	f.threads = p.threads

	f.setModularSamples(src, w, h)

	if !f.modular.forwardRCT(0) {
		return nil, ErrInvalid
	}

	wp := defaultWeightedHeader()
	effort := effortLevel(p.effort)

	f.predictors = f.modular.choosePredictors(&wp, 0, effort)

	if effort >= treeLearnEffort {
		f.learned = f.modular.learnTree(&wp, f.predictors)

		if f.learned == nil {
			return nil, ErrInvalid
		}
	}

	body, err := f.encodeModularSections()
	if err != nil {
		return nil, err
	}

	var out bitWriter

	head.write(&out)
	f.encode(&out, &head.meta, uint32(w), uint32(h), body)

	if err := out.err(); err != nil {
		return nil, err
	}

	return out.bytes(), nil
}

// ColorSpace names a CICP color space the encoder tags its codestream with.
// It selects both the colorEncoding written in the image metadata and, for
// VarDCT, the transfer function the input samples are linearized with.
type ColorSpace int

const (
	// ColorSRGB is D65 sRGB primaries with the sRGB transfer function, the
	// default.
	ColorSRGB ColorSpace = iota
	// ColorDisplayP3 is D65 Display P3 primaries with the sRGB transfer
	// function.
	ColorDisplayP3
	// ColorBT2020 is D65 BT.2020 primaries with the BT.709 transfer function.
	ColorBT2020
	// ColorLinearSRGB is D65 sRGB primaries with the linear transfer
	// function.
	ColorLinearSRGB
)

// EncodeOptions controls the encoder. The zero value is a reasonable default.
type EncodeOptions struct {
	// Quality runs from 1 to 100, where 100 is the least lossy. Zero means
	// DefaultQuality.
	Quality int
	// Distance is the Butteraugli target distance of the lossy VarDCT encoder.
	// When positive it overrides Quality, so 0.5 gives visually lossless
	// output and 1.0 the default. It must not be negative, NaN or infinite.
	// Lossless ignores it.
	Distance float32
	// Effort runs from 1 to MaxEffort, spending encode time on a wider block
	// search for a smaller file at the same quality. Zero means DefaultEffort,
	// higher values are clamped.
	Effort int
	// Lossless reproduces the source samples exactly, ignoring Quality and
	// Distance.
	Lossless bool
	// Threads bounds the goroutines encoding one frame. Zero means GOMAXPROCS,
	// one encodes serially. Any other value reads the pixels of the stdlib
	// image types from several goroutines at once; any other image.Image is
	// read from one goroutine, since its At need not be safe to call
	// concurrently.
	Threads int
	// Color is the CICP color space of the input, ColorSRGB by default.
	// With ColorSRGB and ColorDisplayP3, 16-bit samples are sRGB transfer
	// encoded, not linear: Encode linearizes them with srgbToLinear. Linear
	// 16-bit samples belong to ColorLinearSRGB.
	Color ColorSpace
	// EXIF holds raw TIFF bytes, as RawExif returns them, to store in the
	// file. A leading Exif\x00\x00 header is stripped. Setting it, like XMP,
	// makes Encode write an ISOBMFF container instead of a bare codestream.
	EXIF []byte
	// XMP holds a raw XMP packet, as RawXMP returns it, to store in the file.
	XMP []byte
}

const (
	// DefaultQuality is the quality used when EncodeOptions.Quality is zero.
	DefaultQuality = 90
	// DefaultEffort is the effort used when EncodeOptions.Effort is zero.
	DefaultEffort = 7
	// MaxEffort is the highest effort the encoder implements.
	MaxEffort = 7
)

func effortLevel(e int) int {
	if e == 0 {
		return DefaultEffort
	}

	return min(max(e, 1), MaxEffort)
}

func encodeOptions(opts []EncodeOptions) EncodeOptions {
	var o EncodeOptions

	if len(opts) > 0 {
		o = opts[0]
	}

	if o.Quality == 0 {
		o.Quality = DefaultQuality
	}

	o.Effort = effortLevel(o.Effort)

	return o
}

// validate rejects options the encoder cannot represent and normalizes the
// EXIF payload to raw TIFF bytes.
func (o *EncodeOptions) validate() error {
	if math.IsNaN(float64(o.Distance)) || math.IsInf(float64(o.Distance), 0) || o.Distance < 0 {
		return fmt.Errorf("%w: encode distance %v", ErrInvalid, o.Distance)
	}

	if _, ok := o.Color.encoding(); !ok {
		return fmt.Errorf("%w: encode color space %d", ErrInvalid, o.Color)
	}

	if len(o.EXIF) != 0 {
		tiff := bytes.TrimPrefix(o.EXIF, []byte("Exif\x00\x00"))
		if !isTIFFHeader(tiff) {
			return fmt.Errorf("%w: exif is not a TIFF payload", ErrInvalid)
		}

		o.EXIF = tiff
	}

	return nil
}

func qualityToDistance(q int) float32 {
	f := float32(min(max(q, 1), 100))

	if f >= 30 {
		return 0.1 + (100-f)*0.09
	}

	return 53.0/3000*f*f - 23.0/20*f + 25
}

// linearTable16 maps every 16-bit sample to linear light through conv, which
// receives the sample scaled into [0,1]. Each entry is computed exactly as the
// scalar path does, so the table is bit-identical; building one costs a
// math.Pow per sample value, paid once on the first 16-bit encode.
func linearTable16(conv func(uint32) float32) *[1 << 16]float32 {
	t := new([1 << 16]float32)

	for v := range t {
		t[v] = conv(uint32(v))
	}

	return t
}

// srgb16Linear and bt70916Linear hold the tables 16-bit input reads. They are
// built on first use: eagerly, every decode-only importer would pay their
// 512 KiB and build time for tables it never reads.
var (
	srgb16Linear = sync.OnceValue(func() *[1 << 16]float32 {
		return linearTable16(func(v uint32) float32 { return srgbToLinear(float32(v) / 65535) })
	})
	bt70916Linear = sync.OnceValue(func() *[1 << 16]float32 {
		return linearTable16(func(v uint32) float32 { return bt709ToLinear(float32(v) / 65535) })
	})
)

// srgb8Linear holds the table entry for every 8-bit sRGB sample, the value an
// 8-bit source's c*0x101 scaling lands on. Keeping those lookups in a
// kilobyte of table instead of scattered across the 16-bit one keeps 8-bit
// input from costing more than it did per-sample, and computing them directly
// leaves the 16-bit table unbuilt for 8-bit input.
var srgb8Linear = func() (t [256]float32) {
	for i := range t {
		t[i] = srgbToLinear(float32(i*0x101) / 65535)
	}

	return t
}()

// linearFrom16 returns the linear light of a 16-bit sRGB sample. The row
// readers pass at most 0xffff, since color.NRGBA64Model truncates what
// image.Image.At returns; a larger sample takes the scalar path.
func linearFrom16(v uint32) float32 {
	if v <= 0xffff {
		if v>>8 == v&0xff {
			return srgb8Linear[v>>8]
		}

		return srgb16Linear()[v]
	}

	return srgbToLinear(float32(v) / 65535)
}

// linearizerFor returns the transfer function that undoes the one the decoder
// applies to a codestream tagged with c. depth16 says the samples come from a
// 16-bit source, whose table is then resolved once here so no sample re-enters
// the lazy initializer; 8-bit input, the common case, builds none.
func linearizerFor(c ColorSpace, depth16 bool) func(uint32) float32 {
	switch c {
	case ColorBT2020:
		if !depth16 {
			return func(v uint32) float32 { return bt709ToLinear(float32(v) / 65535) }
		}

		t := bt70916Linear()

		return func(v uint32) float32 {
			if v <= 0xffff {
				return t[v]
			}

			return bt709ToLinear(float32(v) / 65535)
		}
	case ColorLinearSRGB:
		return func(v uint32) float32 { return float32(v) / 65535 }
	default:
		if !depth16 {
			return linearFrom16
		}

		t := srgb16Linear()

		return func(v uint32) float32 {
			if v>>8 == v&0xff {
				return srgb8Linear[v>>8]
			}

			if v <= 0xffff {
				return t[v]
			}

			return srgbToLinear(float32(v) / 65535)
		}
	}
}

// rowSource reads row y of RGB samples into rgb. safe reports whether rows may
// run on several goroutines at once: the stdlib pixel accessors only read
// their image's slices, but an arbitrary image.Image.At need not be safe to
// call concurrently, so a source built over one stays on a single goroutine.
type rowSource struct {
	rows func(y int, rgb *[3][]float32)
	safe bool
}

// linearRows converts rows read by at, which must be safe to call from several
// goroutines at once.
func linearRows(at func(x, y int) (uint32, uint32, uint32), conv func(uint32) float32) rowSource {
	return rowSource{safe: true, rows: func(y int, rgb *[3][]float32) {
		for x := range rgb[0] {
			r, g, b := at(x, y)

			rgb[0][x] = conv(r)
			rgb[1][x] = conv(g)
			rgb[2][x] = conv(b)
		}
	}}
}

// atRows is linearRows over an arbitrary image.Image.At, which the encoder
// reads from one goroutine only.
func atRows(at func(x, y int) (uint32, uint32, uint32), conv func(uint32) float32) rowSource {
	src := linearRows(at, conv)
	src.safe = false

	return src
}

type alphaSource struct {
	rows func(y int, dst []int32)
	bits uint32
}

func imageDepth(m image.Image) uint32 {
	switch m.(type) {
	case *image.NRGBA64, *image.RGBA64, *image.Gray16:
		return 16
	default:
		return 8
	}
}

func alphaRows(m image.Image) (func(y int, dst []int32), uint32) {
	b := m.Bounds()

	switch src := m.(type) {
	case *image.NRGBA:
		return func(y int, dst []int32) {
			for x := range dst {
				dst[x] = int32(src.NRGBAAt(b.Min.X+x, b.Min.Y+y).A)
			}
		}, 8
	case *image.RGBA:
		return func(y int, dst []int32) {
			for x := range dst {
				dst[x] = int32(src.RGBAAt(b.Min.X+x, b.Min.Y+y).A)
			}
		}, 8
	case *image.NRGBA64:
		return func(y int, dst []int32) {
			for x := range dst {
				dst[x] = int32(src.NRGBA64At(b.Min.X+x, b.Min.Y+y).A)
			}
		}, 16
	case *image.RGBA64:
		return func(y int, dst []int32) {
			for x := range dst {
				dst[x] = int32(src.RGBA64At(b.Min.X+x, b.Min.Y+y).A)
			}
		}, 16
	case *image.Gray, *image.Gray16, *image.YCbCr, *image.CMYK:
		return nil, 0
	default:
		return func(y int, dst []int32) {
			for x := range dst {
				_, _, _, a := m.At(b.Min.X+x, b.Min.Y+y).RGBA()

				dst[x] = int32(a)
			}
		}, 16
	}
}

func imageAlpha(m image.Image) *alphaSource {
	rows, bits := alphaRows(m)
	if rows == nil {
		return nil
	}

	if o, ok := m.(interface{ Opaque() bool }); ok {
		if o.Opaque() {
			return nil
		}

		return &alphaSource{rows, bits}
	}

	b := m.Bounds()
	row := make([]int32, b.Dx())
	opaque := int32(1)<<bits - 1

	for y := range b.Dy() {
		rows(y, row)

		for _, v := range row {
			if v != opaque {
				return &alphaSource{rows, bits}
			}
		}
	}

	return nil
}

// unpremul16 returns the sample color.NRGBA64Model reads from a premultiplied
// 16-bit value and its alpha.
func unpremul16(v, a uint16) uint16 {
	switch a {
	case 0xffff:
		return v
	case 0:
		return 0
	}

	return uint16(uint32(v) * 0xffff / uint32(a))
}

// unpremul8 is unpremul16 for premultiplied 8-bit samples, matching what
// color.NRGBAModel reads from them.
func unpremul8(v, a uint8) uint8 {
	switch a {
	case 0xff:
		return v
	case 0:
		return 0
	}

	return uint8(uint32(v) * 0xffff / uint32(a) >> 8)
}

func imageRows(m image.Image) rowSource { return imageRowsFor(m, ColorSRGB) }

func imageRowsFor(m image.Image, c ColorSpace) rowSource {
	b := m.Bounds()
	conv := linearizerFor(c, imageDepth(m) == 16)

	linear := func(at func(x, y int) (uint32, uint32, uint32)) rowSource {
		return linearRows(at, conv)
	}

	switch src := m.(type) {
	case *image.NRGBA:
		return linear(func(x, y int) (uint32, uint32, uint32) {
			c := src.NRGBAAt(b.Min.X+x, b.Min.Y+y)

			return uint32(c.R) * 0x101, uint32(c.G) * 0x101, uint32(c.B) * 0x101
		})
	case *image.RGBA:
		return linear(func(x, y int) (uint32, uint32, uint32) {
			c := src.RGBAAt(b.Min.X+x, b.Min.Y+y)

			return uint32(unpremul8(c.R, c.A)) * 0x101, uint32(unpremul8(c.G, c.A)) * 0x101,
				uint32(unpremul8(c.B, c.A)) * 0x101
		})
	case *image.NRGBA64:
		return linear(func(x, y int) (uint32, uint32, uint32) {
			c := src.NRGBA64At(b.Min.X+x, b.Min.Y+y)

			return uint32(c.R), uint32(c.G), uint32(c.B)
		})
	case *image.RGBA64:
		return linear(func(x, y int) (uint32, uint32, uint32) {
			c := src.RGBA64At(b.Min.X+x, b.Min.Y+y)

			return uint32(unpremul16(c.R, c.A)), uint32(unpremul16(c.G, c.A)),
				uint32(unpremul16(c.B, c.A))
		})
	case *image.Gray:
		return linear(func(x, y int) (uint32, uint32, uint32) {
			r, g, bl, _ := src.GrayAt(b.Min.X+x, b.Min.Y+y).RGBA()

			return r, g, bl
		})
	case *image.Gray16:
		return linear(func(x, y int) (uint32, uint32, uint32) {
			r, g, bl, _ := src.Gray16At(b.Min.X+x, b.Min.Y+y).RGBA()

			return r, g, bl
		})
	case *image.YCbCr:
		return linear(func(x, y int) (uint32, uint32, uint32) {
			r, g, bl, _ := src.YCbCrAt(b.Min.X+x, b.Min.Y+y).RGBA()

			return r, g, bl
		})
	default:
		// An arbitrary image.Image reads through At, which need not be safe
		// to call from several goroutines at once.
		return atRows(func(x, y int) (uint32, uint32, uint32) {
			c := color.NRGBA64Model.Convert(m.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA64)

			return uint32(c.R), uint32(c.G), uint32(c.B)
		}, conv)
	}
}

// Encode writes m as a JPEG XL file, lossy VarDCT by default and Modular when
// EncodeOptions.Lossless is set. Samples are in EncodeOptions.Color, sRGB by
// default; with ColorSRGB and ColorDisplayP3 a 16-bit input holds sRGB transfer
// encoded samples, never linear ones. An alpha channel is kept losslessly, and
// dropped when every pixel is opaque. With EncodeOptions.EXIF or XMP set the
// codestream is wrapped in an ISOBMFF container, otherwise it is written bare.
func Encode(w io.Writer, m image.Image, opts ...EncodeOptions) error {
	o := encodeOptions(opts)

	if err := o.validate(); err != nil {
		return err
	}

	b := m.Bounds()
	width, height := b.Dx(), b.Dy()

	if width <= 0 || height <= 0 {
		return ErrInvalid
	}

	distance := qualityToDistance(o.Quality)
	if o.Distance > 0 {
		distance = o.Distance
	}

	p := encodeParams{
		distance: distance,
		threads:  o.Threads,
		strength: adaptiveQuantStrength,
		effort:   o.Effort,
		depth:    imageDepth(m),
		color:    o.Color,
		alpha:    imageAlpha(m),
	}

	var (
		data []byte
		err  error
	)

	if o.Lossless {
		src := imageSamples(m)
		data, err = encodeModularImage(&src, width, height, p)
	} else {
		data, err = encodeVarDCTImage(imageRowsFor(m, o.Color), width, height, p)
	}

	if err != nil {
		return err
	}

	if len(o.EXIF) > 0 || len(o.XMP) > 0 {
		data = containerize(data, o.EXIF, o.XMP)
	}

	_, err = w.Write(data)

	return err
}
