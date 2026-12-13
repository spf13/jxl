package jxl

import (
	"bytes"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func seedJXLFiles(f *testing.F, globs ...string) {
	f.Helper()

	for _, g := range globs {
		paths, err := filepath.Glob(g)
		if err != nil {
			f.Fatal(err)
		}

		for _, p := range paths {
			if b, err := os.ReadFile(p); err == nil {
				f.Add(b)
			}
		}
	}
}

func FuzzContainerBoxes(f *testing.F) {
	stream := []byte("\xff\x0acodestream")

	tiffLE := []byte{
		'I', 'I', 42, 0, 8, 0, 0, 0,
		1, 0,
		0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0,
		0, 0, 0, 0,
	}
	exifBox := append([]byte{0, 0, 0, 0}, tiffLE...)

	f.Add(bytes.Join([][]byte{[]byte(sigContainer), ftyp(), box("jxlc", stream)}, nil))
	f.Add(bytes.Join([][]byte{[]byte(sigContainer), ftyp(), box("jxlc", stream), box("Exif", exifBox), box("xml ", []byte("<x/>"))}, nil))
	f.Add(bytes.Join([][]byte{[]byte(sigContainer), ftypV1(), jxlp(1, true, stream[5:]), jxlp(0, false, stream[:5])}, nil))
	f.Add(bytes.Join([][]byte{[]byte(sigContainer), ftyp(), box("brob", []byte("Exif"), []byte{0x0b, 0x02, 0x80, 'a', 0x03}), boxLarge("jxlc", stream)}, nil))
	f.Add(bytes.Join([][]byte{ftyp(), box("jxll", []byte{10}), box("jxlc", stream)}, nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if c, err := readContainer(data, false); err == nil && c.codestream == nil {
			t.Fatal("partial=false returned nil error and nil codestream")
		}

		if c, err := readContainer(data, true); err == nil && c.codestream == nil {
			t.Fatal("partial=true returned nil error and nil codestream")
		}

		if raw, err := RawExif(bytes.NewReader(data)); err == nil && len(raw) > maxMetadataSize {
			t.Fatalf("RawExif exceeded limit: %d", len(raw))
		}

		if raw, err := RawXMP(bytes.NewReader(data)); err == nil && len(raw) > maxMetadataSize {
			t.Fatalf("RawXMP exceeded limit: %d", len(raw))
		}

		_, _ = DecodeExif(bytes.NewReader(data))
	})
}

func FuzzHeaders(f *testing.F) {
	seedJXLFiles(f, "testdata/streams/*.jxl")
	f.Add([]byte{0xff, 0x0a, 0x00, 0x00})
	f.Add([]byte{0xff, 0x0a, 0x04, 0x10, 0x80, 0x00})

	f.Fuzz(func(t *testing.T, data []byte) {
		_, _ = decodeConfig(data)

		r := newBitReader(data)
		var fh fileHeader
		fh.read(r)
		if r.err() == nil {
			var frh frameHeader
			frh.read(r, &fh.meta, fh.size.xsize, fh.size.ysize)
			if r.err() == nil && int64(frh.width)*int64(frh.height) <= 1<<18 {
				var tc toc
				tc.read(r, frh.numTOCEntries())
			}
		}

		// Direct bitReader edge cases: extensions, str, split, f16, u64.
		r2 := newBitReader(data)
		_ = r2.u64()
		_ = r2.f16()
		_ = r2.str()
		r2.extensions()
		if len(data) > 0 {
			n := int(data[0]) - 16
			_ = r2.split(n)
		}
	})
}

func FuzzEntropy(f *testing.F) {
	f.Add([]byte{0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00})
	f.Add([]byte{0x01, 0x00, 0x10, 0x00, 0x00, 0x13, 0x00, 0x00})
	f.Add([]byte{0x03, 0xff, 0x55, 0xaa, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0})
	seedJXLFiles(f, "testdata/streams/gray_lossless.jxl", "testdata/streams/dct_small.jxl")

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 2 {
			return
		}

		mode := data[0] & 7
		numCtx := int(data[1]&31) + 1
		payload := data[2:]

		switch mode {
		case 0, 1:
			allowLZ77 := mode == 1
			r := newBitReader(payload)
			var h histograms
			h.read(r, numCtx, allowLZ77)
			if r.err() != nil {
				return
			}

			var sr symbolReader
			sr.init(&h, r, 16)
			for i := range 64 {
				ctx := i % numCtx
				if i&1 == 0 {
					_ = sr.readUnsigned(&h, r, ctx)
				} else {
					_ = sr.readSigned(&h, r, ctx)
				}
				if r.err() != nil {
					return
				}
			}
			_ = sr.checkFinalState(&h, r)

		case 2:
			r := newBitReader(payload)
			alSize := int(data[1]) + 1
			var ht huffTable
			ht.read(r, alSize)
			if r.err() != nil || len(ht.entries) == 0 {
				return
			}
			for range 64 {
				_ = ht.decode(r)
				if r.err() != nil {
					return
				}
			}

		case 3:
			r := newBitReader(payload)
			logAlpha := int(data[1]&3) + 5
			numH := int((data[1]>>2)&7) + 1
			var ac ansCodes
			ac.read(r, numH, logAlpha)
			if r.err() != nil {
				return
			}
			var ar ansReader
			ar.init(r)
			for i := range 64 {
				_ = ar.decode(&ac, r, i%numH)
				if r.err() != nil {
					return
				}
			}
			_ = ar.checkFinalState()

		case 4:
			r := newBitReader(payload)
			_ = decodeContextMap(r, numCtx)

		case 5:
			r := newBitReader(payload)
			n := int(data[1]&63) + 1
			_ = readTOCPermutation(r, n)

		case 6:
			r := newBitReader(payload)
			logAlpha := int(data[1]&7) + 5
			var hu hybridUint
			hu.read(r, logAlpha)
			if r.err() != nil {
				return
			}
			for i := range 32 {
				sym := uint32(i)
				if i < len(payload) {
					sym = uint32(payload[i])
				}
				_ = hu.decode(sym, r)
			}

		default:
			r := newBitReader(payload)
			var h huffmanCodes
			h.read(r, min(numCtx, 8))
			if r.err() != nil {
				return
			}
			for i := range 32 {
				if len(h.tables[i%len(h.tables)].entries) == 0 {
					t.Fatal("huffmanCodes.read succeeded with empty table")
				}
				_ = h.decode(r, i%len(h.tables))
				if r.err() != nil {
					return
				}
			}
		}
	})
}

func FuzzModular(f *testing.F) {
	f.Add([]byte{0x04, 0x04, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00})
	f.Add([]byte{0x08, 0x08, 0x01, 0x01, 0x02, 0x03, 0x04, 0x05})
	seedJXLFiles(f, "testdata/streams/rgb_lossless.jxl", "testdata/streams/gray_lossless.jxl",
		"testdata/streams/tree_rct.jxl", "testdata/streams/tree_squeeze.jxl", "testdata/streams/tree_plain.jxl")

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 4 {
			return
		}

		// Mode 0: direct MA tree + modular stream decode on small bounded image.
		w := int(data[0]&15) + 1
		h := int(data[1]&15) + 1
		nc := int(data[2]&3) + 1
		depth := uint32(data[3]&15) + 1
		payload := data[4:]

		r := newBitReader(payload)
		var tree maTree
		var globalTree *maTree
		if data[3]&0x80 != 0 {
			tree.read(r, 1024)
			if r.err() != nil {
				return
			}
			globalTree = &tree
		}

		var img modImage
		img.bitDepth = depth
		img.threads = 1
		for range nc {
			img.channels = append(img.channels, newModChannel(w, h, 0, 0))
		}

		img.decodeStream(r, nil, globalTree, 0)

		// Also exercise full decode when input starts like a JXL stream.
		if len(data) >= 2 && data[0] == 0xff && data[1] == 0x0a {
			_, _ = Decode(bytes.NewReader(data), Options{Level: 10, Threads: 1, FrameSizeLimit: 1 << 16, MaxFrames: 4})
		}
	})
}

func FuzzVarDCT(f *testing.F) {
	seedJXLFiles(f, "testdata/streams/dct_small.jxl", "testdata/streams/dct_epf3.jxl",
		"testdata/streams/dct_gray.jxl", "testdata/streams/dct_prog.jxl")
	f.Add([]byte{0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07})

	// Add tiny synthetic VarDCT codestreams for high-throughput fuzzing.
	for _, dim := range [][2]int{{8, 8}, {17, 13}, {32, 24}} {
		im := image.NewNRGBA(image.Rect(0, 0, dim[0], dim[1]))
		for i := range im.Pix {
			im.Pix[i] = byte(i * 37)
		}
		var buf bytes.Buffer
		if err := Encode(&buf, im, EncodeOptions{Quality: 85, Effort: 4, Threads: 1}); err == nil {
			f.Add(buf.Bytes())
		}
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		// Direct VarDCT header components.
		r := newBitReader(data)
		var qp quantizerParams
		qp.read(r)
		var cc colorCorrelation
		cc.read(r)
		var bctx blockContextMap
		bctx.read(r)

		// Direct dequantMatrices with a small synthetic frame (skip on large inputs).
		if len(data) <= 4096 {
			r2 := newBitReader(data)
			sf := &frame{}
			sf.hdr.width, sf.hdr.height = 16, 16
			sf.hdr.upsampling = 1
			sf.hdr.groupSizeShift = 1
			sf.hdr.pass = defaultPasses()
			var dq dequantMatrices
			dq.read(r2, sf, nil)
		}

		// Full decode with Level 10 and 2 threads (exercises threaded VarDCT & LF/HF paths).
		opt := Options{Level: 10, Threads: 2, FrameSizeLimit: 1 << 16, MaxFrames: 4}
		img, err := Decode(bytes.NewReader(data), opt)
		if err != nil {
			return
		}
		if img == nil {
			t.Fatal("Decode returned nil error and nil image")
		}
		if _, err := DecodeFloat(bytes.NewReader(data), opt); err != nil {
			t.Fatalf("Decode succeeded but DecodeFloat failed: %v", err)
		}
	})
}

func FuzzMetadata(f *testing.F) {
	tiffLE := []byte{
		'I', 'I', 42, 0, 8, 0, 0, 0,
		2, 0,
		0x12, 0x01, 3, 0, 1, 0, 0, 0, 3, 0, 0, 0,
		0x0f, 0x01, 2, 0, 5, 0, 0, 0, 38, 0, 0, 0,
		0, 0, 0, 0,
		'T', 'e', 's', 't', 0,
	}
	tiffBE := []byte{
		'M', 'M', 0, 42, 0, 0, 0, 8,
		1, 0,
		0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 8, 0, 0,
		0, 0, 0, 0,
	}
	f.Add(tiffLE)
	f.Add(tiffBE)
	f.Add(append([]byte{0, 0, 0, 0}, tiffLE...))
	f.Add([]byte{0x80, 0x01, 0x00, 0x00})
	seedJXLFiles(f, "testdata/streams/xyb_*.jxl")

	f.Fuzz(func(t *testing.T, data []byte) {
		var ex Exif
		_ = parseExifData(data, &ex)
		if tiff := exifTIFF(data); tiff != nil {
			var ex2 Exif
			_ = parseExifData(tiff, &ex2)
		}

		// ICC profile stream & decoder.
		_, _ = decodeICC(data)
		r := newBitReader(data)
		if encoded := readICCStream(r); r.err() == nil && encoded != nil {
			_, _ = decodeICC(encoded)
		}

		// Color encoding + XYB output matrix derivation.
		r2 := newBitReader(data)
		var ce colorEncoding
		ce.read(r2)
		ce.check(r2)
		if r2.err() == nil {
			o := defaultOpsinInverseMatrix()
			_, _, _ = xybOutputFor(&ce, o.inverse, 255)
		}
	})
}

func FuzzPatchesSplinesNoise(f *testing.F) {
	f.Add([]byte{0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00})
	f.Add([]byte{0x01, 0x03, 0xff, 0xff, 0x80, 0x40, 0x20, 0x10})
	f.Add([]byte{0x02, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70})

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 3 {
			return
		}

		nc := 3
		if data[0]&1 != 0 {
			nc = 1
		}
		numEC := int(data[0]>>1) & 3
		w := int(data[1]&15) + 1
		h := int(data[2]&15) + 1
		payload := data[3:]

		d := &decoder{threads: 1}
		d.hdr.size = sizeHeader{xsize: uint32(w), ysize: uint32(h)}
		d.hdr.meta = defaultImageMetadata()
		if nc == 1 {
			d.hdr.meta.color.space = csGray
			d.hdr.meta.xybEncoded = false
		}
		for i := range numEC {
			ec := defaultExtraChannelInfo()
			if i > 0 {
				ec.ecType = ecDepth
			}
			d.hdr.meta.extraChannels = append(d.hdr.meta.extraChannels, ec)
		}

		planes := make([][]float32, nc+numEC)
		for i := range planes {
			planes[i] = make([]float32, w*h)
			if len(payload) > 0 && i == 0 && payload[0]&1 != 0 {
				planes[i][0] = float32(math.NaN())
			}
		}

		// Build a preCT reference frame (sometimes with different channel count).
		refNC := nc
		if data[0]&8 != 0 {
			refNC = 4 - nc
		}
		refPlanes := make([][]float32, refNC+numEC)
		for i := range refPlanes {
			refPlanes[i] = make([]float32, w*h)
		}
		d.preCT[0] = &refFrame{w: w, h: h, planes: refPlanes, beforeCT: true}

		fr := &frame{threads: 1}
		fr.hdr.width, fr.hdr.height = uint32(w), uint32(h)
		fr.hdr.upsampling = 1
		fr.hdr.groupSizeShift = 1

		// 1. Patches
		rp := newBitReader(payload)
		fr.patches.read(rp, w, h, numEC, &d.preCT)
		if rp.err() == nil {
			d.applyPatches(fr, planes, w, h)
		}

		// 2. Splines
		rs := newBitReader(payload)
		fr.splines.read(rs, uint64(w)*uint64(h))
		if rs.err() == nil {
			cmap := colorCorrelation{factor: defaultColorFactor, baseB: 1}
			if fr.splines.initDrawCache(w, h, &cmap) {
				fr.splines.draw(planes, w, h)
			}
		}

		// 3. Noise
		rn := newBitReader(payload)
		fr.noise.read(rn)
		if rn.err() == nil {
			d.addNoise(fr, planes, w, h)
		}
	})
}

func FuzzEncodeRoundTrip(f *testing.F) {
	f.Add(uint8(8), uint8(8), uint8(0), uint8(90), uint8(3), []byte{10, 20, 30, 255, 40, 50, 60, 128})
	f.Add(uint8(17), uint8(13), uint8(1), uint8(75), uint8(5), []byte{200, 100, 50, 255, 0, 255, 128, 64})
	f.Add(uint8(1), uint8(1), uint8(2), uint8(100), uint8(7), []byte{123, 45, 67, 255})
	f.Add(uint8(33), uint8(19), uint8(3), uint8(50), uint8(1), []byte{1, 2, 3, 4, 5, 6, 7, 8})

	f.Fuzz(func(t *testing.T, wb, hb, flags, quality, effort uint8, pixels []byte) {
		w := int(wb%24) + 1
		h := int(hb%24) + 1
		lossless := flags&1 != 0
		imgKind := (flags >> 1) & 3
		threads := 1
		if flags&8 != 0 {
			threads = 2
		}

		if len(pixels) == 0 {
			pixels = []byte{0}
		}

		var src image.Image
		rect := image.Rect(0, 0, w, h)

		switch imgKind {
		case 0:
			im := image.NewNRGBA(rect)
			for i := range im.Pix {
				im.Pix[i] = pixels[i%len(pixels)]
			}
			src = im
		case 1:
			im := image.NewGray(rect)
			for i := range im.Pix {
				im.Pix[i] = pixels[i%len(pixels)]
			}
			src = im
		case 2:
			im := image.NewNRGBA64(rect)
			for i := range im.Pix {
				im.Pix[i] = pixels[i%len(pixels)]
			}
			src = im
		default:
			im := image.NewRGBA(rect)
			for y := range h {
				for x := range w {
					o := (y*w + x) * 4
					a := pixels[(o+3)%len(pixels)]
					r := uint8(uint16(pixels[o%len(pixels)]) * uint16(a) / 255)
					g := uint8(uint16(pixels[(o+1)%len(pixels)]) * uint16(a) / 255)
					b := uint8(uint16(pixels[(o+2)%len(pixels)]) * uint16(a) / 255)
					im.SetRGBA(x, y, color.RGBA{R: r, G: g, B: b, A: a})
				}
			}
			src = im
		}

		opts := EncodeOptions{
			Quality:  int(quality%100) + 1,
			Effort:   int(effort%MaxEffort) + 1,
			Lossless: lossless,
			Threads:  threads,
		}

		var buf bytes.Buffer
		if err := Encode(&buf, src, opts); err != nil {
			t.Fatalf("Encode(%dx%d, lossless=%v, kind=%d): %v", w, h, lossless, imgKind, err)
		}

		got, err := Decode(bytes.NewReader(buf.Bytes()), Options{Threads: threads})
		if err != nil {
			t.Fatalf("Decode(Encode(%dx%d, lossless=%v, kind=%d)): %v", w, h, lossless, imgKind, err)
		}

		if got.Bounds().Dx() != w || got.Bounds().Dy() != h {
			t.Fatalf("dimensions mismatch: got %v, want %dx%d", got.Bounds(), w, h)
		}

		if lossless && imgKind == 0 {
			want := src.(*image.NRGBA)
			gotNRGBA, ok := got.(*image.NRGBA)
			if !ok {
				t.Fatalf("lossless NRGBA decoded as %T", got)
			}
			for y := range h {
				for x := range w {
					wc := want.NRGBAAt(x, y)
					gc := gotNRGBA.NRGBAAt(x, y)
					if wc != gc {
						t.Fatalf("lossless pixel (%d,%d) mismatch: got %v, want %v", x, y, gc, wc)
					}
				}
			}
		}
	})
}
