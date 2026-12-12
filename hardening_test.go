package jxl

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"
)

func TestNoiseStrengthNaNAndGray(t *testing.T) {
	var n noiseParams
	for i := range n.lut {
		n.lut[i] = float32(i+1) * 0.1
	}

	for _, v := range []float32{
		float32(math.NaN()),
		float32(math.Inf(-1)),
		float32(math.Inf(1)),
		-100,
		0,
		0.5,
		100,
	} {
		got := n.strength(v)
		if got < 0 || got > 1 || math.IsNaN(float64(got)) {
			t.Fatalf("strength(%v) = %v, want in [0, 1]", v, got)
		}
	}

	// Grayscale (1-plane) addNoise must not panic.
	d := &decoder{threads: 1}
	f := &frame{noise: n}
	f.hdr.width, f.hdr.height = 4, 4
	f.hdr.upsampling = 1
	f.hdr.groupSizeShift = 1
	planes := [][]float32{make([]float32, 16)}
	d.addNoise(f, planes, 4, 4)
}

func TestSplinesBoundsAndGray(t *testing.T) {
	var s splines
	var byY [][2]int

	// Huge off-screen y and huge sigma must be clamped to h and not OOM.
	ok := s.addSegment(point{x: 1e6, y: 1e6}, 1.0, [3]float32{1, 1, 1}, 1e4, 16, &byY)
	if !ok {
		t.Fatal("off-screen spline segment should be ignored without error")
	}
	if len(byY) != 0 {
		t.Fatalf("expected 0 row links for off-screen segment, got %d", len(byY))
	}

	// NaN / Inf sigma or intensity must not panic.
	s.addSegment(point{x: 2, y: 2}, float32(math.NaN()), [3]float32{1, 1, 1}, 1, 16, &byY)
	s.addSegment(point{x: 2, y: 2}, 1, [3]float32{1, 1, 1}, float32(math.NaN()), 16, &byY)

	// Drawing on 1-plane grayscale must not panic.
	s.segments = []splineSegment{{centerX: 1, centerY: 1, maxDistance: 2, invSigma: 1, sigmaIntensity: 1}}
	s.segmentIndices = []int{0}
	s.segmentYStart = []int{0, 1, 1, 1, 1}
	s.draw([][]float32{make([]float32, 16)}, 4, 4)
}

func TestHuffmanBuildAndRepeatSafety(t *testing.T) {
	// All-zero codeLengths must fail cleanly instead of returning a zero-bit table.
	r := newBitReader(nil)
	if got := huffBuild(r, 5, make([]uint8, 18)); got != nil || r.err() == nil {
		t.Fatalf("huffBuild(all-zero) = (%v, %v), want (nil, err)", got, r.err())
	}

	// Repeated repeat-code (symbol 17) must never overflow repeat/delta into a negative index.
	var clcl [codeLengthsCode]uint8
	clcl[17] = 1
	// Stream of all 1-bits -> repeat code 17 reads 3 extra bits (=7) each iteration.
	buf := bytes.Repeat([]byte{0xff}, 64)
	r2 := newBitReader(buf)
	if got := huffCodeLengths(r2, clcl, 100); got != nil || r2.err() == nil {
		t.Fatalf("huffCodeLengths(overflowing repeat) = (%v, %v), want (nil, err)", got, r2.err())
	}
}

func TestBrotliHardening(t *testing.T) {
	// Uncompressed metablock claiming a large length from a tiny truncated buffer must fail fast.
	// WBITS=16 (0), ISLAST=0 (0), MNIBBLES=6 (10 -> 24-bit len), MLEN=0xffffff (16MB), ISUNCOMPRESSED=1.
	var bw bitWriter
	bw.bit(false)         // WBITS = 16
	bw.bit(false)         // ISLAST = 0
	bw.bits(2, 2)         // nibbles = 6
	bw.bits(24, 0xffffff) // length = 16 MiB
	bw.bit(true)          // uncompressed
	bw.zeroPad()
	if _, err := brotliDecode(bw.bytes(), 1<<26); err == nil {
		t.Fatal("truncated 16MiB uncompressed brotli block succeeded, want error")
	}

	// brotliBlock.next with num == 1 must not panic on nil types table.
	b := brotliBlock{num: 1, count: 0}
	b.next(newBitReader(nil))
	if b.current != 0 || b.count == 0 {
		t.Fatalf("unexpected block state after next: %+v", b)
	}
}

func TestBitReaderNegativeSkip(t *testing.T) {
	r := newBitReader([]byte{0xaa, 0xbb})
	r.skip(-5)
	if r.err() != nil || r.pos() != 0 {
		t.Fatalf("skip(-5) corrupted reader: pos=%d err=%v", r.pos(), r.err())
	}
}

func TestICCMemoryBoundAndVarint(t *testing.T) {
	// Tiny ICC payload claiming outputSize = 1<<28 (256 MiB) must be rejected before allocation.
	// varint(1<<28) = 0x80 0x80 0x80 0x80 0x01; varint(commandsSize=1) = 0x01; cmd=0x00; plus 128 header bytes.
	payload := append([]byte{0x80, 0x80, 0x80, 0x80, 0x01, 0x01, 0x00}, make([]byte, 128)...)
	if _, ok := decodeICC(payload); ok {
		t.Fatal("decodeICC accepted impossible 256MiB outputSize from tiny input")
	}

	// Overlong varint (>10 bytes with continuation bit set) must fail.
	overlong := bytes.Repeat([]byte{0x80}, 12)
	s := &iccStream{data: overlong}
	if _, ok := s.varint(); ok {
		t.Fatal("iccStream.varint accepted overlong varint")
	}

	// iccPredictCommand with huge stride must fail without int overflow.
	cmds := &iccStream{data: []byte{
		0x10,                                                 // width=1, order=0, hasStride=1
		0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f, // huge stride varint
		0x01, // n = 1
	}}
	data := &iccStream{data: []byte{0x42}}
	out := &iccWriter{buf: make([]byte, 256), pos: 128}
	if iccPredictCommand(data, cmds, out) {
		t.Fatal("iccPredictCommand accepted overflowing stride")
	}
}

func TestModularLimits(t *testing.T) {
	// Oversized palette must fail cleanly.
	r := newBitReader(nil)
	m := &modImage{}
	for range 200 {
		m.channels = append(m.channels, newModChannel(2, 2, 0, 0))
	}
	m.metaPalette(r, &modTransform{
		id:          xformPalette,
		beginC:      0,
		numChannels: 200,
		numColors:   65000,
		numDeltas:   65000,
	})
	if r.err() == nil {
		t.Fatal("metaPalette accepted >26M-sample palette")
	}

	// Excessive squeeze channel growth must fail cleanly.
	r2 := newBitReader(nil)
	m2 := &modImage{channels: []*modChannel{newModChannel(1024, 1024, 0, 0)}}
	params := make([]squeezeParams, 1000)
	for i := range params {
		params[i] = squeezeParams{horizontal: true, inPlace: true, beginC: 0, numC: 1}
	}
	// Grow channels via valid squeezes up to limit or invalid dim.
	m2.metaSqueeze(r2, params)
	if r2.err() == nil {
		t.Fatal("metaSqueeze accepted 1000 consecutive squeezes on 1024-wide channel")
	}
}

func TestContainerManyJXLP(t *testing.T) {
	const n = 2000
	parts := make([][]byte, 0, n+1)
	parts = append(parts, ftyp())
	for i := range n {
		parts = append(parts, jxlp(uint32(i), i == n-1, []byte{'a'}))
	}

	c, err := readContainer(bytes.Join(parts, nil), false)
	if err != nil {
		t.Fatalf("readContainer(%d jxlp): %v", n, err)
	}
	if len(c.codestream) != n {
		t.Fatalf("got %d bytes, want %d", len(c.codestream), n)
	}
}

func TestExifBoundsSafety(t *testing.T) {
	// Malformed TIFF with huge ASCII count and huge offset must not panic.
	buf := make([]byte, 26)
	copy(buf[:8], []byte{'I', 'I', 42, 0, 8, 0, 0, 0})
	binary.LittleEndian.PutUint16(buf[8:10], 1)        // 1 entry
	binary.LittleEndian.PutUint16(buf[10:12], tagMake) // Make
	binary.LittleEndian.PutUint16(buf[12:14], typeASCIIString)
	binary.LittleEndian.PutUint32(buf[14:18], 0xffffffff) // huge count
	binary.LittleEndian.PutUint32(buf[18:22], 0x80000000) // huge offset

	var ex Exif
	if err := parseExifData(buf, &ex); err != nil {
		t.Fatalf("parseExifData unexpected error: %v", err)
	}
}

func TestCheckPaddedSizeLimitOverflow(t *testing.T) {
	d := &decoder{opts: Options{FrameSizeLimit: math.MaxInt}}
	if err := d.checkPaddedSize(2048, 2048); err != nil {
		t.Fatalf("checkPaddedSize(2048, 2048) with FrameSizeLimit=MaxInt: %v", err)
	}

	d2 := &decoder{opts: Options{FrameSizeLimit: math.MaxInt/2 + 1}}
	if err := d2.checkPaddedSize(2048, 2048); err != nil {
		t.Fatalf("checkPaddedSize(2048, 2048) with FrameSizeLimit=MaxInt/2+1: %v", err)
	}

	if err := d.checkPaddedSize(math.MaxInt, 2); err != ErrFrameTooLarge {
		t.Fatalf("checkPaddedSize(MaxInt, 2) = %v, want ErrFrameTooLarge", err)
	}
}
