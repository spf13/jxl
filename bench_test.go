package jxl

import (
	"fmt"
	"image"
	"image/color"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

func benchStream(b *testing.B, name string) {
	b.Helper()

	data, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		b.Skip(err)
	}

	for _, tc := range []struct {
		name    string
		threads int
	}{{"serial", 1}, {"threaded", 0}} {
		b.Run(tc.name, func(b *testing.B) {
			var pixels int64

			b.ReportAllocs()

			for b.Loop() {
				f, err := decodeFloatBytes(data, Options{Level: 10, Threads: tc.threads})
				if err != nil {
					b.Fatal(err)
				}

				pixels += int64(f.Width) * int64(f.Height) * int64(len(f.Frames))
			}

			b.StopTimer()

			if n := b.Elapsed().Seconds(); n > 0 {
				b.ReportMetric(float64(pixels)/n/1e6, "Mpixel/s")
			}
		})
	}
}

func BenchmarkVarDCT(b *testing.B)      { benchStream(b, "bench/dct_big.jxl") }
func BenchmarkVarDCTSmall(b *testing.B) { benchStream(b, "bench/dct_mid_e7.jxl") }
func BenchmarkEPF(b *testing.B)         { benchStream(b, "streams/dct_epf3.jxl") }
func BenchmarkProgressive(b *testing.B) { benchStream(b, "bench/dct_prog.jxl") }
func BenchmarkSqueeze(b *testing.B)     { benchStream(b, "bench/rgb_squeeze.jxl") }
func BenchmarkLossless(b *testing.B)    { benchStream(b, "streams/rgb_lossless.jxl") }
func BenchmarkTree(b *testing.B)        { benchStream(b, "streams/tree_rct.jxl") }
func BenchmarkGray(b *testing.B)        { benchStream(b, "streams/gray_lossless.jxl") }

func BenchmarkUnseenVarDCT(b *testing.B)      { benchStream(b, "streams/dct_mid_e9.jxl") }
func BenchmarkUnseenSqueeze(b *testing.B)     { benchStream(b, "bench/sq_700x500.jxl") }
func BenchmarkUnseenTreeSqueeze(b *testing.B) { benchStream(b, "streams/tree_squeeze.jxl") }

func BenchmarkEncode(b *testing.B) {
	for _, dims := range [][2]int{{256, 256}, {1920, 1080}} {
		src := texturedImage(dims[0], dims[1])

		for _, tc := range []struct {
			name    string
			threads int
		}{{"serial", 1}, {"threaded", 0}} {
			b.Run(fmt.Sprintf("%dx%d/%s", dims[0], dims[1], tc.name), func(b *testing.B) {
				var pixels int64

				b.ReportAllocs()

				for b.Loop() {
					if err := Encode(io.Discard, src, EncodeOptions{Threads: tc.threads}); err != nil {
						b.Fatal(err)
					}

					pixels += int64(dims[0]) * int64(dims[1])
				}

				b.StopTimer()

				if n := b.Elapsed().Seconds(); n > 0 {
					b.ReportMetric(float64(pixels)/n/1e6, "Mpixel/s")
				}
			})
		}
	}
}

// photoImage16 returns a 16-bit photo-like bitmap: smooth gradients plus a
// ripple texture, with low bytes that are neither zero nor a copy of the high
// byte, so linearization takes its general path.
func photoImage16(w, h int) *image.NRGBA64 {
	m := image.NewNRGBA64(image.Rect(0, 0, w, h))
	rng := rand.New(rand.NewPCG(7, 11))

	for y := range h {
		for x := range w {
			fx, fy := float64(x), float64(y)

			sample := func(phase float64) uint16 {
				v := 0.5 +
					0.30*math.Sin((1.7*fx+0.9*fy)/97+phase) +
					0.16*math.Sin((3.1*fx-2.3*fy)/53+0.5*phase) +
					0.07*math.Sin((fx+fy)/3.9)

				return uint16(min(max(v, 0), 1)*65535)&0xff00 | uint16(rng.Uint32()&0xff)
			}

			m.SetNRGBA64(x, y, color.NRGBA64{R: sample(0), G: sample(0.33), B: sample(0.71), A: 0xffff})
		}
	}

	return m
}

// premultiplied copies m into the premultiplied image model Encode gets from
// image/png for an opaque 16-bit RGB source.
func premultiplied(m *image.NRGBA64) *image.RGBA64 {
	out := image.NewRGBA64(m.Bounds())

	for y := m.Bounds().Min.Y; y < m.Bounds().Max.Y; y++ {
		for x := m.Bounds().Min.X; x < m.Bounds().Max.X; x++ {
			c := m.NRGBA64At(x, y)
			out.SetRGBA64(x, y, color.RGBA64{
				R: uint16(uint32(c.R) * uint32(c.A) / 0xffff),
				G: uint16(uint32(c.G) * uint32(c.A) / 0xffff),
				B: uint16(uint32(c.B) * uint32(c.A) / 0xffff),
				A: c.A,
			})
		}
	}

	return out
}

// BenchmarkEncodeRGB16 measures 16-bit lossy encoding at effort 7, distance 1,
// one thread, sRGB transfer.
func BenchmarkEncodeRGB16(b *testing.B) {
	const w, h = 2048, 1536

	src := photoImage16(w, h)

	for _, tc := range []struct {
		name string
		src  image.Image
	}{
		{"rgba64", premultiplied(src)},
		{"nrgba64", src},
	} {
		b.Run(tc.name, func(b *testing.B) {
			opts := EncodeOptions{Effort: 7, Distance: 1.0, Threads: 1, Color: ColorSRGB}
			var pixels int64

			b.ReportAllocs()

			for b.Loop() {
				if err := Encode(io.Discard, tc.src, opts); err != nil {
					b.Fatal(err)
				}

				pixels += w * h
			}

			b.StopTimer()

			if n := b.Elapsed().Seconds(); n > 0 {
				b.ReportMetric(float64(pixels)/n/1e6, "Mpixel/s")
			}
		})
	}
}

func BenchmarkLosslessEncode(b *testing.B) {
	rgb := texturedImage(640, 480)

	img16 := image.NewNRGBA64(image.Rect(0, 0, 160, 120))
	var s uint32 = 99991
	for y := range 120 {
		for x := range 160 {
			s = s*1664525 + 1013904223
			img16.SetNRGBA64(x, y, color.NRGBA64{
				R: uint16((x*97 + y*53 + int(s>>20)) & 0xffff),
				G: uint16((x*41 + y*113 + int(s>>19)) & 0xffff),
				B: uint16((x*71 + y*67 + int(s>>18)) & 0xffff),
				A: uint16(((x + y) * 89) & 0xffff),
			})
		}
	}

	for _, tc := range []struct {
		name string
		src  image.Image
		w, h int
	}{
		{"rgb8_640x480", rgb, 640, 480},
		{"nrgba64_160x120", img16, 160, 120},
	} {
		b.Run(tc.name, func(b *testing.B) {
			var pixels int64

			b.ReportAllocs()

			for b.Loop() {
				if err := Encode(io.Discard, tc.src, EncodeOptions{Lossless: true, Threads: 1}); err != nil {
					b.Fatal(err)
				}

				pixels += int64(tc.w) * int64(tc.h)
			}

			b.StopTimer()

			if n := b.Elapsed().Seconds(); n > 0 {
				b.ReportMetric(float64(pixels)/n/1e6, "Mpixel/s")
			}
		})
	}
}

func BenchmarkCbrt(b *testing.B) {
	if !useCbrt {
		b.Skip("no kernel")
	}

	r := rand.New(rand.NewPCG(9, 10))

	src := make([]float32, 1<<16)
	for i := range src {
		src[i] = float32(r.NormFloat64())
	}

	buf := make([]float32, len(src))

	wide := useCbrt512
	defer func() { useCbrt512 = wide }()

	for _, tc := range []struct {
		name string
		w    bool
	}{{"a_avx2", false}, {"b_avx512", true}, {"c_avx2", false}, {"d_avx512", true}} {
		if tc.w && !wide {
			continue
		}

		b.Run(tc.name, func(b *testing.B) {
			useCbrt512 = tc.w

			var n int64

			for b.Loop() {
				copy(buf, src)
				cbrtBlock(buf)

				n += int64(len(buf))
			}

			b.StopTimer()

			if e := b.Elapsed().Seconds(); e > 0 {
				b.ReportMetric(float64(n)/e/1e6, "Msample/s")
			}
		})
	}
}

func BenchmarkDequant(b *testing.B) {
	if !useDequant512 {
		b.Skip("no AVX-512 kernel")
	}

	r := rand.New(rand.NewPCG(11, 12))

	v := varDCT{biases: [4]float32{0.9453, 0.9299, 0.9501, 0.145}, xdm: 0.8, bdm: 1.25}

	for i := range numQuantTables {
		n := quantSizeX[i] * quantSizeY[i] * blockSize
		v.dq.tables[i] = make([]float32, 3*n)

		for j := range v.dq.tables[i] {
			v.dq.tables[i][j] = r.Float32()*4 + 0.01
		}
	}

	var s dctScratch

	for c := range 3 {
		s.coeffs[c] = make([]int32, maxCoeffArea)
		s.block[c] = make([]float32, maxCoeffArea)

		for i := range s.coeffs[c] {
			if r.IntN(5) == 0 {
				continue
			}

			s.coeffs[c][i] = int32(r.IntN(2001) - 1000)
		}
	}

	wide := useDequant512
	defer func() { useDequant512 = wide }()

	for _, tc := range []struct {
		name string
		w    bool
	}{{"a_avx2", false}, {"b_avx512", true}, {"c_avx2", false}, {"d_avx512", true}} {
		b.Run(tc.name, func(b *testing.B) {
			useDequant512 = tc.w

			var n int64

			for b.Loop() {
				for _, tr := range []hfTransform{hfDCT, hfDCT16X16, hfDCT32X32, hfDCT8X16} {
					cx, cy := tr.blocks()
					c := cx * cy * blockSize

					v.dequantBlock(&s, tr, 0.7, 13, 0.31, 1.2, c, 0)
					n += int64(c)
				}
			}

			b.StopTimer()

			if e := b.Elapsed().Seconds(); e > 0 {
				b.ReportMetric(float64(n)/e/1e6, "Mcoeff/s")
			}
		})
	}
}

func BenchmarkXYBKernel(b *testing.B) {
	if xybSRGB512Asm == nil {
		b.Skip("no AVX-512 kernel")
	}

	const n = 4096

	r := rand.New(rand.NewPCG(3, 4))

	o := defaultOpsinInverseMatrix()
	p := newXYBParams(&o, 255)
	k := p.srgbConsts()
	k512 := p.srgbConsts512()

	x := make([]float32, n)
	y := make([]float32, n)
	v := make([]float32, n)

	for i := range x {
		x[i] = r.Float32()*0.1 - 0.05
		y[i] = r.Float32()*1.2 - 0.1
		v[i] = r.Float32()*1.2 - 0.1
	}

	for _, tc := range []struct {
		name string
		w    bool
	}{{"a_avx2", false}, {"b_avx512", true}, {"c_avx2", false}, {"d_avx512", true}} {
		b.Run(tc.name, func(b *testing.B) {
			var c int64

			for b.Loop() {
				if tc.w {
					xybSRGB512Asm(&x[0], &y[0], &v[0], n, k512)
				} else {
					xybSRGBAsm(&x[0], &y[0], &v[0], n, k)
				}

				c += n
			}

			b.StopTimer()

			if e := b.Elapsed().Seconds(); e > 0 {
				b.ReportMetric(float64(c)/e/1e6, "Msample/s")
			}
		})
	}
}
