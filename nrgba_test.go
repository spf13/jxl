package jxl

import (
	"bytes"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

// TestNRGBA8Row holds the platform kernel byte-identical to to8, over
// every float32 bit pattern in a stride plus edge values, and odd tails.
func TestNRGBA8Row(t *testing.T) {
	if nrgba8Asm == nil {
		t.Skip("no nrgba8 kernel on this platform")
	}

	var vals []float32

	for i := uint64(0); i <= math.MaxUint32; i += 4093 {
		vals = append(vals, math.Float32frombits(uint32(i)))
	}

	for i := 0; i <= 1<<16; i++ {
		vals = append(vals, float32(i)/(1<<16), float32(i)/255-1.0/510, float32(i)/255+1.0/510)
	}

	vals = append(vals, 0, float32(math.Copysign(0, -1)), 1, -1, 2,
		float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()),
		math.Nextafter32(0.5/255, 0), 0.5/255, math.Nextafter32(0.5/255, 1),
		math.Nextafter32(1, 0), math.SmallestNonzeroFloat32)

	rng := rand.New(rand.NewPCG(1, 2))
	rng.Shuffle(len(vals), func(i, j int) { vals[i], vals[j] = vals[j], vals[i] })

	for len(vals)%3 != 0 {
		vals = append(vals, 0.25)
	}

	n := len(vals) / 3
	r, g, b := vals[:n], vals[n:2*n], vals[2*n:]

	for _, w := range []int{n, 8, 13, 7} {
		got := make([]uint8, 4*w)
		nrgba8Row(got, r[:w], g[:w], b[:w])

		for x := range w {
			want := [4]uint8{to8(r[x]), to8(g[x]), to8(b[x]), 255}
			if [4]uint8(got[x*4:x*4+4]) != want {
				t.Fatalf("w=%d x=%d (%v %v %v): got %v want %v", w, x, r[x], g[x], b[x], got[x*4:x*4+4], want)
			}
		}
	}
}

// TestXYBNRGBAMatchesFloatPath holds the direct XYB-to-NRGBA output against the
// general path: DecodeFloat returns the samples xybToRGB produced, so to8 of
// each sample must be the byte the image carries, over every row tail and for
// both thread settings.
func TestXYBNRGBAMatchesFloatPath(t *testing.T) {
	for _, name := range []string{"dct_small.jxl", "dct_epf3.jxl", "sq_400x300.jxl"} {
		t.Run(name, func(t *testing.T) {
			data, err := os.ReadFile(filepath.Join("testdata", "streams", name))
			if err != nil {
				t.Skip(err)
			}

			d, err := newBytesDecoder(data, Options{Level: 10, Threads: 1})
			if err != nil {
				t.Skip(err)
			}

			if !d.canXYBNRGBA() {
				t.Skip("stream does not take the direct path")
			}

			img, _, err := DecodeColor(bytes.NewReader(data), Options{Level: 10, Threads: 1})
			if err != nil {
				t.Fatal(err)
			}

			fl, err := DecodeFloat(bytes.NewReader(data), Options{Level: 10, Threads: 1})
			if err != nil {
				t.Fatal(err)
			}

			m, ok := img.(*image.NRGBA)
			if !ok || fl.Channels != 3 || len(fl.Frames) != 1 {
				t.Fatalf("decoded %T with %d channels, %d frames", img, fl.Channels, len(fl.Frames))
			}

			w, h, pix := fl.Width, fl.Height, fl.Frames[0]

			for y := range h {
				for x := range w {
					q := m.Pix[y*m.Stride+x*4:][:4]
					s := pix[(y*w+x)*3:][:3]

					for i := range 3 {
						if q[i] != to8(s[i]) {
							t.Fatalf("pixel %d,%d channel %d: got %d, want %d from %v",
								x, y, i, q[i], to8(s[i]), s[i])
						}
					}

					if q[3] != 255 {
						t.Fatalf("pixel %d,%d alpha %d, want 255", x, y, q[3])
					}
				}
			}

			threaded, _, err := DecodeColor(bytes.NewReader(data), Options{Level: 10})
			if err != nil {
				t.Fatal(err)
			}

			if !bytes.Equal(threaded.(*image.NRGBA).Pix, m.Pix) {
				t.Fatal("threaded decode differs from serial")
			}
		})
	}
}

// BenchmarkDecodeNRGBA8 measures a decode whose pixels go straight from XYB to
// 8-bit NRGBA, so the fused row-at-a-time conversion and its allocation win
// show up in the allocation counts.
func BenchmarkDecodeNRGBA8(b *testing.B) {
	data, err := os.ReadFile(filepath.Join("testdata", "streams", "dct_small.jxl"))
	if err != nil {
		b.Skip(err)
	}

	d, err := newBytesDecoder(data, Options{Level: 10, Threads: 1})
	if err != nil {
		b.Fatal(err)
	}

	if !d.canXYBNRGBA() {
		b.Skip("stream does not take the direct path")
	}

	b.ReportAllocs()

	for b.Loop() {
		img, _, err := DecodeColor(bytes.NewReader(data), Options{Level: 10, Threads: 1})
		if err != nil {
			b.Fatal(err)
		}

		if _, ok := img.(*image.NRGBA); !ok {
			b.Fatalf("decoded %T", img)
		}
	}
}
