package jxl

import (
	"bytes"
	"image"
	"image/color"
	"math/rand/v2"
	"testing"
)

// TestUnpremul8MatchesColorModel checks the premultiplied 8-bit input path
// against the conversion it replaces for every (colour, alpha) pair.
func TestUnpremul8MatchesColorModel(t *testing.T) {
	for a := range 256 {
		for v := range 256 {
			want := color.NRGBAModel.Convert(color.RGBA{R: uint8(v), A: uint8(a)}).(color.NRGBA).R

			if got := unpremul8(uint8(v), uint8(a)); got != want {
				t.Fatalf("unpremul8(%d, %d) is %d, want %d", v, a, got, want)
			}
		}
	}
}

// TestUnpremul16MatchesColorModel checks the premultiplied 16-bit input path
// against color.NRGBA64Model over every sample value at the alpha edges where
// the arithmetic changes shape, and over random pairs elsewhere.
func TestUnpremul16MatchesColorModel(t *testing.T) {
	alphas := []uint16{0, 1, 2, 3, 127, 128, 255, 256, 257, 0x7fff, 0x8000, 0xfffe, 0xffff}

	for _, a := range alphas {
		for v := range 1 << 16 {
			want := color.NRGBA64Model.Convert(color.RGBA64{R: uint16(v), A: a}).(color.NRGBA64).R
			if got := unpremul16(uint16(v), a); got != want {
				t.Fatalf("unpremul16(%d, %d) is %d, want %d", v, a, got, want)
			}
		}
	}

	rng := rand.New(rand.NewPCG(3, 5))

	for range 1 << 17 {
		v, a := uint16(rng.Uint32()), uint16(rng.Uint32())
		want := color.NRGBA64Model.Convert(color.RGBA64{R: v, A: a}).(color.NRGBA64).R

		if got := unpremul16(v, a); got != want {
			t.Fatalf("unpremul16(%d, %d) is %d, want %d", v, a, got, want)
		}
	}
}

// TestBT709LinearFrom16MatchesDirect checks the BT.709 linearization table
// against the per-sample function it replaces.
func TestBT709LinearFrom16MatchesDirect(t *testing.T) {
	for v := range 1 << 16 {
		want := bt709ToLinear(float32(v) / 65535)

		if got := bt70916Linear()[v]; got != want {
			t.Fatalf("bt70916Linear[%d] is %v, want %v", v, got, want)
		}
	}
}

// TestLinearFrom16Depth16MatchesDirect checks the depth-16 sRGB linearizer,
// the path every default 16-bit encode takes, against the per-sample function
// it replaces, including the samples that miss the 8-bit fast path.
func TestLinearFrom16Depth16MatchesDirect(t *testing.T) {
	lin := linearizerFor(ColorSRGB, true)

	for v := range 1 << 16 {
		want := srgbToLinear(float32(v) / 65535)

		if got := lin(uint32(v)); got != want {
			t.Fatalf("linearizerFor(ColorSRGB, true)(%d) is %v, want %v", v, got, want)
		}
	}
}

// TestLinearFrom16AboveUint16 checks that samples past 0xffff, which the row
// readers never pass, take the scalar path instead of indexing off the end of
// a table.
func TestLinearFrom16AboveUint16(t *testing.T) {
	for _, v := range []uint32{0x10000, 0x1_2345, 0xffff_ffff} {
		if got, want := linearFrom16(v), srgbToLinear(float32(v)/65535); got != want {
			t.Fatalf("linearFrom16(%#x) is %v, want %v", v, got, want)
		}

		if got, want := linearizerFor(ColorSRGB, true)(v), srgbToLinear(float32(v)/65535); got != want {
			t.Fatalf("linearizerFor(ColorSRGB, true)(%#x) is %v, want %v", v, got, want)
		}

		if got, want := linearizerFor(ColorBT2020, true)(v), bt709ToLinear(float32(v)/65535); got != want {
			t.Fatalf("linearizerFor(ColorBT2020, true)(%#x) is %v, want %v", v, got, want)
		}
	}
}

// premulImage16 returns a translucent image in both 16-bit models: rgba holds
// premultiplied samples, nrgba holds what the color model reads from them.
func premulImage16(rect image.Rectangle, alphas []uint16) (*image.RGBA64, *image.NRGBA64) {
	rgba := image.NewRGBA64(rect)
	nrgba := image.NewNRGBA64(rect)
	rng := rand.New(rand.NewPCG(29, 31))

	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			a := alphas[(x+y)%len(alphas)]
			sample := func() uint16 {
				if a == 0 {
					return 0
				}

				return uint16(rng.Uint32() % (uint32(a) + 1))
			}

			c := color.RGBA64{R: sample(), G: sample(), B: sample(), A: a}
			rgba.SetRGBA64(x, y, c)
			nrgba.SetNRGBA64(x, y, color.NRGBA64Model.Convert(c).(color.NRGBA64))
		}
	}

	return rgba, nrgba
}

// TestEncodePremultipliedMatchesUnpremultiplied checks that the fast
// premultiplied input paths produce the codestream the color model conversion
// produces, at every alpha edge and in both bit depths.
func TestEncodePremultipliedMatchesUnpremultiplied(t *testing.T) {
	rect := image.Rect(0, 0, 61, 43)
	opts := EncodeOptions{Effort: 7, Distance: 1.0, Threads: 1}

	rgba64, nrgba64 := premulImage16(rect, []uint16{0, 1, 128, 32768, 65534, 65535})
	for _, tc := range []struct {
		name string
		pre  image.Image
		flat image.Image
	}{
		{"rgba64", rgba64, nrgba64},
		{"subimage", rgba64.SubImage(image.Rect(9, 5, 52, 38)), nrgba64.SubImage(image.Rect(9, 5, 52, 38))},
		{"opaque", premultiplied(photoImage16(61, 43)), photoImage16(61, 43)},
	} {
		var want, got bytes.Buffer

		if err := Encode(&want, tc.flat, opts); err != nil {
			t.Fatalf("%s: unpremultiplied encode gave %v", tc.name, err)
		}

		if err := Encode(&got, tc.pre, opts); err != nil {
			t.Fatalf("%s: premultiplied encode gave %v", tc.name, err)
		}

		if !bytes.Equal(got.Bytes(), want.Bytes()) {
			t.Fatalf("%s: premultiplied input gave %d bytes, color model conversion gave %d",
				tc.name, got.Len(), want.Len())
		}
	}

	rgba := image.NewRGBA(rect)
	nrgba := image.NewNRGBA(rect)

	for y := range rect.Dy() {
		for x := range rect.Dx() {
			a := uint8([6]uint8{0, 1, 128, 254, 255, 200}[x%6])
			c := color.RGBA{
				R: uint8(uint32(x*37+y*11) % (uint32(a) + 1)),
				G: uint8(uint32(x*13+y*29) % (uint32(a) + 1)),
				B: uint8(uint32(x*7+y*41) % (uint32(a) + 1)),
				A: a,
			}
			rgba.SetRGBA(x, y, c)
			nrgba.SetNRGBA(x, y, color.NRGBAModel.Convert(c).(color.NRGBA))
		}
	}

	var want, got bytes.Buffer

	if err := Encode(&want, nrgba, opts); err != nil {
		t.Fatalf("nrgba encode gave %v", err)
	}

	if err := Encode(&got, rgba, opts); err != nil {
		t.Fatalf("rgba encode gave %v", err)
	}

	if !bytes.Equal(got.Bytes(), want.Bytes()) {
		t.Fatalf("premultiplied 8-bit input gave %d bytes, color model conversion gave %d",
			got.Len(), want.Len())
	}
}

// atImage hides its inner image's concrete type, so Encode reads it through At
// from one goroutine instead of the typed row readers.
type atImage struct{ img image.Image }

func (a atImage) ColorModel() color.Model { return a.img.ColorModel() }
func (a atImage) Bounds() image.Rectangle { return a.img.Bounds() }
func (a atImage) At(x, y int) color.Color { return a.img.At(x, y) }

// TestEncodeAtMatchesTypedRows checks the generic image.Image reader against
// the typed readers, including a bounds origin away from zero.
func TestEncodeAtMatchesTypedRows(t *testing.T) {
	rect := image.Rect(11, 7, 11+67, 7+49)
	rgba64, nrgba64 := premulImage16(rect, []uint16{0, 1, 128, 32768, 65534, 65535})
	rgba := image.NewRGBA(rect)
	nrgba := image.NewNRGBA(rect)

	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			c := color.RGBA{
				R: uint8(x*37 + y*11),
				G: uint8(x*13 + y*29),
				B: uint8(x*7 + y*41),
				A: 0xff,
			}
			rgba.SetRGBA(x, y, c)
			nrgba.SetNRGBA(x, y, color.NRGBAModel.Convert(c).(color.NRGBA))
		}
	}

	opts := EncodeOptions{Effort: 7, Distance: 1.0, Threads: 1}

	lossless := opts
	lossless.Lossless = true

	// An arbitrary image.Image reports its alpha samples at 16 bits and its
	// depth as 8, so only opaque lossy inputs and lossless ones, where the
	// samples carry their own depth, read the same through At as through the
	// typed rows.
	for _, tc := range []struct {
		name      string
		typed, at image.Image
		opts      EncodeOptions
	}{
		{"nrgba", nrgba, atImage{nrgba}, opts},
		{"rgba", rgba, atImage{rgba}, opts},
		{"lossless-rgba64", rgba64, atImage{rgba64}, lossless},
		{"lossless-nrgba64", nrgba64, atImage{nrgba64}, lossless},
	} {
		var want, got bytes.Buffer

		if err := Encode(&want, tc.typed, tc.opts); err != nil {
			t.Fatalf("%s: typed encode gave %v", tc.name, err)
		}

		if err := Encode(&got, tc.at, tc.opts); err != nil {
			t.Fatalf("%s: At encode gave %v", tc.name, err)
		}

		if !bytes.Equal(got.Bytes(), want.Bytes()) {
			t.Fatalf("%s: At reader gave %d bytes, typed readers gave %d",
				tc.name, got.Len(), want.Len())
		}
	}
}

// TestEncode16BitThreadsAreDeterministic checks that 16-bit and translucent
// inputs, at an origin away from zero, encode the same codestream on four
// threads as on one.
func TestEncode16BitThreadsAreDeterministic(t *testing.T) {
	rect := image.Rect(5, 3, 5+71, 3+59)
	rgba64, nrgba64 := premulImage16(rect, []uint16{0, 1, 128, 32768, 65534, 65535})

	for _, tc := range []struct {
		name string
		src  image.Image
		opts EncodeOptions
	}{
		{"rgba64", rgba64, EncodeOptions{Effort: 7, Distance: 1.0}},
		{"nrgba64", nrgba64, EncodeOptions{Effort: 7, Distance: 1.0}},
		{"nrgba64-bt2020", nrgba64, EncodeOptions{Effort: 7, Distance: 1.0, Color: ColorBT2020}},
		{"rgba64-lossless", rgba64, EncodeOptions{Lossless: true, Effort: 7}},
	} {
		serial := tc.opts
		serial.Threads = 1

		var want bytes.Buffer

		if err := Encode(&want, tc.src, serial); err != nil {
			t.Fatalf("%s: serial encode gave %v", tc.name, err)
		}

		threaded := tc.opts
		threaded.Threads = 4

		for range 2 {
			var got bytes.Buffer

			if err := Encode(&got, tc.src, threaded); err != nil {
				t.Fatalf("%s: threaded encode gave %v", tc.name, err)
			}

			if !bytes.Equal(got.Bytes(), want.Bytes()) {
				t.Fatalf("%s: four threads gave %d bytes, one gave %d", tc.name, got.Len(), want.Len())
			}
		}
	}
}
