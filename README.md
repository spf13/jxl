## jxl
[![Status](https://github.com/spf13/jxl/actions/workflows/test.yml/badge.svg)](https://github.com/spf13/jxl/actions)
[![Go Reference](https://pkg.go.dev/badge/github.com/spf13/jxl.svg)](https://pkg.go.dev/github.com/spf13/jxl)

[JPEG XL](https://en.wikipedia.org/wiki/JPEG_XL) image decoder and encoder in pure Go.

A port of [jxl-rs](https://github.com/libjxl/jxl-rs), checked against [libjxl](https://github.com/libjxl/libjxl). No CGo, no dependencies.

SIMD support for amd64 (AVX2, AVX-512), arm64 (NEON) and riscv64 (RVV, with `GORISCV64=rva23u64`).
Build with `-tags noasm` for pure Go everywhere.

### Decoding

```go
img, err := jxl.Decode(r)
```

`jxl.Decode` returns `*image.NRGBA`, or `*image.NRGBA64` above 8 bits, and registers itself with
`image.RegisterFormat`. `jxl.DecodeAll` returns every frame with its delay.

### Encoding

```go
err := jxl.Encode(w, img, jxl.EncodeOptions{Quality: 95})
```

Lossy, within 1.02x to 1.15x of `cjxl` at matched ssimulacra2. An alpha channel is kept when the
input is not fully opaque.

`EncodeOptions.Distance` sets the Butteraugli target directly and overrides `Quality`: `0.5` is
visually lossless archival, `1.0` the default. `EncodeOptions.Color` tags the codestream with a CICP
color space (`ColorSRGB`, `ColorDisplayP3`, `ColorBT2020`, `ColorLinearSRGB`); 16-bit samples are
sRGB transfer encoded for `ColorSRGB` and `ColorDisplayP3`, while linear samples belong to
`ColorLinearSRGB`. `EncodeOptions.EXIF` and `XMP` store raw metadata, wrapping the codestream in an
ISOBMFF container; without them the output is a bare codestream.

### Supported

Lossless and lossy, 8 to 32-bit, grayscale and color, alpha, animation, chroma subsampling, patches,
splines, noise, progressive files, embedded ICC profiles, Exif and XMP.

Not implemented: color management through embedded ICC profiles and JPEG reconstruction.

### License

The decoder is a port of jxl-rs and carries the JPEG XL Project Authors' BSD-3-Clause notice, in
[LICENSE](LICENSE), together with the patent grant in [PATENTS](PATENTS).

This project is an implementation of a codec. It gives you no special rights on any patents that may read on JPEG XL.
