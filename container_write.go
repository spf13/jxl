package jxl

import (
	"encoding/binary"
	"math"
)

// appendBox appends an ISOBMFF box, switching to the 64-bit extended size the
// format requires when the payload does not fit a 32-bit size field.
func appendBox(dst []byte, typ string, body []byte) []byte {
	if uint64(len(body))+8 > math.MaxUint32 {
		var h [16]byte

		binary.BigEndian.PutUint32(h[:4], 1)
		copy(h[4:8], typ)
		binary.BigEndian.PutUint64(h[8:], uint64(len(body))+16)

		dst = append(dst, h[:]...)

		return append(dst, body...)
	}

	var h [8]byte

	binary.BigEndian.PutUint32(h[:4], uint32(len(body))+8)
	copy(h[4:8], typ)

	dst = append(dst, h[:]...)

	return append(dst, body...)
}

// containerize wraps a codestream in an ISO/IEC 18181-2 container carrying the
// EXIF and XMP payloads it is given. EXIF must be raw TIFF bytes.
func containerize(codestream, exif, xmp []byte) []byte {
	out := make([]byte, 0, len(sigContainer)+16+16+len(codestream)+16+len(exif)+16+len(xmp))

	out = append(out, sigContainer...)
	out = appendBox(out, "ftyp", []byte("jxl \x00\x00\x00\x00jxl "))
	out = appendBox(out, "jxlc", codestream)

	if len(exif) > 0 {
		// The Exif box starts with the exif_tiff_header_offset, which is zero
		// when the TIFF header follows it directly.
		body := make([]byte, 4, 4+len(exif))
		body = append(body, exif...)

		out = appendBox(out, "Exif", body)
	}

	if len(xmp) > 0 {
		out = appendBox(out, "xml ", xmp)
	}

	return out
}
