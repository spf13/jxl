package jxl

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// TestGaborishEPFFusedStreams decodes every testdata stream with the banded
// gaborish + EPF pass 1 on and off, at several thread counts so the band
// edges move, and requires identical results.
func TestGaborishEPFFusedStreams(t *testing.T) {
	files, _ := filepath.Glob("testdata/streams/*.jxl")
	bench, _ := filepath.Glob("testdata/bench/*.jxl")
	files = append(files, bench...)

	if len(files) == 0 {
		t.Fatal("no testdata streams")
	}

	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}

		for _, threads := range []int{1, 3, 7, 32} {
			o := Options{Threads: threads}

			fused, fusedErr := DecodeAll(bytes.NewReader(data), o)

			fuseGaborishEPF = false
			plain, plainErr := DecodeAll(bytes.NewReader(data), o)
			fuseGaborishEPF = true

			if (fusedErr == nil) != (plainErr == nil) {
				t.Errorf("%s t%d: fused error %v, plain error %v", f, threads, fusedErr, plainErr)

				continue
			}

			if !reflect.DeepEqual(fused, plain) {
				t.Errorf("%s t%d: fused and plain decodes differ", f, threads)
			}
		}
	}
}
