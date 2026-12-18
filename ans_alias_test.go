package jxl

import (
	"math/rand/v2"
	"testing"
)

// unpackBucket reverses ansBucket.pack.
func unpackBucket(v uint64) ansBucket {
	return ansBucket{
		aliasCutoff:  uint8(v),
		aliasSymbol:  uint8(v >> abSymbol),
		dist:         uint16(v >> abDist),
		aliasOffset:  uint16(v >> abOffset),
		aliasDistXor: uint16(v >> abDistXor),
	}
}

// refLookup is the pre-packing alias-table lookup, spelled out over the
// unpacked entry. The packed lookup must agree with it on every index.
func refLookup(h *ansHistogram, idx uint32) (symbol, dist, offset uint32) {
	i := idx >> h.logBucket
	pos := idx & h.bucketMask

	b := unpackBucket(h.buckets[i])

	var alias uint32
	if pos >= uint32(b.aliasCutoff) {
		alias = 1
	}

	dist = uint32(b.dist) ^ uint32(b.aliasDistXor)*alias
	symbol = uint32(b.aliasSymbol)*alias | i*(1-alias)
	offset = uint32(b.aliasOffset)*alias + pos

	return symbol, dist, offset
}

// packedDist builds a frequency table over alphabetSize symbols summing to
// sumProbs, following one of the shapes the ANS reader produces: a single
// symbol, two symbols, an even spread, and an arbitrary partition.
func packedDist(kind int, alphabetSize int, logAlphaSize int, r *rand.Rand) []uint16 {
	dist := make([]uint16, 1<<logAlphaSize)

	switch kind {
	case 0: // single symbol
		dist[r.IntN(len(dist))] = sumProbs
	case 1: // two symbols
		i := r.IntN(len(dist))
		j := (i + 1 + r.IntN(len(dist)-1)) % len(dist)
		dist[i] = uint16(1 + r.IntN(sumProbs-1))
		dist[j] = uint16(sumProbs - int(dist[i]))
	case 2: // even spread
		n := 1 + r.IntN(len(dist))
		each := uint16(sumProbs / n)
		left := sumProbs
		for k := range n {
			v := min(each, uint16(left))
			dist[k] = v
			left -= int(v)
		}
		dist[0] += uint16(left)
	default: // arbitrary partition of sumProbs
		left := sumProbs
		for i := range len(dist) - 1 {
			if left == 0 {
				break
			}

			v := r.IntN(min(left, 256) + 1)
			dist[i] = uint16(v)
			left -= v
		}
		dist[len(dist)-1] += uint16(left)
	}

	return dist
}

// TestANSPackedBucketsExhaustive compares the packed alias lookups against the
// unpacked reference on every table index, for single-symbol tables, bucket
// boundaries, and randomized legal histograms.
func TestANSPackedBucketsExhaustive(t *testing.T) {
	r := rand.New(rand.NewPCG(11, 13))

	for _, logAlphaSize := range []int{1, 2, 5, 8} {
		tableSize := 1 << logAlphaSize

		for kind := range 4 {
			for trial := range 24 {
				alphabetSize := tableSize
				if trial%3 == 0 {
					alphabetSize = 1 + r.IntN(tableSize)
				}

				dist := packedDist(kind, alphabetSize, logAlphaSize, r)

				var s ansScratch

				s.init(1, tableSize)

				var h ansHistogram

				h.build(dist, alphabetSize, logAlphaSize, &s)

				if len(h.buckets) != tableSize {
					t.Fatalf("logAlpha %d kind %d: %d buckets, want %d", logAlphaSize, kind, len(h.buckets), tableSize)
				}

				for idx := range uint32(sumProbs) {
					gotSym, gotDist, gotOff := h.lookup(idx)
					wantSym, wantDist, wantOff := refLookup(&h, idx)

					if gotSym != wantSym || gotDist != wantDist || gotOff != wantOff {
						t.Fatalf("logAlpha %d kind %d trial %d idx %d: got (%d,%d,%d), want (%d,%d,%d)",
							logAlphaSize, kind, trial, idx, gotSym, gotDist, gotOff, wantSym, wantDist, wantOff)
					}

					if gotDist == 0 || uint32(gotOff) >= uint32(sumProbs) {
						t.Fatalf("idx %d: degenerate entry dist %d offset %d", idx, gotDist, gotOff)
					}
				}
			}
		}
	}
}

// TestANSPackedSingleSymbolTable checks the whole-bucket single-symbol tables
// the reader builds without the alias map.
func TestANSPackedSingleSymbolTable(t *testing.T) {
	const logAlphaSize = 4

	tableSize := 1 << logAlphaSize

	for sym := range tableSize {
		dist := make([]uint16, tableSize)
		dist[sym] = sumProbs

		var s ansScratch

		s.init(1, tableSize)

		var h ansHistogram

		h.build(dist, tableSize, logAlphaSize, &s)

		if h.singleSymbol != int32(sym) {
			t.Fatalf("singleSymbol = %d, want %d", h.singleSymbol, sym)
		}

		for idx := range uint32(sumProbs) {
			gotSym, gotDist, gotOff := h.lookup(idx)
			wantSym, wantDist, wantOff := refLookup(&h, idx)

			if gotSym != wantSym || gotDist != wantDist || gotOff != wantOff {
				t.Fatalf("sym %d idx %d: got (%d,%d,%d), want (%d,%d,%d)",
					sym, idx, gotSym, gotDist, gotOff, wantSym, wantDist, wantOff)
			}
		}
	}
}
