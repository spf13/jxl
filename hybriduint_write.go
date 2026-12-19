package jxl

import (
	"math"
	"math/bits"
)

func newHybridUint(splitExponent, msbInToken, lsbInToken uint32) hybridUint {
	return hybridUint{
		splitToken:    1 << splitExponent,
		splitExponent: splitExponent,
		msbInToken:    msbInToken,
		lsbInToken:    lsbInToken,
	}
}

func (h *hybridUint) write(w *bitWriter, logAlphaSize int) {
	if h.splitExponent > uint32(logAlphaSize) || h.splitToken != 1<<h.splitExponent ||
		h.msbInToken+h.lsbInToken > h.splitExponent {
		w.setErr(ErrInvalid)

		return
	}

	w.bits(ceilLog2(uint32(logAlphaSize)+1), uint64(h.splitExponent))

	if h.splitExponent == uint32(logAlphaSize) {
		if h.msbInToken != 0 || h.lsbInToken != 0 {
			w.setErr(ErrInvalid)
		}

		return
	}

	w.bits(ceilLog2(h.splitExponent+1), uint64(h.msbInToken))
	w.bits(ceilLog2(h.splitExponent-h.msbInToken+1), uint64(h.lsbInToken))
}

func (h hybridUint) encode(v uint32) (token, nbits, extra uint32) {
	if v < h.splitToken {
		return v, 0, 0
	}

	n := uint32(bits.Len32(v)) - 1
	inToken := h.msbInToken + h.lsbInToken
	nbits = n - inToken
	low := v & (1<<h.lsbInToken - 1)
	msb := (v >> (nbits + h.lsbInToken)) & (1<<h.msbInToken - 1)
	extra = (v >> h.lsbInToken) & (1<<nbits - 1)
	token = h.splitToken + ((n-h.splitExponent)<<inToken | msb<<h.lsbInToken | low)

	return token, nbits, extra
}

func (h hybridUint) extraBits(token uint32) int {
	if token < h.splitToken {
		return 0
	}

	inToken := h.msbInToken + h.lsbInToken

	return int(h.splitExponent + (token-h.splitToken)>>inToken - inToken)
}

func uintConfigCost(h hybridUint, hist []histEntry, s *uintCostScratch,
	maxAlphabet int, total, limit float64,
) (float64, bool) {
	tokens, used := s.tokens, s.used[:0]
	splitToken := h.splitToken
	splitExp := h.splitExponent
	msbIn := h.msbInToken
	lsbIn := h.lsbInToken
	inToken := msbIn + lsbIn
	lowMask := uint32(1)<<lsbIn - 1
	msbMask := uint32(1)<<msbIn - 1

	var raw float64

	for _, e := range hist {
		v := e.value
		token := v

		if v >= splitToken {
			n := uint32(bits.Len32(v)) - 1
			nbits := n - inToken
			low := v & lowMask
			msb := (v >> (nbits + lsbIn)) & msbMask
			token = splitToken + ((n-splitExp)<<inToken | msb<<lsbIn | low)
			raw += float64(e.count) * float64(nbits)
		}

		if int(token) >= maxAlphabet || raw >= limit {
			for _, t := range used {
				tokens[t] = 0
			}

			s.used = used

			return 0, false
		}

		if tokens[token] == 0 {
			used = append(used, token)
		}

		tokens[token] += e.count
	}

	s.used = used

	cost := raw
	logCache, logGen, gen := s.logCache, s.logGen, s.gen

	for _, t := range used {
		c := tokens[t]
		tokens[t] = 0

		var lg float64

		if uint64(c) < uint64(len(logCache)) {
			if logGen[c] == gen {
				lg = logCache[c]
			} else {
				lg = math.Log2(total / float64(c))
				logCache[c] = lg
				logGen[c] = gen
			}
		} else {
			lg = math.Log2(total / float64(c))
		}

		cost += float64(c)*lg + tableBitsPerSymbol
	}

	return cost, true
}

type uintCostScratch struct {
	tokens   []uint32
	used     []uint32
	logCache []float64
	logGen   []uint32
	gen      uint32
}

const (
	tableBitsPerSymbol = 3
	logRatioCacheSize  = 4096
)

func chooseUintConfig(hist []histEntry, logAlphaSize, maxAlphabet int,
	s *uintCostScratch,
) hybridUint {
	best := newHybridUint(uint32(logAlphaSize), 0, 0)
	bestCost := math.Inf(1)

	if cap(s.tokens) < maxAlphabet {
		s.tokens = make([]uint32, maxAlphabet)
	}

	s.tokens = s.tokens[:maxAlphabet]

	if len(s.logCache) < logRatioCacheSize {
		s.logCache = make([]float64, logRatioCacheSize)
		s.logGen = make([]uint32, logRatioCacheSize)
	}

	s.gen++
	if s.gen == 0 {
		clear(s.logGen)
		s.gen = 1
	}

	var total float64
	for _, e := range hist {
		total += float64(e.count)
	}

	for se := 0; se <= logAlphaSize; se++ {
		for msb := 0; msb <= se; msb++ {
			for lsb := 0; lsb+msb <= se; lsb++ {
				if se == logAlphaSize && (msb != 0 || lsb != 0) {
					continue
				}

				h := newHybridUint(uint32(se), uint32(msb), uint32(lsb))

				cost, ok := uintConfigCost(h, hist, s, maxAlphabet, total, bestCost)
				if ok && cost < bestCost {
					best, bestCost = h, cost
				}
			}
		}
	}

	return best
}
