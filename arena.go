package jxl

import (
	"sync"
	"weak"
)

// arena recycles float32 planes. Freed planes go to a cache shared by all
// decoders, so a decode that follows another (a library scan, say) reuses
// memory that is already mapped instead of faulting in fresh pages. The
// cache holds its planes weakly: whatever is still unused at the next
// garbage collection is freed as before, so it never pins memory.
type arena struct{}

// maxCachedPlanes bounds the cache scan; older entries are dropped first.
const maxCachedPlanes = 64

var planeCache struct {
	mu   sync.Mutex
	free []weak.Pointer[[]float32]
}

func (a *arena) take(n int) []float32 {
	if a == nil {
		return nil
	}

	c := &planeCache

	c.mu.Lock()
	defer c.mu.Unlock()

	best, bestCap := -1, 0
	live := c.free[:0]

	var bestBuf []float32

	for _, w := range c.free {
		p := w.Value()
		if p == nil {
			continue
		}

		live = append(live, w)

		if b := *p; cap(b) >= n && (best < 0 || cap(b) < bestCap) {
			best, bestCap, bestBuf = len(live)-1, cap(b), b
		}
	}

	clear(c.free[len(live):])
	c.free = live

	if best < 0 {
		return nil
	}

	n0 := len(c.free)
	c.free = append(c.free[:best], c.free[best+1:]...)
	clear(c.free[len(c.free):n0]) // drop the stale copy of the last entry

	return bestBuf[:n]
}

func (a *arena) get(n int) []float32 {
	b := a.take(n)
	if b == nil {
		return make([]float32, n)
	}

	clear(b)

	return b
}

func (a *arena) getDirty(n int) []float32 {
	if b := a.take(n); b != nil {
		return b
	}

	return make([]float32, n)
}

func (a *arena) put(b []float32) {
	if a == nil || cap(b) == 0 {
		return
	}

	b = b[:cap(b)]

	c := &planeCache

	c.mu.Lock()
	defer c.mu.Unlock()

	for _, w := range c.free {
		if p := w.Value(); p != nil && &(*p)[0] == &b[0] {
			return
		}
	}

	if len(c.free) >= maxCachedPlanes {
		c.free = append(c.free[:0], c.free[1:]...)
	}

	c.free = append(c.free, weak.Make(&b))
}

func (a *arena) putAll(bs [][]float32) {
	for _, b := range bs {
		a.put(b)
	}
}
