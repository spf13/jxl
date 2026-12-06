package jxl

import (
	"runtime"
	"runtime/debug"
	"sync"
	"testing"
	"weak"
)

// resetPlaneCache empties the shared cache so a test sees only its own
// planes. Cache entries are weak and die at any GC, so it also finishes any
// cycle in flight and turns the collector off for the rest of the test;
// tests that want a collection call runtime.GC themselves.
func resetPlaneCache(t *testing.T) {
	t.Helper()

	runtime.GC()

	old := debug.SetGCPercent(-1)
	t.Cleanup(func() { debug.SetGCPercent(old) })

	planeCache.mu.Lock()
	planeCache.free = nil
	planeCache.mu.Unlock()
}

func cachedPlanes() int {
	planeCache.mu.Lock()
	defer planeCache.mu.Unlock()

	return len(planeCache.free)
}

func TestArenaReusesFreedPlanes(t *testing.T) {
	resetPlaneCache(t)

	var a arena

	b := a.getDirty(100)
	b[0] = 42

	a.put(b)

	got := a.getDirty(80)
	if &got[0] != &b[0] {
		t.Fatal("getDirty did not reuse the freed plane")
	}

	if len(got) != 80 || got[0] != 42 {
		t.Fatalf("getDirty returned len %d, first %v; want 80 and the old contents", len(got), got[0])
	}

	a.put(got)

	z := a.get(100)
	if &z[0] != &b[0] {
		t.Fatal("get did not reuse the freed plane")
	}

	for i, v := range z {
		if v != 0 {
			t.Fatalf("get returned a dirty plane: [%d] = %v", i, v)
		}
	}

	if cachedPlanes() != 0 {
		t.Fatalf("cache holds %d planes after the only one was taken", cachedPlanes())
	}
}

func TestArenaBestFitAndDedup(t *testing.T) {
	resetPlaneCache(t)

	var a arena

	small, mid, big := make([]float32, 50), make([]float32, 100), make([]float32, 200)

	a.putAll([][]float32{big, small, mid})
	a.put(mid[:10]) // same backing array: must not be cached twice

	if n := cachedPlanes(); n != 3 {
		t.Fatalf("cache holds %d planes, want 3", n)
	}

	if got := a.getDirty(60); &got[0] != &mid[0] {
		t.Fatal("take(60) did not pick the smallest plane that fits")
	}

	if got := a.getDirty(10); &got[0] != &small[0] {
		t.Fatal("take(10) did not pick the smallest plane")
	}

	if got := a.take(300); got != nil {
		t.Fatal("take returned a plane smaller than requested")
	}

	runtime.KeepAlive(big)
}

func TestArenaTakeClearsVacatedSlot(t *testing.T) {
	resetPlaneCache(t)

	var a arena

	keep := [][]float32{make([]float32, 10), make([]float32, 20), make([]float32, 30)}

	a.putAll(keep)
	a.getDirty(15) // removes the middle entry

	planeCache.mu.Lock()
	tail := planeCache.free[len(planeCache.free):cap(planeCache.free)]
	planeCache.mu.Unlock()

	for i, w := range tail {
		if w != (weak.Pointer[[]float32]{}) {
			t.Fatalf("slot %d past len still holds a weak pointer", i)
		}
	}

	runtime.KeepAlive(keep)
}

func TestArenaEvictsOldest(t *testing.T) {
	resetPlaneCache(t)

	var a arena

	planes := make([][]float32, maxCachedPlanes+6)
	for i := range planes {
		planes[i] = make([]float32, 8)
		a.put(planes[i])
	}

	if n := cachedPlanes(); n != maxCachedPlanes {
		t.Fatalf("cache holds %d planes, want %d", n, maxCachedPlanes)
	}

	for i, p := range planes {
		want := i >= len(planes)-maxCachedPlanes
		if got := a.holds(p); got != want {
			t.Fatalf("plane %d cached = %v, want %v", i, got, want)
		}
	}

	runtime.KeepAlive(planes)
}

//go:noinline
func putUnreferenced(a *arena, n int) { a.put(make([]float32, n)) }

func TestArenaReleasesAtGC(t *testing.T) {
	resetPlaneCache(t)

	var a arena

	putUnreferenced(&a, 1<<16)

	runtime.GC()
	runtime.GC()

	if got := a.take(1); got != nil {
		t.Fatal("cache kept a plane alive across GC")
	}

	if n := cachedPlanes(); n != 0 {
		t.Fatalf("cache still lists %d dead planes", n)
	}
}

// TestArenaConcurrent hands planes between goroutines; run with -race. Each
// goroutine stamps the planes it holds and checks the stamp before freeing,
// so a plane given to two holders at once fails.
func TestArenaConcurrent(t *testing.T) {
	resetPlaneCache(t)

	var wg sync.WaitGroup

	for g := range 16 {
		wg.Add(1)

		go func() {
			defer wg.Done()

			var a arena

			for i := range 500 {
				n := 64 + (g*7+i)%64
				b := a.getDirty(n)
				stamp := float32(g*1000 + i)

				for j := range b {
					b[j] = stamp
				}

				if i%5 == 0 {
					runtime.Gosched()
				}

				for j, v := range b {
					if v != stamp {
						t.Errorf("goroutine %d: plane shared, [%d] = %v want %v", g, j, v, stamp)

						return
					}
				}

				a.put(b)
			}
		}()
	}

	wg.Wait()
}
