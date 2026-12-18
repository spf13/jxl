package jxl

import (
	"math/rand/v2"
	"testing"
)

// nearTestTree builds a tree over properties 0..15 together with the histogram
// context map and cluster tables compileNear reads.
func nearTestTree(t *testing.T, rng *rand.Rand, leaves int) *maTree {
	t.Helper()

	tree := &maTree{nodes: serializeTree(randomTree(rng, leaves, numNonRefProperties-1, true))}
	tree.finish()

	n := len(tree.nodes)
	tree.histograms.contextMap = make([]uint8, n)
	tree.histograms.ans.histograms = make([]ansHistogram, n)
	tree.histograms.uintConfigs = make([]hybridUint, n)

	for i := range tree.histograms.contextMap {
		tree.histograms.contextMap[i] = uint8(i)
	}

	return tree
}

// TestNearCompiledTreeMatchesWalk checks the compiled near dispatch against
// maTree.walk on randomized trees: the leaf it selects must carry the walk's
// predictor, offset, multiplier, and entropy context.
func TestNearCompiledTreeMatchesWalk(t *testing.T) {
	rng := rand.New(rand.NewPCG(201, 203))
	accepted, rejected := 0, 0

	for range 600 {
		tree := nearTestTree(t, rng, 1+rng.IntN(60))

		for chan_ := range 3 {
			for stream := range 2 {
				var scratch []nearQuad

				quads, ok := (&modImage{}).compileNear(tree, chan_, stream, &scratch)

				if !ok {
					rejected++

					continue
				}

				accepted++

				props := make([]int32, numNonRefProperties)
				props[0], props[1] = int32(chan_), int32(stream)

				for range 200 {
					for p := 2; p < numNonRefProperties; p++ {
						props[p] = int32(rng.IntN(41)) - 20
					}

					want := tree.walk(props)
					got := nearLeafAt(quads, props)

					if got.pred != want.predictor() || got.val != want.val || got.mul != want.child {
						t.Fatalf("leaf mismatch: got pred %d off %d mul %d, want pred %d off %d mul %d",
							got.pred, got.val, got.mul, want.predictor(), want.val, want.child)
					}

					if want.id >= uint32(len(tree.histograms.contextMap)) {
						t.Fatalf("leaf id %d outside context map", want.id)
					}

					cl := tree.histograms.contextMap[want.id]
					if got.ah != &tree.histograms.ans.histograms[cl] {
						t.Fatalf("context mismatch for leaf %d", want.id)
					}
					if got.huCfg != &tree.histograms.uintConfigs[cl] {
						t.Fatalf("uint config mismatch for leaf %d", want.id)
					}
				}
			}
		}
	}

	if accepted == 0 {
		t.Fatalf("accepted %d, rejected %d: no tree compiled", accepted, rejected)
	}

	t.Logf("compiled %d channel trees, rejected %d", accepted, rejected)
}

// TestNearCompiledWideMultiplier checks that leaf multipliers use their full
// 32-bit range: the tree walk carries them as uint32, and the compiled leaf
// must keep every bit of them.
func TestNearCompiledWideMultiplier(t *testing.T) {
	rng := rand.New(rand.NewPCG(301, 307))
	tree := nearTestTree(t, rng, 24)

	wide := []uint32{0xffffffff, 0x80000000, 0x7fffffff, 1}

	for i := range tree.nodes {
		if n := &tree.nodes[i]; n.property < 0 {
			n.child = wide[i%len(wide)]
		}
	}

	var scratch []nearQuad

	quads, ok := (&modImage{}).compileNear(tree, 0, 0, &scratch)
	if !ok {
		t.Fatal("compilation refused a tree with wide multipliers")
	}

	props := make([]int32, numNonRefProperties)

	for range 400 {
		for p := 2; p < numNonRefProperties; p++ {
			props[p] = int32(rng.IntN(41)) - 20
		}

		want := tree.walk(props)
		got := nearLeafAt(quads, props)

		if got.mul != want.child {
			t.Fatalf("multiplier: got %#x, want %#x", got.mul, want.child)
		}
		if got.val != want.val || got.pred != want.predictor() {
			t.Fatalf("leaf payload: got pred %d off %d, want pred %d off %d",
				got.pred, got.val, want.predictor(), want.val)
		}
	}
}

// TestNearCompiledTreeHostile checks that a tree deeper than the compile budget
// falls back instead of compiling an unbounded structure.
func TestNearCompiledTreeHostile(t *testing.T) {
	// A left-leaning chain of splits on property 15: depth 600 exceeds the
	// compile budget, so the compiler must refuse.
	root := &treeSpec{property: -1, predictor: predZero, mul: 1}

	spec := root
	for range 600 {
		left := &treeSpec{property: -1, predictor: predGradient, mul: 1}
		right := &treeSpec{property: -1, predictor: predWeighted, mul: 1}
		spec.property, spec.val = wpProperty, 0
		spec.left, spec.right = left, right
		spec = left
	}

	tree := &maTree{nodes: serializeTree(root)}
	tree.finish()

	tree.histograms.contextMap = make([]uint8, len(tree.nodes))
	tree.histograms.ans.histograms = make([]ansHistogram, len(tree.nodes))
	tree.histograms.uintConfigs = make([]hybridUint, len(tree.nodes))

	var scratch []nearQuad

	if _, ok := (&modImage{}).compileNear(tree, 0, 0, &scratch); ok {
		t.Fatal("compiled a tree beyond the depth budget")
	}
}
