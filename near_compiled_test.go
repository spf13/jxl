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

					if got.id != want.id {
						t.Fatalf("leaf id %d, want %d", got.id, want.id)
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

// TestNearCompiledPrefixLeaves checks that a prefix-coded tree compiles: its
// leaves carry no ANS histogram, and each keeps the context id the prefix
// symbol reader needs, so leaves that only differ by context stay distinct.
func TestNearCompiledPrefixLeaves(t *testing.T) {
	rng := rand.New(rand.NewPCG(401, 409))

	compiled := 0

	for range 200 {
		tree := nearTestTree(t, rng, 1+rng.IntN(40))
		tree.histograms.usePrefix = true
		tree.histograms.ans.histograms = nil
		tree.histograms.uintConfigs = nil

		var scratch []nearQuad

		quads, ok := (&modImage{}).compileNear(tree, 0, 1, &scratch)
		if !ok {
			continue
		}

		compiled++

		props := make([]int32, numNonRefProperties)
		props[0], props[1] = 0, 1

		for range 100 {
			for p := 2; p < numNonRefProperties; p++ {
				props[p] = int32(rng.IntN(41)) - 20
			}

			want := tree.walk(props)
			got := nearLeafAt(quads, props)

			if got.pred != want.predictor() || got.val != want.val ||
				got.mul != want.child || got.id != want.id {
				t.Fatalf("prefix leaf mismatch: got pred %d off %d mul %d id %d, want pred %d off %d mul %d id %d",
					got.pred, got.val, got.mul, got.id, want.predictor(), want.val, want.child, want.id)
			}

			if got.ah != nil || got.huCfg != nil {
				t.Fatal("prefix leaf carries an ANS histogram")
			}
		}
	}

	if compiled == 0 {
		t.Fatal("no prefix-coded tree compiled")
	}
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

// nearIdenticalTree builds splits over the absolute-north property whose
// leaves all predict with gradient, so only their ids differ.
func nearDedupeTree() *maTree {
	tree := &maTree{nodes: serializeTree(&treeSpec{
		property: 4, val: 0,
		left:  predictorLeaf(predGradient),
		right: predictorLeaf(predGradient),
	})}
	tree.finish()

	return tree
}

// nearDedupeLeaf walks the compiled tree for one split outcome and returns the
// leaf it lands on.
func nearDedupeLeaf(t *testing.T, quads []nearQuad, north int32) *nearQuad {
	t.Helper()

	props := make([]int32, numNonRefProperties)
	props[4] = north

	return nearLeafAt(quads, props)
}

// TestNearCompiledLeafDedupe checks the leaf identity the compiler dedupes on.
// ANS leaves that resolve one histogram cluster share an entry, leaves in
// different clusters do not, and prefix leaves stay distinct through their
// context id even when the context map sends them to the same cluster.
func TestNearCompiledLeafDedupe(t *testing.T) {
	t.Run("ans same cluster", func(t *testing.T) {
		tree := nearDedupeTree()
		tree.histograms.contextMap = []uint8{0, 0}
		tree.histograms.ans.histograms = make([]ansHistogram, 1)
		tree.histograms.uintConfigs = make([]hybridUint, 1)

		var scratch []nearQuad

		quads, ok := (&modImage{}).compileNear(tree, 0, 1, &scratch)
		if !ok {
			t.Fatal("tree did not compile")
		}

		left := nearDedupeLeaf(t, quads, 0)
		right := nearDedupeLeaf(t, quads, 1)

		if left.ah != right.ah || left.ah != &tree.histograms.ans.histograms[0] {
			t.Fatal("leaves in one ANS cluster did not share an entry")
		}
	})

	t.Run("ans distinct clusters", func(t *testing.T) {
		tree := nearDedupeTree()
		tree.histograms.contextMap = []uint8{0, 1}
		tree.histograms.ans.histograms = make([]ansHistogram, 2)
		tree.histograms.uintConfigs = make([]hybridUint, 2)

		var scratch []nearQuad

		quads, ok := (&modImage{}).compileNear(tree, 0, 1, &scratch)
		if !ok {
			t.Fatal("tree did not compile")
		}

		left := nearDedupeLeaf(t, quads, 0)
		right := nearDedupeLeaf(t, quads, 1)

		h0, h1 := &tree.histograms.ans.histograms[0], &tree.histograms.ans.histograms[1]
		if left.ah == right.ah ||
			(left.ah != h0 || right.ah != h1) && (left.ah != h1 || right.ah != h0) {
			t.Fatal("leaves in distinct ANS clusters shared an entry")
		}
	})

	t.Run("prefix same cluster", func(t *testing.T) {
		tree := nearDedupeTree()
		tree.histograms.usePrefix = true
		tree.histograms.contextMap = []uint8{0, 0}

		var scratch []nearQuad

		quads, ok := (&modImage{}).compileNear(tree, 0, 1, &scratch)
		if !ok {
			t.Fatal("tree did not compile")
		}

		left := nearDedupeLeaf(t, quads, 0)
		right := nearDedupeLeaf(t, quads, 1)

		if left.ah != nil || right.ah != nil {
			t.Fatal("prefix leaf carries an ANS histogram")
		}
		if left.id == right.id {
			t.Fatal("prefix leaves with distinct ids merged")
		}
	})

}

// nearChain returns a chain of n splits on the absolute-north property with
// every leaf identical, and nearJoin joins specs in pairs, keeping the depth
// within the compile budget.
func nearChain(n int) *treeSpec {
	if n == 0 {
		return predictorLeaf(predGradient)
	}

	return &treeSpec{property: 4, val: 0, left: predictorLeaf(predGradient), right: nearChain(n - 1)}
}

func nearJoin(specs []*treeSpec) *treeSpec {
	for val := int32(0); len(specs) > 1; val++ {
		var next []*treeSpec

		for i := 0; i+1 < len(specs); i += 2 {
			next = append(next, &treeSpec{property: 4, val: val, left: specs[i], right: specs[i+1]})
		}

		if len(specs)%2 != 0 {
			next = append(next, specs[len(specs)-1])
		}

		specs = next
	}

	return specs[0]
}

// TestNearCompiledDedupesANSLeaves checks that a 1,506-leaf ANS tree whose
// leaves all resolve one histogram cluster compiles. Deduping on the leaf id
// alone would append an entry per leaf and overflow the entry table, bailing
// to the generic walk; deduping on the cluster keeps the tree under it.
func TestNearCompiledDedupesANSLeaves(t *testing.T) {
	specs := make([]*treeSpec, 6)
	for i := range specs {
		specs[i] = nearChain(250)
	}

	tree := &maTree{nodes: serializeTree(nearJoin(specs))}
	tree.finish()

	leaves := 0
	for i := range tree.nodes {
		if tree.nodes[i].isLeaf() {
			leaves++
		}
	}
	if leaves != 1506 {
		t.Fatalf("built %d leaves, want 1506", leaves)
	}

	tree.histograms.contextMap = make([]uint8, len(tree.nodes))
	tree.histograms.ans.histograms = make([]ansHistogram, 1)
	tree.histograms.uintConfigs = make([]hybridUint, 1)

	var scratch []nearQuad

	quads, ok := (&modImage{}).compileNear(tree, 0, 1, &scratch)
	if !ok {
		t.Fatalf("%d-leaf ANS tree with one cluster did not compile", leaves)
	}

	// One entry per leaf would overflow the table, so deduping on the cluster
	// is what keeps this tree on the fast path.
	if len(quads)+leaves <= maxNearEntries {
		t.Fatalf("compiled %d entries; one per %d leaves would still fit in %d",
			len(quads), leaves, maxNearEntries)
	}
}
