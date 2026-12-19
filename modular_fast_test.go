package jxl

import (
	"bytes"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// withSlowModular runs fn with decodeChannelFast disabled.
func withSlowModular(t *testing.T, fn func()) {
	t.Helper()

	modularFastPath = false
	defer func() { modularFastPath = true }()

	fn()
}

// TestModularFastPathStreams decodes every testdata stream with the modular
// fast path on and off and requires identical results, errors included.
func TestModularFastPathStreams(t *testing.T) {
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

		fast, fastErr := DecodeAll(bytes.NewReader(data))

		var (
			slow    *JXL
			slowErr error
		)

		withSlowModular(t, func() { slow, slowErr = DecodeAll(bytes.NewReader(data)) })

		if (fastErr == nil) != (slowErr == nil) || (fastErr != nil && fastErr.Error() != slowErr.Error()) {
			t.Errorf("%s: fast error %v, slow error %v", f, fastErr, slowErr)

			continue
		}

		if !reflect.DeepEqual(fast, slow) {
			t.Errorf("%s: fast and slow modular decodes differ", f)
		}
	}
}

// TestModularRoundTripSlowPath reruns random modular round trips with the
// fast path off, so the generic loop keeps its own coverage.
func TestModularRoundTripSlowPath(t *testing.T) {
	rng := rand.New(rand.NewPCG(107, 109))
	shapes := [][2]int{{13, 9}, {7, 4}, {13, 9}}

	withSlowModular(t, func() {
		for _, leaves := range []int{1, 3, 8} {
			for _, maxProperty := range []int{0, 15, 19} {
				src := randomModImage(rng, shapes, 200)
				tree := &maTree{nodes: serializeTree(randomTree(rng, leaves, maxProperty, true))}

				tree.finish()

				if err := roundTripModular(t, src, tree, 1, defaultWeightedHeader()); err != nil {
					t.Fatalf("leaves %d property %d: %v", leaves, maxProperty, err)
				}
			}
		}
	})
}

// randomChannelTree builds a tree whose splits favour the channel (0),
// stream (1) and weighted-predictor (15) properties, with an occasional
// other property so that channelSubtree also has to reject subtrees.
func randomChannelTree(rng *rand.Rand, depth int) *treeSpec {
	if depth == 0 || rng.IntN(4) == 0 {
		return randomLeaf(rng, true)
	}

	props := [...]int32{0, 0, 1, 1, 15, 15, 15, 2}
	p := props[rng.IntN(len(props))]

	v := int32(rng.IntN(5)) - 1
	if p == wpProperty {
		v = int32(rng.IntN(41)) - 20
	}

	return &treeSpec{
		property: p, val: v,
		left:  randomChannelTree(rng, depth-1),
		right: randomChannelTree(rng, depth-1),
	}
}

// TestChannelSubtreeWalk checks that, for every subtree channelSubtree
// accepts, walking it on the WP property alone lands on the same leaf as
// the full tree walk.
func TestChannelSubtreeWalk(t *testing.T) {
	rng := rand.New(rand.NewPCG(113, 127))

	accepted, rejected := 0, 0

	for range 5000 {
		tree := &maTree{nodes: serializeTree(randomChannelTree(rng, 6))}

		for chan_ := range 4 {
			for stream := range 3 {
				root, used, _, ok := channelSubtree(tree, chan_, stream)
				if !ok || used&^(1<<wpProperty) != 0 {
					rejected++

					continue
				}

				accepted++

				for _, wpv := range []int32{-25, -3, -1, 0, 1, 2, 7, 30} {
					props := make([]int32, numNonRefProperties)
					props[0], props[1], props[wpProperty] = int32(chan_), int32(stream), wpv

					want := tree.walk(props)

					i := root
					for tree.nodes[i].property >= 0 {
						n := &tree.nodes[i]

						i = n.child
						if props[n.property] <= n.val {
							i++
						}
					}

					if got := &tree.nodes[i]; got != want {
						t.Fatalf("channel %d stream %d wp %d: subtree leaf %d, walk leaf %+v",
							chan_, stream, wpv, i, *want)
					}
				}
			}
		}
	}

	if accepted == 0 || rejected == 0 {
		t.Fatalf("accepted %d, rejected %d: both paths must be exercised", accepted, rejected)
	}
}

// TestModularPrefixNeighborFastPath decodes a prefix-coded stream whose tree
// splits only on the direct neighbor properties through the compiled dispatch
// and through the generic walk, requiring identical channels. LZ77 streams
// share the dispatch's non-ANS symbol path, but the encoder never writes one.
func TestModularPrefixNeighborFastPath(t *testing.T) {
	rng := rand.New(rand.NewPCG(211, 223))
	src := randomModImage(rng, [][2]int{{37, 23}, {37, 23}}, 20)

	tree := &maTree{nodes: serializeTree(&treeSpec{
		property: 4, val: 2,
		left: &treeSpec{property: 7, val: 0,
			left: predictorLeaf(predGradient), right: predictorLeaf(predWest)},
		right: &treeSpec{property: 6, val: -1,
			left: predictorLeaf(predNorth), right: predictorLeaf(predGradient)},
	})}
	tree.finish()

	var w bitWriter

	src.encodeStream(&w, &groupHeader{wp: defaultWeightedHeader()}, tree, 1)
	if err := w.err(); err != nil {
		t.Fatal(err)
	}
	if !tree.histograms.usePrefix {
		t.Fatal("encoder picked ANS coding; the test needs a prefix stream")
	}

	data := append(w.bytes(), 0, 0, 0, 0, 0, 0, 0, 0)

	before := modularNeighborDecodes.Load()

	fast := emptyLike(src)

	r := newBitReader(data)
	fast.decodeStream(r, nil, nil, 1)
	if err := r.err(); err != nil {
		t.Fatal(err)
	}

	if n := modularNeighborDecodes.Load() - before; n != int64(len(src.channels)) {
		t.Fatalf("compiled dispatch decoded %d channels, want %d", n, len(src.channels))
	}

	slow := emptyLike(src)

	withSlowModular(t, func() {
		r := newBitReader(data)
		slow.decodeStream(r, nil, nil, 1)

		if err := r.err(); err != nil {
			t.Fatal(err)
		}
	})

	for i := range src.channels {
		a, b := fast.channels[i].data, slow.channels[i].data
		if len(a) != len(b) {
			t.Fatalf("channel %d length %d, want %d", i, len(a), len(b))
		}

		for j := range a {
			if a[j] != b[j] {
				t.Fatalf("channel %d sample %d: compiled %d, generic %d", i, j, a[j], b[j])
			}
		}
	}
}
