//go:build amd64 && !noasm

package jxl

// wpPredict is predictAndPropertyGo in assembly.
//
//go:noescape
func wpPredict(s *wpState, x int, d *predData) (int64, int32)

// wpUpdateAVX2 is updateErrorsGo in assembly.
//
//go:noescape
func wpUpdateAVX2(s *wpState, correct int32, x int)

func (s *wpState) predictAndProperty(x int, d *predData) (int64, int32) {
	return wpPredict(s, x, d)
}

func (s *wpState) updateErrors(correct int32, x int) {
	if hasAVX2 {
		wpUpdateAVX2(s, correct, x)

		return
	}

	s.updateErrorsGo(correct, x)
}
