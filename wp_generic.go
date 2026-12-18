//go:build !amd64 || noasm

package jxl

func (s *wpState) predictAndProperty(x int, d *predData) (int64, int32) {
	return s.predictAndPropertyGo(x, d)
}

func (s *wpState) updateErrors(correct int32, x int) {
	s.updateErrorsGo(correct, x)
}
