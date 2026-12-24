package vector

import (
	"encoding/binary"
	"math"
)

func l2SquaredGeneric(a, b []byte) float64 {
	b = b[:len(a)]
	var sum float64
	i := 0
	for ; i+16 <= len(a); i += 16 {
		d0 := f32At(a, i) - f32At(b, i)
		d1 := f32At(a, i+4) - f32At(b, i+4)
		d2 := f32At(a, i+8) - f32At(b, i+8)
		d3 := f32At(a, i+12) - f32At(b, i+12)
		sum += d0*d0 + d1*d1 + d2*d2 + d3*d3
	}
	for ; i+4 <= len(a); i += 4 {
		d := f32At(a, i) - f32At(b, i)
		sum += d * d
	}
	return sum
}

func f32At(b []byte, i int) float64 {
	return float64(math.Float32frombits(binary.LittleEndian.Uint32(b[i:])))
}

func l2SquaredInt8Generic(a, b []byte) int64 {
	b = b[:len(a)]
	var sum int64
	for i := range a {
		d := int64(int8(a[i])) - int64(int8(b[i]))
		sum += d * d
	}
	return sum
}

func dotInt8Generic(a, b []byte) int64 {
	b = b[:len(a)]
	var sum int64
	for i := range a {
		sum += int64(int8(a[i])) * int64(int8(b[i]))
	}
	return sum
}

func scanFloat32ChunkGeneric(query, vecs []byte, vs, count int, out []float64) {
	for i := range count {
		out[i] = l2Squared(query, vecs[i*vs:(i+1)*vs])
	}
}

func scanInt8ChunkGeneric(query, vecs []byte, norms []int64, normQ int64, vs, count int, out []int64) {
	for i := range count {
		out[i] = normQ + norms[i] - 2*dotInt8(query, vecs[i*vs:(i+1)*vs])
	}
}
