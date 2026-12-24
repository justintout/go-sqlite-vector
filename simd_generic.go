//go:build !arm64 && !amd64

package vector

func l2Squared(a, b []byte) float64 {
	return l2SquaredGeneric(a, b)
}

func l2SquaredInt8(a, b []byte) int64 {
	return l2SquaredInt8Generic(a, b)
}

func dotInt8(a, b []byte) int64 {
	return dotInt8Generic(a, b)
}

func scanFloat32Chunk(query, vecs []byte, vs, count int, out []float64) {
	scanFloat32ChunkGeneric(query, vecs, vs, count, out)
}

func scanInt8Chunk(query, vecs []byte, norms []int64, normQ int64, vs, count int, out []int64) {
	scanInt8ChunkGeneric(query, vecs, norms, normQ, vs, count, out)
}
