//go:build amd64

package vector

var hasAVX2FMA = detectAVX2FMA()

func cpuid(eaxArg, ecxArg uint32) (eax, ebx, ecx, edx uint32)
func xgetbv(ecxArg uint32) (eax, edx uint32)

func detectAVX2FMA() bool {
	maxLeaf, _, _, _ := cpuid(0, 0)
	if maxLeaf < 7 {
		return false
	}
	_, _, ecx1, _ := cpuid(1, 0)
	const (
		fmaBit     = 1 << 12
		osxsaveBit = 1 << 27
		avxBit     = 1 << 28
	)
	if ecx1&(fmaBit|osxsaveBit|avxBit) != (fmaBit | osxsaveBit | avxBit) {
		return false
	}
	xcr0, _ := xgetbv(0)
	if xcr0&0x6 != 0x6 {
		return false
	}
	_, ebx7, _, _ := cpuid(7, 0)
	const avx2Bit = 1 << 5
	return ebx7&avx2Bit != 0
}

//go:noescape
func l2SquaredAVX2(a, b *byte, n int) float64

//go:noescape
func l2SquaredBatch4AVX2(q, v0, v1, v2, v3 *byte, n int, out *[4]float64)

//go:noescape
func l2SquaredInt8AVX2(a, b *byte, n int) int64

//go:noescape
func dotInt8AVX2(a, b *byte, n int) int64

//go:noescape
func dotInt8Batch4AVX2(q, v0, v1, v2, v3 *byte, n int, out *[4]int64)

func l2Squared(a, b []byte) float64 {
	n := len(a) / 4
	if n == 0 {
		return 0
	}
	if hasAVX2FMA {
		return l2SquaredAVX2(&a[0], &b[0], n)
	}
	return l2SquaredGeneric(a, b)
}

func l2SquaredInt8(a, b []byte) int64 {
	if len(a) == 0 {
		return 0
	}
	if hasAVX2FMA {
		return l2SquaredInt8AVX2(&a[0], &b[0], len(a))
	}
	return l2SquaredInt8Generic(a, b)
}

func dotInt8(a, b []byte) int64 {
	if len(a) == 0 {
		return 0
	}
	if hasAVX2FMA {
		return dotInt8AVX2(&a[0], &b[0], len(a))
	}
	return dotInt8Generic(a, b)
}

func scanFloat32Chunk(query, vecs []byte, vs, count int, out []float64) {
	if count == 0 || vs == 0 {
		return
	}
	if !hasAVX2FMA {
		scanFloat32ChunkGeneric(query, vecs, vs, count, out)
		return
	}
	n := vs / 4
	var tmp [4]float64
	i := 0
	for ; i+4 <= count; i += 4 {
		off := i * vs
		l2SquaredBatch4AVX2(&query[0], &vecs[off], &vecs[off+vs], &vecs[off+2*vs], &vecs[off+3*vs], n, &tmp)
		out[i], out[i+1], out[i+2], out[i+3] = tmp[0], tmp[1], tmp[2], tmp[3]
	}
	for ; i < count; i++ {
		out[i] = l2SquaredAVX2(&query[0], &vecs[i*vs], n)
	}
}

func scanInt8Chunk(query, vecs []byte, norms []int64, normQ int64, vs, count int, out []int64) {
	if count == 0 || vs == 0 {
		return
	}
	if !hasAVX2FMA {
		scanInt8ChunkGeneric(query, vecs, norms, normQ, vs, count, out)
		return
	}
	var tmp [4]int64
	i := 0
	for ; i+4 <= count; i += 4 {
		off := i * vs
		dotInt8Batch4AVX2(&query[0], &vecs[off], &vecs[off+vs], &vecs[off+2*vs], &vecs[off+3*vs], vs, &tmp)
		out[i] = normQ + norms[i] - 2*tmp[0]
		out[i+1] = normQ + norms[i+1] - 2*tmp[1]
		out[i+2] = normQ + norms[i+2] - 2*tmp[2]
		out[i+3] = normQ + norms[i+3] - 2*tmp[3]
	}
	for ; i < count; i++ {
		out[i] = normQ + norms[i] - 2*dotInt8AVX2(&query[0], &vecs[i*vs], vs)
	}
}
