//go:build arm64

package vector

import (
	"os"
	"runtime"
	"strings"
)

var hasASIMDDP = detectASIMDDP()

func detectASIMDDP() bool {
	switch runtime.GOOS {
	case "darwin":
		// All Apple Silicon arm64 chips support ARMv8.2-A DotProd (SDOT).
		return true
	case "linux":
		data, err := os.ReadFile("/proc/cpuinfo")
		if err != nil {
			return false
		}
		return strings.Contains(string(data), "asimddp")
	default:
		return false
	}
}

//go:noescape
func l2SquaredNEON(a, b *byte, n int) float64

//go:noescape
func l2SquaredInt8NEON(a, b *byte, n int) int64

//go:noescape
func l2SquaredInt8SDOT(a, b *byte, n int) int64

//go:noescape
func dotInt8NEON(a, b *byte, n int) int64

//go:noescape
func dotInt8SDOT(a, b *byte, n int) int64

//go:noescape
func scanFloat32ChunkNEON(query, vecs *byte, dim, count int, out *float64)

//go:noescape
func scanInt8Chunk128SDOT(query, vecs *byte, norms *int64, normQ int64, count int, out *int64)

//go:noescape
func scanInt8ChunkSDOT(query, vecs *byte, norms *int64, normQ int64, dim, count int, out *int64)

func l2Squared(a, b []byte) float64 {
	n := len(a) / 4
	if n == 0 {
		return 0
	}
	return l2SquaredNEON(&a[0], &b[0], n)
}

func l2SquaredInt8(a, b []byte) int64 {
	if len(a) == 0 {
		return 0
	}
	if hasASIMDDP {
		return l2SquaredInt8SDOT(&a[0], &b[0], len(a))
	}
	return l2SquaredInt8NEON(&a[0], &b[0], len(a))
}

func dotInt8(a, b []byte) int64 {
	if len(a) == 0 {
		return 0
	}
	if hasASIMDDP {
		return dotInt8SDOT(&a[0], &b[0], len(a))
	}
	return dotInt8NEON(&a[0], &b[0], len(a))
}

func scanFloat32Chunk(query, vecs []byte, vs, count int, out []float64) {
	if count == 0 || vs == 0 {
		return
	}
	scanFloat32ChunkNEON(&query[0], &vecs[0], vs/4, count, &out[0])
}

func scanInt8Chunk(query, vecs []byte, norms []int64, normQ int64, vs, count int, out []int64) {
	if count == 0 || vs == 0 {
		return
	}
	if hasASIMDDP {
		if vs == 128 {
			scanInt8Chunk128SDOT(&query[0], &vecs[0], &norms[0], normQ, count, &out[0])
			return
		}
		scanInt8ChunkSDOT(&query[0], &vecs[0], &norms[0], normQ, vs, count, &out[0])
		return
	}
	scanInt8ChunkGeneric(query, vecs, norms, normQ, vs, count, out)
}
