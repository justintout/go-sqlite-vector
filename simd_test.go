package vector

import (
	"math"
	"strconv"
	"testing"
)

func TestSIMDKernelsMatchGeneric(t *testing.T) {
	dims := []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 384, 768, 1536, 4113}

	for _, dim := range dims {
		t.Run("dim="+strconv.Itoa(dim), func(t *testing.T) {
			fa := make([]float32, dim)
			fb := make([]float32, dim)
			qa := make([]byte, dim)
			qb := make([]byte, dim)

			for i := range dim {
				fa[i] = float32((i*37)%251-125) * 0.125
				fb[i] = float32((i*53+7)%251-125) * 0.125
				qa[i] = byte(int8((i*37)%256 - 128))
				qb[i] = byte(int8((i*53+7)%256 - 128))
			}

			ba := Float32ToBlob(fa)
			bb := Float32ToBlob(fb)

			gotF := l2Squared(ba, bb)
			wantF := l2SquaredGeneric(ba, bb)
			if diff := math.Abs(gotF - wantF); diff > 1e-12*max(1, wantF) {
				t.Fatalf("l2Squared(dim=%d) = %.17g, want %.17g (diff %.3g)", dim, gotF, wantF, diff)
			}

			if got, want := l2SquaredInt8(qa, qb), l2SquaredInt8Generic(qa, qb); got != want {
				t.Fatalf("l2SquaredInt8(dim=%d) = %d, want %d", dim, got, want)
			}

			if got, want := dotInt8(qa, qb), dotInt8Generic(qa, qb); got != want {
				t.Fatalf("dotInt8(dim=%d) = %d, want %d", dim, got, want)
			}

			fromDot := dotInt8(qa, qa) + dotInt8(qb, qb) - 2*dotInt8(qa, qb)
			if direct := l2SquaredInt8Generic(qa, qb); fromDot != direct {
				t.Fatalf("L2-from-dot(dim=%d) = %d, want %d", dim, fromDot, direct)
			}
		})
	}

	t.Run("extreme values and overflow safety", func(t *testing.T) {
		const n = 10000
		maxNeg := make([]byte, n)
		maxPos := make([]byte, n)
		for i := range n {
			maxNeg[i] = byte(0x80) // -128
			maxPos[i] = byte(0x7f) // +127
		}
		if got, want := l2SquaredInt8(maxNeg, maxPos), int64(255)*255*n; got != want {
			t.Fatalf("l2SquaredInt8 extreme = %d, want %d", got, want)
		}
		if got, want := dotInt8(maxNeg, maxNeg), int64(128)*128*n; got != want {
			t.Fatalf("dotInt8(-128,-128) = %d, want %d", got, want)
		}
		if got, want := dotInt8(maxNeg, maxPos), int64(-128)*127*n; got != want {
			t.Fatalf("dotInt8(-128,127) = %d, want %d", got, want)
		}

		// Large float32 values that would overflow float32 accumulation (1e20^2 = 1e40 > MaxFloat32).
		bigA := Float32ToBlob([]float32{1e20, -1e20, 1e20, -1e20, 1e20, -1e20, 1e20, -1e20, 1e20})
		bigB := Float32ToBlob([]float32{-1e20, 1e20, -1e20, 1e20, -1e20, 1e20, -1e20, 1e20, -1e20})
		gotBig := l2Squared(bigA, bigB)
		wantBig := l2SquaredGeneric(bigA, bigB)
		if math.IsInf(gotBig, 0) || math.IsNaN(gotBig) || math.Abs(gotBig-wantBig) > 1e-12*wantBig {
			t.Fatalf("l2Squared big = %g, want %g", gotBig, wantBig)
		}
	})
}

func TestSIMDChunkScanners(t *testing.T) {
	for _, dim := range []int{1, 3, 4, 7, 8, 15, 16, 17, 127, 128, 129, 384, 768, 4113} {
		for _, count := range []int{0, 1, 2, 3, 4, 5, 7, 8, 11} {
			qf := make([]float32, dim)
			qi := make([]byte, dim)
			for j := range dim {
				qf[j] = float32((j*31)%199-99) * 0.25
				qi[j] = byte(int8((j*31)%256 - 128))
			}
			qBlob := Float32ToBlob(qf)
			normQ := dotInt8(qi, qi)

			fVecs := make([]byte, count*dim*4)
			iVecs := make([]byte, count*dim)
			norms := make([]int64, count)
			for i := range count {
				vf := make([]float32, dim)
				for j := range dim {
					vf[j] = float32(((i+1)*17+j*43)%199-99) * 0.25
					iVecs[i*dim+j] = byte(int8(((i+1)*29 + j*59) % 256 - 128))
				}
				copy(fVecs[i*dim*4:], Float32ToBlob(vf))
				v := iVecs[i*dim : (i+1)*dim]
				norms[i] = dotInt8(v, v)
			}

			gotF := make([]float64, count)
			scanFloat32Chunk(qBlob, fVecs, dim*4, count, gotF)
			for i := range count {
				want := l2SquaredGeneric(qBlob, fVecs[i*dim*4:(i+1)*dim*4])
				if diff := math.Abs(gotF[i] - want); diff > 1e-12*max(1, want) {
					t.Fatalf("scanFloat32Chunk(dim=%d,count=%d)[%d] = %.17g, want %.17g", dim, count, i, gotF[i], want)
				}
			}

			gotI := make([]int64, count)
			scanInt8Chunk(qi, iVecs, norms, normQ, dim, count, gotI)
			for i := range count {
				want := l2SquaredInt8Generic(qi, iVecs[i*dim:(i+1)*dim])
				if gotI[i] != want {
					t.Fatalf("scanInt8Chunk(dim=%d,count=%d)[%d] = %d, want %d", dim, count, i, gotI[i], want)
				}
			}
		}
	}
}
