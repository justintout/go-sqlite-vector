//go:build arm64

package vector

import "testing"

func TestARM64FallbackKernels(t *testing.T) {
	for _, dim := range []int{1, 7, 15, 16, 17, 31, 32, 128, 4113} {
		a := make([]byte, dim)
		b := make([]byte, dim)
		for i := range dim {
			a[i] = byte(int8((i*37)%256 - 128))
			b[i] = byte(int8((i*53+7)%256 - 128))
		}
		if got, want := l2SquaredInt8NEON(&a[0], &b[0], dim), l2SquaredInt8Generic(a, b); got != want {
			t.Fatalf("l2SquaredInt8NEON(dim=%d) = %d, want %d", dim, got, want)
		}
		if got, want := dotInt8NEON(&a[0], &b[0], dim), dotInt8Generic(a, b); got != want {
			t.Fatalf("dotInt8NEON(dim=%d) = %d, want %d", dim, got, want)
		}
	}
}
