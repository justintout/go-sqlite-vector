package vector

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"strconv"
	"testing"

	"zombiezen.com/go/sqlite"
	"zombiezen.com/go/sqlite/sqlitex"
)

func randomFloat32s(rng *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = rng.Float32()*2 - 1
	}
	return v
}

func BenchmarkL2Distance(b *testing.B) {
	rng := rand.New(rand.NewSource(42))
	for _, dim := range []int{128, 384, 768, 1536} {
		a := Float32ToBlob(randomFloat32s(rng, dim))
		c := Float32ToBlob(randomFloat32s(rng, dim))
		b.Run("dim="+strconv.Itoa(dim), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			var sink float64
			for i := 0; i < b.N; i++ {
				sink = l2Squared(a, c)
			}
			_ = sink
		})
	}
}

func BenchmarkQuantize(b *testing.B) {
	rng := rand.New(rand.NewSource(42))
	for _, dim := range []int{128, 384, 768, 1536} {
		v := randomFloat32s(rng, dim)
		b.Run("dim="+strconv.Itoa(dim), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			var sink []byte
			for i := 0; i < b.N; i++ {
				sink = quantize(v, -1.0, 1.0)
			}
			_ = sink
		})
	}
}

func BenchmarkL2DistanceQuantized(b *testing.B) {
	rng := rand.New(rand.NewSource(42))
	for _, dim := range []int{128, 384, 768, 1536} {
		qa := quantize(randomFloat32s(rng, dim), -1.0, 1.0)
		qc := quantize(randomFloat32s(rng, dim), -1.0, 1.0)
		b.Run("dim="+strconv.Itoa(dim), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			var sink float64
			for i := 0; i < b.N; i++ {
				sink = l2SquaredQuantized(qa, qc, -1.0, 1.0)
			}
			_ = sink
		})
	}
}

func BenchmarkVectorEncode(b *testing.B) {
	rng := rand.New(rand.NewSource(42))
	for _, dim := range []int{128, 384, 768, 1536} {
		v := randomFloat32s(rng, dim)
		f64 := make([]float64, dim)
		for i, f := range v {
			f64[i] = float64(f)
		}
		jsonBytes, _ := json.Marshal(f64)
		jsonStr := string(jsonBytes)

		conn, err := sqlite.OpenConn(":memory:")
		if err != nil {
			b.Fatal(err)
		}
		if err := Register(conn, dim); err != nil {
			b.Fatal(err)
		}
		stmt := conn.Prep("SELECT vector_encode(?1)")

		b.Run("dim="+strconv.Itoa(dim), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				stmt.BindText(1, jsonStr)
				if _, err := stmt.Step(); err != nil {
					b.Fatal(err)
				}
				stmt.Reset()
			}
		})
		stmt.Finalize()
		conn.Close()
	}
}

func BenchmarkIndexSearch(b *testing.B) {
	cases := []struct {
		storage string
		n       int
		dim     int
		k       int
	}{
		{"float32", 10_000, 128, 10},
		{"int8", 10_000, 128, 10},
		{"float32", 10_000, 768, 10},
		{"int8", 10_000, 768, 10},
		{"float32", 100_000, 128, 100},
		{"int8", 100_000, 128, 100},
	}

	for _, tc := range cases {
		name := fmt.Sprintf("%s/n=%d/dim=%d/k=%d", tc.storage, tc.n, tc.dim, tc.k)
		b.Run(name, func(b *testing.B) {
			rng := rand.New(rand.NewSource(42))
			conn, err := sqlite.OpenConn(":memory:")
			if err != nil {
				b.Fatal(err)
			}
			defer conn.Close()
			if err := Register(conn, tc.dim, WithQuantRange(-1.0, 1.0)); err != nil {
				b.Fatal(err)
			}
			if err := sqlitex.ExecuteTransient(conn, fmt.Sprintf("CREATE VIRTUAL TABLE idx USING vector_index(%s)", tc.storage), nil); err != nil {
				b.Fatal(err)
			}
			if err := sqlitex.ExecuteTransient(conn, "BEGIN", nil); err != nil {
				b.Fatal(err)
			}
			ins := conn.Prep("INSERT INTO idx (rowid, embedding) VALUES (?1, ?2)")
			for i := range tc.n {
				ins.BindInt64(1, int64(i))
				ins.BindBytes(2, Float32ToBlob(randomFloat32s(rng, tc.dim)))
				if _, err := ins.Step(); err != nil {
					b.Fatal(err)
				}
				ins.Reset()
			}
			ins.Finalize()
			if err := sqlitex.ExecuteTransient(conn, "COMMIT", nil); err != nil {
				b.Fatal(err)
			}

			query := Float32ToBlob(randomFloat32s(rng, tc.dim))
			stmt := conn.Prep("SELECT rowid, distance FROM idx WHERE embedding MATCH ?1 AND k = ?2")
			defer stmt.Finalize()

			// Warm one search so cold load is not mixed into steady-state benchmark.
			stmt.BindBytes(1, query)
			stmt.BindInt64(2, int64(tc.k))
			for {
				row, err := stmt.Step()
				if err != nil {
					b.Fatal(err)
				}
				if !row {
					break
				}
			}
			stmt.Reset()

			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				stmt.BindBytes(1, query)
				stmt.BindInt64(2, int64(tc.k))
				for {
					row, err := stmt.Step()
					if err != nil {
						b.Fatal(err)
					}
					if !row {
						break
					}
				}
				stmt.Reset()
			}
		})
	}
}

func BenchmarkIndexInsertBatch(b *testing.B) {
	const batchN = 5000
	for _, storage := range []string{"float32", "int8"} {
		for _, dim := range []int{128, 768} {
			name := fmt.Sprintf("%s/dim=%d", storage, dim)
			b.Run(name, func(b *testing.B) {
				rng := rand.New(rand.NewSource(42))
				vecs := make([][]byte, batchN)
				for i := range vecs {
					vecs[i] = Float32ToBlob(randomFloat32s(rng, dim))
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					b.StopTimer()
					conn, err := sqlite.OpenConn(":memory:")
					if err != nil {
						b.Fatal(err)
					}
					if err := Register(conn, dim, WithQuantRange(-1.0, 1.0)); err != nil {
						b.Fatal(err)
					}
					if err := sqlitex.ExecuteTransient(conn, fmt.Sprintf("CREATE VIRTUAL TABLE idx USING vector_index(%s)", storage), nil); err != nil {
						b.Fatal(err)
					}
					ins := conn.Prep("INSERT INTO idx (rowid, embedding) VALUES (?1, ?2)")
					b.StartTimer()

					if err := sqlitex.ExecuteTransient(conn, "BEGIN", nil); err != nil {
						b.Fatal(err)
					}
					for j, v := range vecs {
						ins.BindInt64(1, int64(j))
						ins.BindBytes(2, v)
						if _, err := ins.Step(); err != nil {
							b.Fatal(err)
						}
						ins.Reset()
					}
					if err := sqlitex.ExecuteTransient(conn, "COMMIT", nil); err != nil {
						b.Fatal(err)
					}

					b.StopTimer()
					ins.Finalize()
					conn.Close()
				}
				b.ReportMetric(float64(batchN*b.N)/b.Elapsed().Seconds(), "rows/s")
			})
		}
	}
}

func BenchmarkIndexInsertSingle(b *testing.B) {
	const dim = 128
	for _, storage := range []string{"float32", "int8"} {
		b.Run(storage, func(b *testing.B) {
			rng := rand.New(rand.NewSource(42))
			conn, err := sqlite.OpenConn(":memory:")
			if err != nil {
				b.Fatal(err)
			}
			defer conn.Close()
			if err := Register(conn, dim, WithQuantRange(-1.0, 1.0)); err != nil {
				b.Fatal(err)
			}
			if err := sqlitex.ExecuteTransient(conn, fmt.Sprintf("CREATE VIRTUAL TABLE idx USING vector_index(%s)", storage), nil); err != nil {
				b.Fatal(err)
			}
			ins := conn.Prep("INSERT INTO idx (rowid, embedding) VALUES (?1, ?2)")
			defer ins.Finalize()
			vec := Float32ToBlob(randomFloat32s(rng, dim))

			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				ins.BindInt64(1, int64(i))
				ins.BindBytes(2, vec)
				if _, err := ins.Step(); err != nil {
					b.Fatal(err)
				}
				ins.Reset()
			}
		})
	}
}
