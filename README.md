# go-sqlite-vector

[![test](https://github.com/justintout/go-sqlite-vector/actions/workflows/test.yml/badge.svg)](https://github.com/justintout/go-sqlite-vector/actions/workflows/test.yml)

Pure Go vector search for SQLite. No CGo required.

The package registers SQL functions and virtual tables on a [zombiezen.com/go/sqlite](https://pkg.go.dev/zombiezen.com/go/sqlite) connection. Store embeddings as blobs, then find the k nearest neighbors with `ORDER BY vector_distance(...) LIMIT k` or with the `vector_index` virtual table.

```go
conn, _ := sqlite.OpenConn(":memory:")
defer conn.Close()

vector.Register(conn, 3)
```

```sql
CREATE TABLE documents (
    id INTEGER PRIMARY KEY,
    content TEXT,
    embedding BLOB
);

INSERT INTO documents (content, embedding)
VALUES ('hello world', vector_encode('[0.1, 0.2, 0.3]'));

-- k-nearest neighbor search
SELECT id, content
FROM documents
ORDER BY vector_distance(embedding, vector_encode('[0.15, 0.25, 0.35]'))
LIMIT 5;
```

## Install

```
go get github.com/justintout/go-sqlite-vector
```

Requires Go 1.23+. The only direct dependency is `zombiezen.com/go/sqlite`, which uses the pure Go `modernc.org/sqlite`.

## Registration

`vector.Register` fixes the vector dimension for a connection and registers every function and module below. SQLite keeps functions per connection, so call `Register` on each new connection. With `sqlitex.Pool`, call it from `PoolOptions.PrepareConn`. Calling `Register` again on the same connection replaces the earlier registration. `Register` returns an error if the dimension is less than 1.

## SQL Functions

NULL inputs produce NULL outputs. Errors abort the statement.

| Function | Signature | Description |
|---|---|---|
| `vector_encode` | `(json TEXT) -> BLOB` | Parse a JSON number array into a float32 blob |
| `vector_distance` | `(a BLOB, b BLOB) -> REAL` | Squared L2 distance between two float32 blobs |
| `vector_quantize` | `(vec BLOB) -> BLOB` | Float32 blob to scalar int8 quantized blob |
| `vector_distance_q` | `(a BLOB, b BLOB) -> REAL` | Squared L2 distance between two quantized blobs |
| `vector_embed` | `(text TEXT) -> BLOB` | Embed text into a float32 blob using a configured `Embedder` |
| `vector_chunk` | `(text TEXT) -> (value TEXT, chunk_index INTEGER)` | Table-valued: split text into chunk rows using a configured `Chunker` |

The distance functions return squared L2 distance. It skips the square root and orders neighbors the same way as Euclidean distance.

Every blob must match the registered dimension. `vector_distance` rejects quantized blobs, and `vector_distance_q` rejects float32 blobs.

## Go API

```go
// Register all SQL functions and modules for the given dimension.
func Register(conn *sqlite.Conn, dim int, opts ...Option) error

// Enable int8 quantization with a global min/max range.
func WithQuantRange(min, max float32) Option

// Enable the vector_embed SQL function with a custom embedder.
func WithEmbedder(e Embedder) Option

// Enable the vector_chunk table-valued function with a custom chunker.
func WithChunker(c Chunker) Option

// Embedder produces vector embeddings from text.
type Embedder interface {
    Embed(text string) ([]float32, error)
}

// Chunker splits text into chunks for embedding.
type Chunker interface {
    Chunk(text string) ([]string, error)
}

// Convert between []float32 and little-endian blobs for parameter binding.
func Float32ToBlob(v []float32) []byte
func BlobToFloat32(b []byte) ([]float32, error)
```

### Parameter binding

Use `Float32ToBlob` to bind embeddings as query parameters instead of going through JSON:

```go
emb := vector.Float32ToBlob(queryVector)
var ids []int64
err := sqlitex.ExecuteTransient(conn,
    "SELECT id FROM documents ORDER BY vector_distance(embedding, ?1) LIMIT 10",
    &sqlitex.ExecOptions{
        Args: []any{emb},
        ResultFunc: func(stmt *sqlite.Stmt) error {
            ids = append(ids, stmt.ColumnInt64(0))
            return nil
        },
    },
)
```

### Blob formats

A float32 blob is `dim` little-endian IEEE 754 float32 values with no header, `dim * 4` bytes in total.

A quantized blob is the header bytes `0x00 0x01` followed by `dim` signed int8 values, `2 + dim` bytes in total.

## Quantization

Scalar int8 quantization reduces storage from `dim * 4` bytes to `2 + dim` bytes per vector. Pass `WithQuantRange` to `Register` to enable it:

```go
vector.Register(conn, 768, vector.WithQuantRange(-1.0, 1.0))
```

```sql
INSERT INTO docs (embedding_q)
VALUES (vector_quantize(vector_encode('[0.1, 0.2, ...]')));

SELECT id FROM docs
ORDER BY vector_distance_q(embedding_q, vector_quantize(vector_encode('[0.15, ...]')))
LIMIT 10;
```

Quantization maps the range `[min, max]` linearly onto `[-128, 127]`:

```
quantize(v)   = clamp(round((v - min) / (max - min) * 255 - 128), -128, 127)
dequantize(q) = (q + 128) / 255 * (max - min) + min
```

Values outside the range are clamped without an error. Pick a range that covers your embedding model's output. `vector_distance_q` returns the squared L2 distance between the dequantized vectors. Calling `vector_quantize` or `vector_distance_q` without a configured range returns a SQL error.

## Vector Index

The `vector_index` virtual table searches large tables faster than `ORDER BY vector_distance(...)`. It stores vectors in chunks of about 1 MiB and scans them in Go across `GOMAXPROCS` goroutines. The scalar functions instead run once per row.

```sql
CREATE VIRTUAL TABLE docs_vec USING vector_index();     -- float32
CREATE VIRTUAL TABLE docs_q USING vector_index(int8);   -- quantized, requires WithQuantRange

INSERT INTO docs_vec (rowid, embedding) VALUES (1, vector_encode('[0.1, 0.2, 0.3]'));

-- k nearest neighbors
SELECT rowid, distance
FROM docs_vec
WHERE embedding MATCH vector_encode('[0.15, 0.25, 0.35]') AND k = 5;

-- LIMIT also works when the query reads only docs_vec
SELECT rowid, distance
FROM docs_vec
WHERE embedding MATCH vector_encode('[0.15, 0.25, 0.35]')
ORDER BY distance
LIMIT 5;

-- joins need k, because SQLite does not pass LIMIT through a join
SELECT d.content, v.distance
FROM docs_vec v
JOIN documents d ON d.id = v.rowid
WHERE v.embedding MATCH vector_encode('[0.15, 0.25, 0.35]') AND v.k = 5
ORDER BY v.distance;
```

The table has an `embedding` column and the hidden columns `distance` and `k`. Write and match `embedding` as a float32 blob. SQLite assigns a rowid when an insert omits one. `UPDATE` and `DELETE` work as on a normal table.

A search returns rows by ascending distance, with rowid breaking ties. A search needs either `k` or `LIMIT`; without one it returns an error. Aggregates and `GROUP BY` also block `LIMIT` from reaching the table, so use `k` there too. With `LIMIT n OFFSET m`, the table finds the `n + m` nearest rows and SQLite skips the first `m`.

int8 tables quantize vectors on write and on search with the `WithQuantRange` range. They return `vector_distance_q` distances, and reading `embedding` returns a quantized blob.

### Chunk size

By default each chunk holds about 1 MiB of vector data: 2048 float32 vectors at 128 dimensions, 170 at 1536. `chunk_size=N` sets the number of vectors per chunk when the table is created. Arguments may appear in any order.

```sql
CREATE VIRTUAL TABLE docs_vec USING vector_index(float32, chunk_size=512);
```

Larger chunks mean fewer SQLite rows to read per search, but writes into a chunk slow down as the chunk grows. Measured on Apple M3 Max at 128, 768, and 1536 dimensions:

| Vector data per chunk | Insert, vs 1 MiB | Search p50, vs 1 MiB |
|---|---|---|
| 64 KiB | up to 6 µs per row faster; 10 µs slower for float32 at 768 dimensions | 14-133% slower |
| 256 KiB | up to 5 µs per row faster | 10-46% slower for float32; int8 within 10% |
| 1 MiB (default) | | |
| 4 MiB | 4.5-16x slower | at most 4% faster |

The chunk size cannot change after creation. To change it, copy the rows into a new table.

### Storage

The table keeps its data in ordinary shadow tables (`docs_vec_info`, `docs_vec_chunks`, `docs_vec_data`, `docs_vec_rowids`), so writes follow SQLite transactions. `ALTER TABLE ... RENAME` and `DROP TABLE` rename and drop the shadow tables. Connecting to an existing table with a different dimension or quantization range than it was created with returns an error.

## Embedding

The optional `vector_embed` function converts text to an embedding inside SQL. Provide an `Embedder` implementation with `WithEmbedder`:

```go
type myEmbedder struct{}

func (m *myEmbedder) Embed(text string) ([]float32, error) {
    // Call your embedding API (OpenAI, Ollama, etc.)
    return callEmbeddingAPI(text)
}

vector.Register(conn, 768, vector.WithEmbedder(&myEmbedder{}))
```

```sql
SELECT id, content
FROM documents
ORDER BY vector_distance(embedding, (SELECT vector_embed('search query')))
LIMIT 5;
```

`vector_embed` is not deterministic, so SQLite calls `Embed` again for every row it evaluates, even with a constant argument. Wrap a query embedding in a scalar subquery, as above, to call `Embed` once per query. Without the subquery, the search above calls the embedding API once per row in `documents`.

`Embed` runs inside the SQLite step and blocks the query until it returns. Interrupting the connection with `Conn.SetInterrupt` does not stop a running `Embed` call. Bound request time inside your `Embedder`, for example with an HTTP client timeout.

`vector_embed` returns a SQL error when no embedder is configured, when `Embed` returns an error, or when the embedding has the wrong dimension.

## Chunking

The optional `vector_chunk` table-valued function splits text into rows for per-chunk embedding. Provide a `Chunker` implementation with `WithChunker`:

```go
type myChunker struct{}

func (m *myChunker) Chunk(text string) ([]string, error) {
    // Split text by paragraph, token count, etc.
    return splitByTokens(text, 512), nil
}

vector.Register(conn, 768,
    vector.WithEmbedder(&myEmbedder{}),
    vector.WithChunker(&myChunker{}),
)
```

```sql
-- Chunk a document and embed each chunk in one query
INSERT INTO doc_chunks (doc_id, chunk_idx, chunk_text, embedding)
SELECT :doc_id, chunk_index, value, vector_embed(value)
FROM vector_chunk(:text);
```

Each row from `vector_chunk` has a `value` (the chunk text) and a `chunk_index` (0-based position). NULL text produces no rows. Calling `vector_chunk` without a configured chunker returns a SQL error.

## Design

Every search is an exact brute-force scan over all rows, through the scalar functions or `vector_index`. There is no approximate index such as HNSW. This suits SQLite-scale datasets of thousands to low millions of vectors. For larger datasets, or for latency far below the numbers in [SIFT1M](#sift1m), use a dedicated approximate nearest neighbor library.

All vector math uses `encoding/binary` and `math` from the standard library. The code is a single package, `vector`, at the module root.

## Benchmarks

```
go test -bench=. -benchmem ./...
```

Results on Apple M3 Max. Distance benchmarks operate on encoded blobs, as the SQL functions do:

```
BenchmarkL2Distance/dim=384            4908330     241.5 ns/op     0 B/op    0 allocs/op
BenchmarkL2Distance/dim=768            2496775     483.3 ns/op     0 B/op    0 allocs/op
BenchmarkL2Distance/dim=1536           1246688     965.9 ns/op     0 B/op    0 allocs/op
BenchmarkQuantize/dim=384              2521759     477.5 ns/op   416 B/op    1 allocs/op
BenchmarkQuantize/dim=768              1269049     944.5 ns/op   896 B/op    1 allocs/op
BenchmarkQuantize/dim=1536              630952    1889   ns/op  1792 B/op    1 allocs/op
BenchmarkL2DistanceQuantized/dim=384  11420806     104.5 ns/op     0 B/op    0 allocs/op
BenchmarkL2DistanceQuantized/dim=768   5961984     201.5 ns/op     0 B/op    0 allocs/op
BenchmarkL2DistanceQuantized/dim=1536  3041773     398.2 ns/op     0 B/op    0 allocs/op
```

### SIFT1M

[SIFT1M](http://corpus-texmex.irisa.fr/) is a standard nearest-neighbor benchmark: 1,000,000 base vectors and 10,000 query vectors, 128 dimensions, L2 distance, with published ground-truth neighbors. The first 100 queries run with k=100 against an on-disk database with default SQLite settings. Every implementation searches on one thread except `vector_index`, which uses all 14 cores of the test machine.

```
curl -O ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
mkdir -p .tmp && tar xzf sift.tar.gz -C .tmp
go test -tags sift -run TestSIFT1M -timeout 0 -v -sift.dir .tmp/sift
uv run bench/sift_compare.py .tmp/sift 100
```

Results on Apple M3 Max, macOS 15.7, Go 1.24.12. Build time is the time to insert all vectors. HNSW builds use all cores.

| Implementation | Search | Build | p50 | QPS | Recall@10 | Recall@100 |
|---|---|---|---|---|---|---|
| go-sqlite-vector `vector_distance` | exact scan | 2.6s | 385 ms | 2.6 | 0.999 | 1.000 |
| go-sqlite-vector `vector_distance_q` (int8) | quantized scan | +3.3s | 347 ms | 2.9 | 0.983 | 0.988 |
| go-sqlite-vector `vector_index` | exact chunk scan | 13.6s | 145 ms | 6.7 | 0.999 | 1.000 |
| go-sqlite-vector `vector_index(int8)` | quantized chunk scan | 13.6s | 39 ms | 25.0 | 0.983 | 0.988 |
| sqlite-vec 0.1.9 `vec_distance_l2` | exact scan | 1.4s | 306 ms | 3.3 | 0.999 | 1.000 |
| sqlite-vec 0.1.9 `vec0` | exact scan | 4.4s | 143 ms | 6.9 | 0.999 | 1.000 |
| FAISS 1.15 `IndexFlatL2` | exact, in memory | 0.0s | 7.9 ms | 125 | 0.999 | 1.000 |
| FAISS 1.15 HNSW M=16 ef=512 | approximate | 28.7s | 0.91 ms | 1,121 | 0.999 | 0.999 |
| hnswlib 0.8 M=16 ef=512 | approximate | 46.8s | 1.22 ms | 852 | 0.999 | 0.998 |

Exact recall@10 is 0.999 rather than 1.000 because the ground truth contains tied distances. The int8 rows store 130 bytes per vector instead of 512.

### Memory-mapped I/O

Scans read the whole table through SQLite's pager. Memory-mapping the database file avoids a `pread` system call per page, which speeds up scans of large tables. Set the size to at least the database file size:

```sql
PRAGMA mmap_size = 4294967296; -- 4 GiB
```

With this setting, SIFT1M p50 latency drops to 248 ms for `vector_distance`, 287 ms for `vector_distance_q`, 64 ms for `vector_index`, and 17 ms for `vector_index(int8)`. The comparison table above uses default settings for every SQLite implementation.

## License

BSD-3-Clause
