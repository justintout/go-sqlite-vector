// Package vector implements vector search for SQLite via scalar functions
// and virtual tables registered with zombiezen.com/go/sqlite. It is
// implemented in pure Go and requires no CGo.
package vector

import (
	"encoding/binary"
	"fmt"
	"math"
	"strconv"
	"unsafe"

	"zombiezen.com/go/sqlite"
)

// Embedder produces vector embeddings from text.
type Embedder interface {
	Embed(text string) ([]float32, error)
}

// Chunker splits text into chunks for embedding.
type Chunker interface {
	Chunk(text string) ([]string, error)
}

type config struct {
	dim          int
	quantMin     float32
	quantMax     float32
	quantEnabled bool
	quantScale2  float64 // ((quantMax - quantMin) / 255)^2
	quantInvStep float64 // 255 / (quantMax - quantMin)
	embedder     Embedder
	chunker      Chunker
}

// Option configures vector function registration.
type Option func(*config)

// WithChunker enables the vector_chunk table-valued function using the given Chunker.
func WithChunker(c Chunker) Option {
	return func(cfg *config) {
		cfg.chunker = c
	}
}

// WithEmbedder enables the vector_embed SQL function using the given Embedder.
func WithEmbedder(e Embedder) Option {
	return func(c *config) {
		c.embedder = e
	}
}

// WithQuantRange enables quantization and sets the global min/max range
// for scalar int8 mapping.
func WithQuantRange(min, max float32) Option {
	return func(c *config) {
		c.quantMin = min
		c.quantMax = max
		c.quantEnabled = true
	}
}

// Register registers all SQL functions and virtual table modules on the given
// connection for vectors of dimension dim. Returns an error if dim < 1.
func Register(conn *sqlite.Conn, dim int, opts ...Option) error {
	if dim < 1 {
		return fmt.Errorf("vector: dimension must be >= 1, got %d", dim)
	}
	cfg := &config{dim: dim}
	for _, o := range opts {
		o(cfg)
	}
	if cfg.quantEnabled {
		r := float64(cfg.quantMax) - float64(cfg.quantMin)
		s := r / 255
		cfg.quantScale2 = s * s
		cfg.quantInvStep = 255 / r
	}

	floatBytes := cfg.dim * 4
	quantBytes := 2 + cfg.dim

	if err := conn.CreateFunction("vector_encode", &sqlite.FunctionImpl{
		NArgs:         1,
		Deterministic: true,
		Scalar: func(ctx sqlite.Context, args []sqlite.Value) (sqlite.Value, error) {
			if args[0].Type() == sqlite.TypeNull {
				return sqlite.Value{}, nil
			}
			blob, err := encodeJSONVector(args[0].Text(), cfg.dim)
			if err != nil {
				return sqlite.Value{}, err
			}
			return sqlite.BlobValue(blob), nil
		},
	}); err != nil {
		return err
	}

	if err := conn.CreateFunction("vector_distance", &sqlite.FunctionImpl{
		NArgs:         2,
		Deterministic: true,
		Scalar: func(ctx sqlite.Context, args []sqlite.Value) (sqlite.Value, error) {
			if args[0].Type() == sqlite.TypeNull || args[1].Type() == sqlite.TypeNull {
				return sqlite.Value{}, nil
			}
			blobA := args[0].Blob()
			blobB := args[1].Blob()
			if len(blobA) != floatBytes {
				if len(blobA) == quantBytes && isQuantizedBlob(blobA) {
					return sqlite.Value{}, fmt.Errorf("vector_distance: input is quantized, use vector_distance_q")
				}
				return sqlite.Value{}, fmt.Errorf("vector_distance: expected %d bytes (dim=%d), got %d", floatBytes, cfg.dim, len(blobA))
			}
			if len(blobB) != floatBytes {
				if len(blobB) == quantBytes && isQuantizedBlob(blobB) {
					return sqlite.Value{}, fmt.Errorf("vector_distance: input is quantized, use vector_distance_q")
				}
				return sqlite.Value{}, fmt.Errorf("vector_distance: expected %d bytes (dim=%d), got %d", floatBytes, cfg.dim, len(blobB))
			}
			return sqlite.FloatValue(l2Squared(blobA, blobB)), nil
		},
	}); err != nil {
		return err
	}

	if err := conn.CreateFunction("vector_quantize", &sqlite.FunctionImpl{
		NArgs:         1,
		Deterministic: true,
		Scalar: func(ctx sqlite.Context, args []sqlite.Value) (sqlite.Value, error) {
			if args[0].Type() == sqlite.TypeNull {
				return sqlite.Value{}, nil
			}
			if !cfg.quantEnabled {
				return sqlite.Value{}, fmt.Errorf("vector_quantize: quantization not configured, call Register with WithQuantRange")
			}
			blob := args[0].Blob()
			if len(blob) != floatBytes {
				return sqlite.Value{}, fmt.Errorf("vector_quantize: expected %d bytes (dim=%d), got %d", floatBytes, cfg.dim, len(blob))
			}
			out := make([]byte, quantBytes)
			out[0] = 0x00
			out[1] = 0x01
			quantizeBlobInto(out[2:], blob, float64(cfg.quantMin), cfg.quantInvStep)
			return sqlite.BlobValue(out), nil
		},
	}); err != nil {
		return err
	}

	if err := conn.CreateFunction("vector_distance_q", &sqlite.FunctionImpl{
		NArgs:         2,
		Deterministic: true,
		Scalar: func(ctx sqlite.Context, args []sqlite.Value) (sqlite.Value, error) {
			if args[0].Type() == sqlite.TypeNull || args[1].Type() == sqlite.TypeNull {
				return sqlite.Value{}, nil
			}
			if !cfg.quantEnabled {
				return sqlite.Value{}, fmt.Errorf("vector_distance_q: quantization not configured, call Register with WithQuantRange")
			}
			blobA := args[0].Blob()
			blobB := args[1].Blob()
			if !isQuantizedBlob(blobA) {
				return sqlite.Value{}, fmt.Errorf("vector_distance_q: input a is not quantized (missing magic bytes)")
			}
			if !isQuantizedBlob(blobB) {
				return sqlite.Value{}, fmt.Errorf("vector_distance_q: input b is not quantized (missing magic bytes)")
			}
			if len(blobA) != quantBytes {
				return sqlite.Value{}, fmt.Errorf("vector_distance_q: expected %d bytes (dim=%d), got %d", quantBytes, cfg.dim, len(blobA))
			}
			if len(blobB) != quantBytes {
				return sqlite.Value{}, fmt.Errorf("vector_distance_q: expected %d bytes (dim=%d), got %d", quantBytes, cfg.dim, len(blobB))
			}
			return sqlite.FloatValue(float64(l2SquaredInt8(blobA[2:], blobB[2:])) * cfg.quantScale2), nil
		},
	}); err != nil {
		return err
	}

	if err := conn.CreateFunction("vector_embed", &sqlite.FunctionImpl{
		NArgs:         1,
		Deterministic: false,
		Scalar: func(ctx sqlite.Context, args []sqlite.Value) (sqlite.Value, error) {
			if args[0].Type() == sqlite.TypeNull {
				return sqlite.Value{}, nil
			}
			if cfg.embedder == nil {
				return sqlite.Value{}, fmt.Errorf("vector_embed: no embedder configured, call Register with WithEmbedder")
			}
			floats, err := cfg.embedder.Embed(args[0].Text())
			if err != nil {
				return sqlite.Value{}, fmt.Errorf("vector_embed: %w", err)
			}
			if len(floats) != cfg.dim {
				return sqlite.Value{}, fmt.Errorf("vector_embed: embedder returned dimension %d, expected %d", len(floats), cfg.dim)
			}
			return sqlite.BlobValue(Float32ToBlob(floats)), nil
		},
	}); err != nil {
		return err
	}

	if err := conn.SetModule("vector_index", &sqlite.Module{
		Create:  indexConnect(cfg, true),
		Connect: indexConnect(cfg, false),
	}); err != nil {
		return err
	}

	if err := conn.SetModule("vector_chunk", &sqlite.Module{
		Connect: func(c *sqlite.Conn, opts *sqlite.VTableConnectOptions) (sqlite.VTable, *sqlite.VTableConfig, error) {
			return &chunkVTable{chunker: cfg.chunker}, &sqlite.VTableConfig{
				Declaration: "CREATE TABLE x(value TEXT, chunk_index INTEGER, text TEXT HIDDEN)",
			}, nil
		},
	}); err != nil {
		return err
	}

	return nil
}

var isLittleEndian = func() bool {
	var x uint16 = 1
	return *(*byte)(unsafe.Pointer(&x)) == 1
}()

// Float32ToBlob converts a []float32 to a little-endian byte slice suitable
// for storage as a SQLite blob.
func Float32ToBlob(v []float32) []byte {
	b := make([]byte, len(v)*4)
	if len(v) == 0 {
		return b
	}
	if isLittleEndian {
		copy(b, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(b)))
		return b
	}
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(f))
	}
	return b
}

// BlobToFloat32 converts a little-endian byte slice back to []float32.
// Returns an error if len(b) is not a multiple of 4.
func BlobToFloat32(b []byte) ([]float32, error) {
	if len(b)%4 != 0 {
		return nil, fmt.Errorf("blob length %d is not a multiple of 4", len(b))
	}
	v := make([]float32, len(b)/4)
	if len(v) == 0 {
		return v, nil
	}
	if isLittleEndian {
		copy(unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(b)), b)
		return v, nil
	}
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return v, nil
}

// encodeJSONVector parses a JSON array of numbers directly into a float32 blob.
func encodeJSONVector(s string, dim int) ([]byte, error) {
	i := skipJSONSpace(s, 0)
	if i >= len(s) || s[i] != '[' {
		return nil, fmt.Errorf("vector_encode: invalid JSON: expected '['")
	}
	i = skipJSONSpace(s, i+1)
	if i < len(s) && s[i] == ']' {
		if skipJSONSpace(s, i+1) != len(s) {
			return nil, fmt.Errorf("vector_encode: invalid JSON: trailing characters")
		}
		return nil, fmt.Errorf("vector_encode: expected dimension %d, got 0", dim)
	}

	out := make([]byte, dim*4)
	count := 0
	for {
		start := i
		if i < len(s) && s[i] == '-' {
			i++
		}
		if i >= len(s) || s[i] < '0' || s[i] > '9' {
			return nil, fmt.Errorf("vector_encode: invalid JSON: expected number at position %d", start)
		}
		if s[i] == '0' {
			i++
		} else {
			for i < len(s) && s[i] >= '0' && s[i] <= '9' {
				i++
			}
		}
		if i < len(s) && s[i] == '.' {
			i++
			fracStart := i
			for i < len(s) && s[i] >= '0' && s[i] <= '9' {
				i++
			}
			if i == fracStart {
				return nil, fmt.Errorf("vector_encode: invalid JSON: malformed fraction at position %d", start)
			}
		}
		if i < len(s) && (s[i] == 'e' || s[i] == 'E') {
			i++
			if i < len(s) && (s[i] == '+' || s[i] == '-') {
				i++
			}
			expStart := i
			for i < len(s) && s[i] >= '0' && s[i] <= '9' {
				i++
			}
			if i == expStart {
				return nil, fmt.Errorf("vector_encode: invalid JSON: malformed exponent at position %d", start)
			}
		}

		f, err := strconv.ParseFloat(s[start:i], 32)
		if err != nil {
			return nil, fmt.Errorf("vector_encode: invalid JSON: %v", err)
		}
		if count < dim {
			binary.LittleEndian.PutUint32(out[count*4:], math.Float32bits(float32(f)))
		}
		count++

		i = skipJSONSpace(s, i)
		if i >= len(s) {
			return nil, fmt.Errorf("vector_encode: invalid JSON: unexpected end of input")
		}
		if s[i] == ']' {
			i = skipJSONSpace(s, i+1)
			if i != len(s) {
				return nil, fmt.Errorf("vector_encode: invalid JSON: trailing characters")
			}
			if count != dim {
				return nil, fmt.Errorf("vector_encode: expected dimension %d, got %d", dim, count)
			}
			return out, nil
		}
		if s[i] != ',' {
			return nil, fmt.Errorf("vector_encode: invalid JSON: expected ',' or ']' at position %d", i)
		}
		i = skipJSONSpace(s, i+1)
	}
}

func skipJSONSpace(s string, i int) int {
	for i < len(s) && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') {
		i++
	}
	return i
}

// l2SquaredQuantized computes the squared L2 distance between the dequantized
// forms of two quantized blobs of equal length without dequantizing.
func l2SquaredQuantized(a, b []byte, min, max float32) float64 {
	scale := (float64(max) - float64(min)) / 255
	return float64(l2SquaredInt8(a[2:], b[2:])) * (scale * scale)
}

func isQuantizedBlob(b []byte) bool {
	return len(b) >= 2 && b[0] == 0x00 && b[1] == 0x01
}

func quantize(v []float32, min, max float32) []byte {
	b := make([]byte, 2+len(v))
	b[0] = 0x00
	b[1] = 0x01
	invStep := 255.0 / (float64(max) - float64(min))
	minF := float64(min)
	for i, f := range v {
		q := math.Round((float64(f)-minF)*invStep) - 128
		if q < -128 {
			q = -128
		} else if q > 127 {
			q = 127
		}
		b[2+i] = byte(int8(q))
	}
	return b
}

// quantizeBlobInto quantizes a float32 blob directly into dst (length dim)
// without an intermediate []float32 allocation.
func quantizeBlobInto(dst, blob []byte, minF, invStep float64) {
	dst = dst[:len(blob)/4]
	for i := range dst {
		f := math.Float32frombits(binary.LittleEndian.Uint32(blob[i*4:]))
		q := math.Round((float64(f)-minF)*invStep) - 128
		if q < -128 {
			q = -128
		} else if q > 127 {
			q = 127
		}
		dst[i] = byte(int8(q))
	}
}

const chunkColValue = 0
const chunkColIndex = 1
const chunkColText = 2

type chunkVTable struct {
	chunker Chunker
}

func (vt *chunkVTable) BestIndex(inputs *sqlite.IndexInputs) (*sqlite.IndexOutputs, error) {
	outputs := &sqlite.IndexOutputs{
		EstimatedCost: 1e12,
		EstimatedRows: 1e6,
	}
	for i, c := range inputs.Constraints {
		if c.Column == chunkColText && c.Op == sqlite.IndexConstraintEq && c.Usable {
			usage := make([]sqlite.IndexConstraintUsage, len(inputs.Constraints))
			usage[i] = sqlite.IndexConstraintUsage{
				ArgvIndex: 1,
				Omit:      true,
			}
			outputs.ConstraintUsage = usage
			outputs.EstimatedCost = 1
			outputs.EstimatedRows = 10
			outputs.ID = sqlite.IndexID{Num: 1}
			break
		}
	}
	return outputs, nil
}

func (vt *chunkVTable) Open() (sqlite.VTableCursor, error) {
	return &chunkCursor{vtab: vt}, nil
}

func (vt *chunkVTable) Disconnect() error { return nil }
func (vt *chunkVTable) Destroy() error    { return nil }

type chunkCursor struct {
	vtab   *chunkVTable
	chunks []string
	pos    int
}

func (cur *chunkCursor) Filter(id sqlite.IndexID, argv []sqlite.Value) error {
	if cur.vtab.chunker == nil {
		return fmt.Errorf("vector_chunk: no chunker configured, call Register with WithChunker")
	}
	cur.chunks = nil
	cur.pos = 0
	if len(argv) == 0 || argv[0].Type() == sqlite.TypeNull {
		return nil
	}
	chunks, err := cur.vtab.chunker.Chunk(argv[0].Text())
	if err != nil {
		return fmt.Errorf("vector_chunk: %w", err)
	}
	cur.chunks = chunks
	return nil
}

func (cur *chunkCursor) Next() error {
	cur.pos++
	return nil
}

func (cur *chunkCursor) Column(i int, noChange bool) (sqlite.Value, error) {
	switch i {
	case chunkColValue:
		return sqlite.TextValue(cur.chunks[cur.pos]), nil
	case chunkColIndex:
		return sqlite.IntegerValue(int64(cur.pos)), nil
	default:
		return sqlite.Value{}, nil
	}
}

func (cur *chunkCursor) RowID() (int64, error) {
	return int64(cur.pos), nil
}

func (cur *chunkCursor) EOF() bool {
	return cur.pos >= len(cur.chunks)
}

func (cur *chunkCursor) Close() error {
	return nil
}
