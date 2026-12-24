package vector

import (
	"cmp"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"zombiezen.com/go/sqlite"
	"zombiezen.com/go/sqlite/sqlitex"
)

// indexChunkTargetBytes is the default amount of vector data per chunk.
const indexChunkTargetBytes = 1 << 20

func defaultChunkCapacity(vectorBytes int) int {
	return max(1, indexChunkTargetBytes/vectorBytes)
}

const (
	indexColEmbedding = iota
	indexColDistance
	indexColK
)

const (
	indexPlanScan = iota
	indexPlanRowID
	indexPlanKNN
)

type rowLoc struct {
	chunkIdx int32
	slot     int32
}

type memChunk struct {
	id         int64
	size       int
	ids        []int64
	vectors    []byte
	norms      []int64 // int8 only: dotInt8(v, v) per slot
	persisted  bool
	dirtyFull  bool
	dirtySize  bool
	dirtySlots []int
}

func newMemChunk(id int64, capacity, vs int, quantized bool) *memChunk {
	c := &memChunk{
		id:      id,
		ids:     make([]int64, 0, capacity),
		vectors: make([]byte, 0, capacity*vs),
	}
	if quantized {
		c.norms = make([]int64, 0, capacity)
	}
	return c
}

func (c *memChunk) markSlot(slot int) {
	if !c.persisted || c.dirtyFull {
		return
	}
	for _, s := range c.dirtySlots {
		if s == slot {
			return
		}
	}
	if len(c.dirtySlots) >= 4 {
		c.dirtyFull = true
		c.dirtySlots = c.dirtySlots[:0]
		return
	}
	c.dirtySlots = append(c.dirtySlots, slot)
}

type undoOp uint8

const (
	undoInsert undoOp = iota + 1
	undoOverwrite
	undoDelete
)

type undoEntry struct {
	op         undoOp
	id         int64
	chunkIdx   int32
	slot       int32
	wasSwapped bool
	prevMax    int64
	vec        []byte
	norm       int64
}

type savepoint struct {
	id      int
	undoLen int
}

type vectorIndex struct {
	conn      *sqlite.Conn
	cfg       *config
	quantized bool
	capacity  int
	vs        int
	db        string
	name      string

	loaded      bool
	dataVersion int64
	chunks      []*memChunk
	rowPos      map[int64]rowLoc
	maxRowID    int64
	nextChunkID int64

	inTx       bool
	savepoints []savepoint
	undoLog    []undoEntry

	stmtDataVersion *sqlite.Stmt
	stmtPutChunk    *sqlite.Stmt
	stmtPutData     *sqlite.Stmt
	stmtSetSize     *sqlite.Stmt
	stmtDelChunk    *sqlite.Stmt
	stmtDelData     *sqlite.Stmt
}

func indexConnect(cfg *config, create bool) sqlite.VTableConnectFunc {
	return func(conn *sqlite.Conn, opts *sqlite.VTableConnectOptions) (sqlite.VTable, *sqlite.VTableConfig, error) {
		vi := &vectorIndex{conn: conn, cfg: cfg, db: opts.DatabaseName, name: opts.VTableName}
		for _, arg := range opts.Args {
			arg = strings.TrimSpace(arg)
			key, val, hasVal := strings.Cut(arg, "=")
			switch {
			case arg == "" && len(opts.Args) == 1, arg == "float32":
			case arg == "int8":
				vi.quantized = true
			case hasVal && strings.TrimSpace(key) == "chunk_size":
				n, err := strconv.Atoi(strings.TrimSpace(val))
				if err != nil || n < 1 {
					return nil, nil, fmt.Errorf("vector_index: chunk_size must be a positive integer, got %q", strings.TrimSpace(val))
				}
				vi.capacity = n
			default:
				return nil, nil, fmt.Errorf("vector_index: unknown argument %q, expected float32, int8, or chunk_size=N", arg)
			}
		}
		if vi.quantized && !cfg.quantEnabled {
			return nil, nil, fmt.Errorf("vector_index: int8 storage requires Register with WithQuantRange")
		}
		vi.vs = vi.vectorSize()
		var err error
		if create {
			if vi.capacity == 0 {
				vi.capacity = defaultChunkCapacity(vi.vs)
			}
			err = vi.create()
		} else {
			err = vi.check()
		}
		if err != nil {
			vi.closeStmts()
			return nil, nil, err
		}
		return vi, &sqlite.VTableConfig{
			Declaration:       "CREATE TABLE x(embedding BLOB, distance REAL HIDDEN, k INTEGER HIDDEN)",
			ConstraintSupport: true,
		}, nil
	}
}

func quoteIdent(s string) string {
	return `"` + strings.ReplaceAll(s, `"`, `""`) + `"`
}

func (vi *vectorIndex) shadow(suffix string) string {
	return quoteIdent(vi.db) + "." + quoteIdent(vi.name+"_"+suffix)
}

func (vi *vectorIndex) storageType() string {
	if vi.quantized {
		return "int8"
	}
	return "float32"
}

func (vi *vectorIndex) vectorSize() int {
	if vi.quantized {
		return vi.cfg.dim
	}
	return vi.cfg.dim * 4
}

func (vi *vectorIndex) exec(query string, args ...any) error {
	return sqlitex.Execute(vi.conn, query, &sqlitex.ExecOptions{Args: args})
}

func (vi *vectorIndex) closeStmts() {
	for _, s := range []*sqlite.Stmt{
		vi.stmtDataVersion,
		vi.stmtPutChunk,
		vi.stmtPutData,
		vi.stmtSetSize,
		vi.stmtDelChunk,
		vi.stmtDelData,
	} {
		if s != nil {
			s.Finalize()
		}
	}
	vi.stmtDataVersion = nil
	vi.stmtPutChunk = nil
	vi.stmtPutData = nil
	vi.stmtSetSize = nil
	vi.stmtDelChunk = nil
	vi.stmtDelData = nil
}

func (vi *vectorIndex) invalidate() {
	vi.loaded = false
	vi.chunks = nil
	vi.rowPos = nil
	vi.maxRowID = 0
	vi.nextChunkID = 1
}

func (vi *vectorIndex) readDataVersion() (int64, error) {
	if vi.stmtDataVersion == nil {
		stmt, _, err := vi.conn.PrepareTransient("PRAGMA " + quoteIdent(vi.db) + ".data_version")
		if err != nil {
			return 0, err
		}
		vi.stmtDataVersion = stmt
	}
	defer vi.stmtDataVersion.Reset()
	row, err := vi.stmtDataVersion.Step()
	if err != nil {
		return 0, err
	}
	if !row {
		return 0, nil
	}
	return vi.stmtDataVersion.ColumnInt64(0), nil
}

func (vi *vectorIndex) create() error {
	var qmin, qmax any
	if vi.quantized {
		qmin, qmax = float64(vi.cfg.quantMin), float64(vi.cfg.quantMax)
	}
	stmts := []struct {
		query string
		args  []any
	}{
		{"CREATE TABLE " + vi.shadow("info") + " (dim INTEGER NOT NULL, type TEXT NOT NULL, quant_min REAL, quant_max REAL, chunk_size INTEGER NOT NULL)", nil},
		{"INSERT INTO " + vi.shadow("info") + " VALUES (?, ?, ?, ?, ?)", []any{vi.cfg.dim, vi.storageType(), qmin, qmax, vi.capacity}},
		{"CREATE TABLE " + vi.shadow("chunks") + " (id INTEGER PRIMARY KEY, size INTEGER NOT NULL)", nil},
		{"CREATE TABLE " + vi.shadow("data") + " (id INTEGER PRIMARY KEY, ids BLOB NOT NULL, vectors BLOB NOT NULL)", nil},
	}
	for _, s := range stmts {
		if err := vi.exec(s.query, s.args...); err != nil {
			return fmt.Errorf("vector_index: create %s: %w", vi.name, err)
		}
	}
	dv, err := vi.readDataVersion()
	if err != nil {
		return err
	}
	vi.loaded = true
	vi.dataVersion = dv
	vi.rowPos = make(map[int64]rowLoc)
	vi.nextChunkID = 1
	return nil
}

func (vi *vectorIndex) check() error {
	var found bool
	var dim int
	var typ string
	var qmin, qmax float32
	err := sqlitex.Execute(vi.conn, "SELECT dim, type, quant_min, quant_max, chunk_size FROM "+vi.shadow("info"), &sqlitex.ExecOptions{
		ResultFunc: func(stmt *sqlite.Stmt) error {
			found = true
			dim = stmt.ColumnInt(0)
			typ = stmt.ColumnText(1)
			qmin = float32(stmt.ColumnFloat(2))
			qmax = float32(stmt.ColumnFloat(3))
			vi.capacity = stmt.ColumnInt(4)
			return nil
		},
	})
	if err != nil {
		return fmt.Errorf("vector_index: connect %s: %w", vi.name, err)
	}
	switch {
	case !found:
		return fmt.Errorf("vector_index: connect %s: missing metadata", vi.name)
	case dim != vi.cfg.dim:
		return fmt.Errorf("vector_index: table %s has dimension %d, Register was called with %d", vi.name, dim, vi.cfg.dim)
	case typ != vi.storageType():
		return fmt.Errorf("vector_index: table %s stores %s, declaration says %s", vi.name, typ, vi.storageType())
	case vi.quantized && (qmin != vi.cfg.quantMin || qmax != vi.cfg.quantMax):
		return fmt.Errorf("vector_index: table %s was created with quantization range [%g, %g], Register was called with [%g, %g]",
			vi.name, qmin, qmax, vi.cfg.quantMin, vi.cfg.quantMax)
	}
	return nil
}

func (vi *vectorIndex) ensureLoaded() error {
	if vi.inTx {
		if vi.loaded {
			return nil
		}
		return vi.load(vi.dataVersion)
	}
	dv, err := vi.readDataVersion()
	if err != nil {
		return err
	}
	if vi.loaded && dv == vi.dataVersion {
		return nil
	}
	return vi.load(dv)
}

func (vi *vectorIndex) load(dv int64) error {
	var chunks []*memChunk
	var totalRows int
	var maxChunkID int64
	vs := vi.vs

	var idBuf []byte
	err := sqlitex.Execute(vi.conn, "SELECT c.id, c.size, d.ids, d.vectors FROM "+vi.shadow("chunks")+" c JOIN "+vi.shadow("data")+" d ON d.id = c.id ORDER BY c.id", &sqlitex.ExecOptions{
		ResultFunc: func(stmt *sqlite.Stmt) error {
			id := stmt.ColumnInt64(0)
			n := stmt.ColumnInt(1)
			if id > maxChunkID {
				maxChunkID = id
			}
			capN := max(vi.capacity, n)
			c := newMemChunk(id, capN, vs, vi.quantized)
			c.size = n
			c.persisted = true
			c.ids = c.ids[:n]
			c.vectors = c.vectors[:n*vs]
			if n > 0 {
				if isLittleEndian {
					stmt.ColumnBytes(1+1, unsafe.Slice((*byte)(unsafe.Pointer(&c.ids[0])), n*8))
				} else {
					idBuf = slices.Grow(idBuf[:0], n*8)[:n*8]
					stmt.ColumnBytes(2, idBuf)
					for i := range n {
						c.ids[i] = int64(binary.LittleEndian.Uint64(idBuf[i*8:]))
					}
				}
				stmt.ColumnBytes(3, c.vectors)
			}
			if vi.quantized {
				c.norms = c.norms[:n]
			}
			chunks = append(chunks, c)
			totalRows += n
			return nil
		},
	})
	if err != nil {
		return err
	}

	rowPos := make(map[int64]rowLoc, totalRows)
	var maxRowID int64
	hasRow := false
	for ci, c := range chunks {
		for slot, rid := range c.ids {
			rowPos[rid] = rowLoc{chunkIdx: int32(ci), slot: int32(slot)}
			if !hasRow || rid > maxRowID {
				maxRowID = rid
				hasRow = true
			}
		}
	}

	if vi.quantized && totalRows > 0 {
		if len(chunks) <= 2 || totalRows < 8192 {
			for _, c := range chunks {
				computeChunkNorms(c, vs)
			}
		} else {
			var next atomic.Int64
			runParallel(min(runtime.GOMAXPROCS(0), len(chunks)), func(int) {
				for {
					idx := int(next.Add(1) - 1)
					if idx >= len(chunks) {
						return
					}
					computeChunkNorms(chunks[idx], vs)
				}
			})
		}
	}

	vi.chunks = chunks
	vi.rowPos = rowPos
	vi.maxRowID = maxRowID
	vi.nextChunkID = maxChunkID + 1
	vi.dataVersion = dv
	vi.loaded = true
	return nil
}

func computeChunkNorms(c *memChunk, vs int) {
	vecs := c.vectors
	norms := c.norms
	for i := range c.size {
		v := vecs[i*vs : (i+1)*vs]
		norms[i] = dotInt8(v, v)
	}
}

func (vi *vectorIndex) BestIndex(in *sqlite.IndexInputs) (*sqlite.IndexOutputs, error) {
	out := &sqlite.IndexOutputs{
		ConstraintUsage: make([]sqlite.IndexConstraintUsage, len(in.Constraints)),
		EstimatedCost:   1e9,
		EstimatedRows:   1e6,
	}
	match, k, limit, offset, rowid := -1, -1, -1, -1, -1
	for i, c := range in.Constraints {
		if !c.Usable {
			continue
		}
		switch {
		case c.Op == sqlite.IndexConstraintMatch && c.Column == indexColEmbedding:
			match = i
		case c.Op == sqlite.IndexConstraintEq && c.Column == indexColK:
			k = i
		case c.Op == sqlite.IndexConstraintLimit:
			limit = i
		case c.Op == sqlite.IndexConstraintOffset:
			offset = i
		case c.Op == sqlite.IndexConstraintEq && c.Column == -1:
			rowid = i
		}
	}
	switch {
	case match >= 0:
		out.ID.Num = indexPlanKNN
		out.ConstraintUsage[match] = sqlite.IndexConstraintUsage{ArgvIndex: 1, Omit: true}
		// LIMIT and OFFSET are not omitted: SQLite still applies them to the
		// rows the search returns.
		switch {
		case k >= 0:
			out.ID.String = "k"
			out.ConstraintUsage[k] = sqlite.IndexConstraintUsage{ArgvIndex: 2, Omit: true}
		case limit >= 0 && offset >= 0:
			out.ID.String = "limit,offset"
			out.ConstraintUsage[limit] = sqlite.IndexConstraintUsage{ArgvIndex: 2}
			out.ConstraintUsage[offset] = sqlite.IndexConstraintUsage{ArgvIndex: 3}
		case limit >= 0:
			out.ID.String = "limit"
			out.ConstraintUsage[limit] = sqlite.IndexConstraintUsage{ArgvIndex: 2}
		}
		out.OrderByConsumed = len(in.OrderBy) == 1 && in.OrderBy[0].Column == indexColDistance && !in.OrderBy[0].Desc
		out.EstimatedCost = 1e3
		out.EstimatedRows = 100
	case rowid >= 0:
		out.ID.Num = indexPlanRowID
		out.ConstraintUsage[rowid] = sqlite.IndexConstraintUsage{ArgvIndex: 1, Omit: true}
		out.EstimatedCost = 1
		out.EstimatedRows = 1
		out.IndexFlags = sqlite.IndexScanUnique
	}
	return out, nil
}

func (vi *vectorIndex) Open() (sqlite.VTableCursor, error) {
	return &indexCursor{vi: vi}, nil
}

func (vi *vectorIndex) Disconnect() error {
	vi.closeStmts()
	vi.invalidate()
	return nil
}

func (vi *vectorIndex) Destroy() error {
	vi.closeStmts()
	vi.invalidate()
	for _, suffix := range []string{"info", "chunks", "data"} {
		if err := vi.exec("DROP TABLE " + vi.shadow(suffix)); err != nil {
			return fmt.Errorf("vector_index: destroy %s: %w", vi.name, err)
		}
	}
	return nil
}

func (vi *vectorIndex) Rename(newName string) error {
	vi.closeStmts()
	for _, suffix := range []string{"info", "chunks", "data"} {
		if err := vi.exec("ALTER TABLE " + vi.shadow(suffix) + " RENAME TO " + quoteIdent(newName+"_"+suffix)); err != nil {
			return fmt.Errorf("vector_index: rename %s: %w", vi.name, err)
		}
	}
	vi.name = newName
	return nil
}

// TransactionVTable & SavepointVTable implementation.

func (vi *vectorIndex) Begin() error {
	if !vi.inTx {
		if err := vi.ensureLoaded(); err != nil {
			return err
		}
		vi.inTx = true
		vi.savepoints = vi.savepoints[:0]
		vi.undoLog = vi.undoLog[:0]
	}
	return nil
}

func (vi *vectorIndex) Savepoint(n int) error {
	vi.savepoints = append(vi.savepoints, savepoint{id: n, undoLen: len(vi.undoLog)})
	return nil
}

func (vi *vectorIndex) Release(n int) error {
	for i := len(vi.savepoints) - 1; i >= 0; i-- {
		if vi.savepoints[i].id < n {
			vi.savepoints = vi.savepoints[:i+1]
			return nil
		}
	}
	vi.savepoints = vi.savepoints[:0]
	vi.undoLog = vi.undoLog[:0]
	return nil
}

func (vi *vectorIndex) RollbackTo(n int) error {
	target := -1
	for i := len(vi.savepoints) - 1; i >= 0; i-- {
		if vi.savepoints[i].id == n {
			target = i
			break
		}
	}
	if target < 0 {
		vi.invalidate()
		vi.savepoints = vi.savepoints[:0]
		vi.undoLog = vi.undoLog[:0]
		return nil
	}
	undoTo := vi.savepoints[target].undoLen
	vs := vi.vs
	for i := len(vi.undoLog) - 1; i >= undoTo; i-- {
		e := vi.undoLog[i]
		c := vi.chunks[e.chunkIdx]
		c.dirtyFull = true
		switch e.op {
		case undoInsert:
			c.size--
			c.ids = c.ids[:c.size]
			c.vectors = c.vectors[:c.size*vs]
			if vi.quantized {
				c.norms = c.norms[:c.size]
			}
			delete(vi.rowPos, e.id)
			vi.maxRowID = e.prevMax
		case undoOverwrite:
			slot := int(e.slot)
			copy(c.vectors[slot*vs:(slot+1)*vs], e.vec)
			if vi.quantized {
				c.norms[slot] = e.norm
			}
		case undoDelete:
			slot := int(e.slot)
			last := c.size
			c.size++
			c.ids = c.ids[:c.size]
			c.vectors = c.vectors[:c.size*vs]
			if vi.quantized {
				c.norms = c.norms[:c.size]
			}
			if e.wasSwapped {
				movedID := c.ids[slot]
				c.ids[last] = movedID
				copy(c.vectors[last*vs:(last+1)*vs], c.vectors[slot*vs:(slot+1)*vs])
				if vi.quantized {
					c.norms[last] = c.norms[slot]
				}
				vi.rowPos[movedID] = rowLoc{chunkIdx: e.chunkIdx, slot: int32(last)}
			}
			c.ids[slot] = e.id
			copy(c.vectors[slot*vs:(slot+1)*vs], e.vec)
			if vi.quantized {
				c.norms[slot] = e.norm
			}
			vi.rowPos[e.id] = rowLoc{chunkIdx: e.chunkIdx, slot: e.slot}
			vi.maxRowID = e.prevMax
		}
	}
	vi.undoLog = vi.undoLog[:undoTo]
	// Keep savepoint n active; discard inner savepoints (> n).
	vi.savepoints = vi.savepoints[:target+1]
	return nil
}

func (vi *vectorIndex) Sync() error {
	if !vi.loaded {
		return nil
	}
	return vi.flush()
}

func (vi *vectorIndex) Commit() error {
	vi.inTx = false
	vi.savepoints = vi.savepoints[:0]
	vi.undoLog = vi.undoLog[:0]
	return nil
}

func (vi *vectorIndex) Rollback() error {
	vi.inTx = false
	vi.savepoints = vi.savepoints[:0]
	vi.undoLog = vi.undoLog[:0]
	vi.invalidate()
	return nil
}

func (vi *vectorIndex) flush() error {
	vs := vi.vs
	var idScratch []byte
	var compact bool

	for _, c := range vi.chunks {
		if c.size == 0 {
			if c.persisted {
				if err := vi.deletePersistedChunk(c.id); err != nil {
					return err
				}
			}
			compact = true
			continue
		}
		if !c.persisted || c.dirtyFull {
			if err := vi.writeFullChunk(c, &idScratch); err != nil {
				return err
			}
			c.persisted = true
			c.dirtyFull = false
			c.dirtySize = false
			c.dirtySlots = c.dirtySlots[:0]
			continue
		}
		if len(c.dirtySlots) > 0 {
			if err := vi.writeChunkSlots(c, vs); err != nil {
				return err
			}
			c.dirtySlots = c.dirtySlots[:0]
		}
		if c.dirtySize {
			if err := vi.setChunkSize(c.id, c.size); err != nil {
				return err
			}
			c.dirtySize = false
		}
	}

	if compact {
		dst := 0
		for _, c := range vi.chunks {
			if c.size == 0 {
				continue
			}
			vi.chunks[dst] = c
			for slot, rid := range c.ids {
				vi.rowPos[rid] = rowLoc{chunkIdx: int32(dst), slot: int32(slot)}
			}
			dst++
		}
		for i := dst; i < len(vi.chunks); i++ {
			vi.chunks[i] = nil
		}
		vi.chunks = vi.chunks[:dst]
	}
	return nil
}

func (vi *vectorIndex) writeFullChunk(c *memChunk, idScratch *[]byte) error {
	if vi.stmtPutChunk == nil {
		var err error
		if vi.stmtPutChunk, _, err = vi.conn.PrepareTransient("INSERT OR REPLACE INTO " + vi.shadow("chunks") + " (id, size) VALUES (?1, ?2)"); err != nil {
			return err
		}
	}
	if vi.stmtPutData == nil {
		var err error
		if vi.stmtPutData, _, err = vi.conn.PrepareTransient("INSERT OR REPLACE INTO " + vi.shadow("data") + " (id, ids, vectors) VALUES (?1, ?2, ?3)"); err != nil {
			return err
		}
	}

	capN := cap(c.ids)
	var idsBytes []byte
	if isLittleEndian {
		fullIDs := c.ids[:capN]
		idsBytes = unsafe.Slice((*byte)(unsafe.Pointer(&fullIDs[0])), capN*8)
	} else {
		buf := slices.Grow((*idScratch)[:0], capN*8)[:capN*8]
		for i, id := range c.ids {
			binary.LittleEndian.PutUint64(buf[i*8:], uint64(id))
		}
		clear(buf[len(c.ids)*8:])
		*idScratch = buf
		idsBytes = buf
	}
	vecsBytes := c.vectors[:cap(c.vectors)]

	vi.stmtPutChunk.BindInt64(1, c.id)
	vi.stmtPutChunk.BindInt64(2, int64(c.size))
	_, err := vi.stmtPutChunk.Step()
	vi.stmtPutChunk.Reset()
	if err != nil {
		return err
	}

	vi.stmtPutData.BindInt64(1, c.id)
	vi.stmtPutData.BindBytes(2, idsBytes)
	vi.stmtPutData.BindBytes(3, vecsBytes)
	_, err = vi.stmtPutData.Step()
	vi.stmtPutData.Reset()
	return err
}

func (vi *vectorIndex) writeChunkSlots(c *memChunk, vs int) error {
	idBlob, err := vi.conn.OpenBlob(vi.db, vi.name+"_data", "ids", c.id, true)
	if err != nil {
		return err
	}
	vecBlob, err := vi.conn.OpenBlob(vi.db, vi.name+"_data", "vectors", c.id, true)
	if err != nil {
		idBlob.Close()
		return err
	}
	var idBuf [8]byte
	for _, slot := range c.dirtySlots {
		if slot >= c.size {
			continue
		}
		binary.LittleEndian.PutUint64(idBuf[:], uint64(c.ids[slot]))
		if _, err := idBlob.Seek(int64(slot*8), io.SeekStart); err != nil {
			idBlob.Close()
			vecBlob.Close()
			return err
		}
		if _, err := idBlob.Write(idBuf[:]); err != nil {
			idBlob.Close()
			vecBlob.Close()
			return err
		}
		if _, err := vecBlob.Seek(int64(slot*vs), io.SeekStart); err != nil {
			idBlob.Close()
			vecBlob.Close()
			return err
		}
		if _, err := vecBlob.Write(c.vectors[slot*vs : (slot+1)*vs]); err != nil {
			idBlob.Close()
			vecBlob.Close()
			return err
		}
	}
	if err := idBlob.Close(); err != nil {
		vecBlob.Close()
		return err
	}
	return vecBlob.Close()
}

func (vi *vectorIndex) setChunkSize(id int64, size int) error {
	if vi.stmtSetSize == nil {
		var err error
		if vi.stmtSetSize, _, err = vi.conn.PrepareTransient("UPDATE " + vi.shadow("chunks") + " SET size = ?1 WHERE id = ?2"); err != nil {
			return err
		}
	}
	vi.stmtSetSize.BindInt64(1, int64(size))
	vi.stmtSetSize.BindInt64(2, id)
	_, err := vi.stmtSetSize.Step()
	vi.stmtSetSize.Reset()
	return err
}

func (vi *vectorIndex) deletePersistedChunk(id int64) error {
	if vi.stmtDelChunk == nil {
		var err error
		if vi.stmtDelChunk, _, err = vi.conn.PrepareTransient("DELETE FROM " + vi.shadow("chunks") + " WHERE id = ?1"); err != nil {
			return err
		}
	}
	if vi.stmtDelData == nil {
		var err error
		if vi.stmtDelData, _, err = vi.conn.PrepareTransient("DELETE FROM " + vi.shadow("data") + " WHERE id = ?1"); err != nil {
			return err
		}
	}
	vi.stmtDelChunk.BindInt64(1, id)
	_, err := vi.stmtDelChunk.Step()
	vi.stmtDelChunk.Reset()
	if err != nil {
		return err
	}
	vi.stmtDelData.BindInt64(1, id)
	_, err = vi.stmtDelData.Step()
	vi.stmtDelData.Reset()
	return err
}

func (vi *vectorIndex) validateFloatBlob(v sqlite.Value, what string) ([]byte, error) {
	if v.Type() != sqlite.TypeBlob {
		return nil, fmt.Errorf("vector_index: %s must be a float32 blob, got %v", what, v.Type())
	}
	b := v.Blob()
	if len(b) != vi.cfg.dim*4 {
		return nil, fmt.Errorf("vector_index: %s: expected %d bytes (dim=%d), got %d", what, vi.cfg.dim*4, vi.cfg.dim, len(b))
	}
	return b, nil
}

func (vi *vectorIndex) encodeInto(dst, rawFloatBlob []byte) int64 {
	if !vi.quantized {
		copy(dst, rawFloatBlob)
		return 0
	}
	quantizeBlobInto(dst, rawFloatBlob, float64(vi.cfg.quantMin), vi.cfg.quantInvStep)
	return dotInt8(dst, dst)
}

func (vi *vectorIndex) Update(params sqlite.VTableUpdateParams) (int64, error) {
	if err := vi.ensureLoaded(); err != nil {
		return 0, err
	}
	emb := params.Columns[indexColEmbedding]
	if params.IsInsert() {
		raw, err := vi.validateFloatBlob(emb, "embedding")
		if err != nil {
			return 0, err
		}
		return vi.insertRaw(params.NewRowID, raw, nil, 0)
	}

	oldID, newID := params.OldRowID.Int64(), params.NewRowID.Int64()
	loc, ok := vi.rowPos[oldID]
	if !ok {
		return oldID, nil
	}

	var raw []byte
	var err error
	if !emb.NoChange() {
		if raw, err = vi.validateFloatBlob(emb, "embedding"); err != nil {
			return 0, err
		}
	}

	if newID == oldID {
		if emb.NoChange() {
			return oldID, nil
		}
		c := vi.chunks[loc.chunkIdx]
		slot := int(loc.slot)
		vs := vi.vs
		if len(vi.savepoints) > 0 {
			var oldNorm int64
			if vi.quantized {
				oldNorm = c.norms[slot]
			}
			vi.undoLog = append(vi.undoLog, undoEntry{
				op:       undoOverwrite,
				id:       oldID,
				chunkIdx: loc.chunkIdx,
				slot:     loc.slot,
				vec:      slices.Clone(c.vectors[slot*vs : (slot+1)*vs]),
				norm:     oldNorm,
			})
		}
		norm := vi.encodeInto(c.vectors[slot*vs:(slot+1)*vs], raw)
		if vi.quantized {
			c.norms[slot] = norm
		}
		c.markSlot(slot)
		return oldID, nil
	}

	if _, exists := vi.rowPos[newID]; exists {
		return 0, fmt.Errorf("vector_index: UNIQUE constraint failed: %s.rowid (%d): %w", vi.name, newID, sqlite.ResultConstraintPrimaryKey.ToError())
	}

	var storedVec []byte
	var storedNorm int64
	if emb.NoChange() {
		c := vi.chunks[loc.chunkIdx]
		slot := int(loc.slot)
		vs := vi.vs
		storedVec = slices.Clone(c.vectors[slot*vs : (slot+1)*vs])
		if vi.quantized {
			storedNorm = c.norms[slot]
		}
	}
	if err := vi.deleteByID(oldID); err != nil {
		return 0, err
	}
	return vi.insertRaw(params.NewRowID, raw, storedVec, storedNorm)
}

func (vi *vectorIndex) insertRaw(rowidVal sqlite.Value, rawFloat, storedVec []byte, storedNorm int64) (int64, error) {
	var id int64
	if rowidVal.Type() == sqlite.TypeNull {
		if len(vi.rowPos) == 0 {
			id = 1
		} else {
			id = vi.maxRowID + 1
		}
	} else {
		id = rowidVal.Int64()
		if _, exists := vi.rowPos[id]; exists {
			return 0, fmt.Errorf("vector_index: UNIQUE constraint failed: %s.rowid (%d): %w", vi.name, id, sqlite.ResultConstraintPrimaryKey.ToError())
		}
	}

	var chunkIdx int
	var c *memChunk
	// Fast path: check last chunk first (common for sequential bulk inserts).
	if n := len(vi.chunks); n > 0 && vi.chunks[n-1].size < cap(vi.chunks[n-1].ids) {
		chunkIdx = n - 1
		c = vi.chunks[chunkIdx]
	} else {
		for i, ch := range vi.chunks {
			if ch.size < cap(ch.ids) {
				chunkIdx = i
				c = ch
				break
			}
		}
	}
	if c == nil {
		c = newMemChunk(vi.nextChunkID, vi.capacity, vi.vs, vi.quantized)
		vi.nextChunkID++
		chunkIdx = len(vi.chunks)
		vi.chunks = append(vi.chunks, c)
	}

	slot := c.size
	vs := vi.vs
	c.size++
	c.ids = c.ids[:c.size]
	c.ids[slot] = id
	c.vectors = c.vectors[:c.size*vs]
	dst := c.vectors[slot*vs : (slot+1)*vs]
	var norm int64
	if storedVec != nil {
		copy(dst, storedVec)
		norm = storedNorm
	} else {
		norm = vi.encodeInto(dst, rawFloat)
	}
	if vi.quantized {
		c.norms = c.norms[:c.size]
		c.norms[slot] = norm
	}

	prevMax := vi.maxRowID
	if len(vi.rowPos) == 0 || id > vi.maxRowID {
		vi.maxRowID = id
	}
	vi.rowPos[id] = rowLoc{chunkIdx: int32(chunkIdx), slot: int32(slot)}
	c.dirtySize = true
	c.markSlot(slot)

	if len(vi.savepoints) > 0 {
		vi.undoLog = append(vi.undoLog, undoEntry{
			op:       undoInsert,
			id:       id,
			chunkIdx: int32(chunkIdx),
			slot:     int32(slot),
			prevMax:  prevMax,
		})
	}
	return id, nil
}

func (vi *vectorIndex) DeleteRow(rowid sqlite.Value) error {
	if err := vi.ensureLoaded(); err != nil {
		return err
	}
	return vi.deleteByID(rowid.Int64())
}

// deleteByID removes a vector by moving its chunk's last vector into its slot,
// keeping occupied slots contiguous for scanning.
func (vi *vectorIndex) deleteByID(id int64) error {
	loc, ok := vi.rowPos[id]
	if !ok {
		return nil
	}
	c := vi.chunks[loc.chunkIdx]
	slot := int(loc.slot)
	last := c.size - 1
	vs := vi.vs

	if len(vi.savepoints) > 0 {
		var oldNorm int64
		if vi.quantized {
			oldNorm = c.norms[slot]
		}
		vi.undoLog = append(vi.undoLog, undoEntry{
			op:         undoDelete,
			id:         id,
			chunkIdx:   loc.chunkIdx,
			slot:       loc.slot,
			wasSwapped: slot != last,
			prevMax:    vi.maxRowID,
			vec:        slices.Clone(c.vectors[slot*vs : (slot+1)*vs]),
			norm:       oldNorm,
		})
	}

	if slot != last {
		movedID := c.ids[last]
		c.ids[slot] = movedID
		copy(c.vectors[slot*vs:(slot+1)*vs], c.vectors[last*vs:(last+1)*vs])
		if vi.quantized {
			c.norms[slot] = c.norms[last]
		}
		vi.rowPos[movedID] = loc
		c.markSlot(slot)
	}

	c.size--
	c.ids = c.ids[:c.size]
	c.vectors = c.vectors[:c.size*vs]
	if vi.quantized {
		c.norms = c.norms[:c.size]
	}
	c.dirtySize = true
	delete(vi.rowPos, id)
	return nil
}

type ranked[D cmp.Ordered] struct {
	dist D
	id   int64
}

type indexResult = ranked[float64]

func worse[D cmp.Ordered](a, b ranked[D]) bool {
	return a.dist > b.dist || (a.dist == b.dist && a.id > b.id)
}

// topKHeap is a max-heap ordered by (dist, id) keeping the k best results.
type topKHeap[D cmp.Ordered] []ranked[D]

func (h *topKHeap[D]) push(r ranked[D], k int) {
	s := *h
	if len(s) < k {
		s = append(s, r)
		for i := len(s) - 1; i > 0; {
			p := (i - 1) / 2
			if !worse(s[i], s[p]) {
				break
			}
			s[p], s[i] = s[i], s[p]
			i = p
		}
		*h = s
		return
	}
	if !worse(s[0], r) {
		return
	}
	s[0] = r
	for i := 0; ; {
		l, big := 2*i+1, i
		if l < len(s) && worse(s[l], s[big]) {
			big = l
		}
		if l+1 < len(s) && worse(s[l+1], s[big]) {
			big = l + 1
		}
		if big == i {
			break
		}
		s[i], s[big] = s[big], s[i]
		i = big
	}
}

func (h topKHeap[D]) sortAsc() {
	slices.SortFunc(h, func(a, b ranked[D]) int {
		if c := cmp.Compare(a.dist, b.dist); c != 0 {
			return c
		}
		return cmp.Compare(a.id, b.id)
	})
}

type scanSlice struct {
	chunk *memChunk
	start int
	end   int
}

type indexCursor struct {
	vi      *vectorIndex
	knn     bool
	k       int64
	results []indexResult
	scanIDs []int64
	pos     int
}

func (cur *indexCursor) Filter(id sqlite.IndexID, argv []sqlite.Value) error {
	cur.knn, cur.results, cur.scanIDs, cur.pos = false, cur.results[:0], cur.scanIDs[:0], 0
	if err := cur.vi.ensureLoaded(); err != nil {
		return err
	}
	switch id.Num {
	case indexPlanKNN:
		cur.knn = true
		return cur.search(id.String, argv)
	case indexPlanRowID:
		rowid := argv[0].Int64()
		if _, ok := cur.vi.rowPos[rowid]; ok {
			cur.scanIDs = append(cur.scanIDs, rowid)
		}
		return nil
	default:
		cur.scanIDs = slices.Grow(cur.scanIDs, len(cur.vi.rowPos))
		for _, c := range cur.vi.chunks {
			cur.scanIDs = append(cur.scanIDs, c.ids...)
		}
		return nil
	}
}

func (cur *indexCursor) search(mode string, argv []sqlite.Value) error {
	vi := cur.vi
	switch mode {
	case "k":
		cur.k = argv[1].Int64()
		if cur.k < 0 {
			return fmt.Errorf("vector_index: k must be non-negative, got %d", cur.k)
		}
	case "limit", "limit,offset":
		cur.k = argv[1].Int64()
		if cur.k < 0 {
			return fmt.Errorf("vector_index: search requires k = ? or a non-negative LIMIT")
		}
		if mode == "limit,offset" {
			cur.k += max(argv[2].Int64(), 0)
		}
	default:
		return fmt.Errorf("vector_index: search requires k = ? or LIMIT")
	}
	rawQuery, err := vi.validateFloatBlob(argv[0], "MATCH query")
	if err != nil {
		return err
	}
	if cur.k == 0 || len(vi.rowPos) == 0 {
		return nil
	}

	k := int(cur.k)
	if k > len(vi.rowPos) {
		k = len(vi.rowPos)
	}
	vs := vi.vs
	totalBytes := len(vi.rowPos) * vs
	workers := 1
	if totalBytes >= 512<<10 {
		workers = min(runtime.GOMAXPROCS(0), max(1, totalBytes/(256<<10)))
	}

	if vi.quantized {
		cur.results = vi.searchInt8(rawQuery, k, workers, cur.results[:0])
	} else {
		cur.results = vi.searchFloat32(rawQuery, k, workers, cur.results[:0])
	}
	return nil
}

func (vi *vectorIndex) buildWorkSlices(workers int) []scanSlice {
	if len(vi.chunks) >= workers*2 {
		work := make([]scanSlice, 0, len(vi.chunks))
		for _, c := range vi.chunks {
			if c.size > 0 {
				work = append(work, scanSlice{chunk: c, start: 0, end: c.size})
			}
		}
		return work
	}
	block := max(512, len(vi.rowPos)/(workers*4))
	work := make([]scanSlice, 0, workers*4+len(vi.chunks))
	for _, c := range vi.chunks {
		for s := 0; s < c.size; s += block {
			work = append(work, scanSlice{chunk: c, start: s, end: min(s+block, c.size)})
		}
	}
	return work
}

var (
	poolOnce sync.Once
	poolCh   chan func()
)

func initPool() {
	n := max(1, runtime.GOMAXPROCS(0)-1)
	poolCh = make(chan func(), n*4)
	for range n {
		go func() {
			for fn := range poolCh {
				fn()
			}
		}()
	}
}

func runParallel(workers int, fn func(workerID int)) {
	poolOnce.Do(initPool)
	var wg sync.WaitGroup
	wg.Add(workers - 1)
	for w := 1; w < workers; w++ {
		id := w
		task := func() {
			defer wg.Done()
			fn(id)
		}
		select {
		case poolCh <- task:
		default:
			go task()
		}
	}
	fn(0)
	wg.Wait()
}

func (vi *vectorIndex) searchFloat32(query []byte, k, workers int, dst []indexResult) []indexResult {
	vs := vi.vs
	if workers <= 1 {
		h := topKHeap[float64](slices.Grow(dst, k)[:0])
		for _, c := range vi.chunks {
			scanFloat32Range(query, c.vectors, c.ids, 0, c.size, vs, k, &h)
		}
		h.sortAsc()
		return h
	}

	work := vi.buildWorkSlices(workers)
	workers = min(workers, len(work))
	heaps := make([]topKHeap[float64], workers)
	var next atomic.Int64
	runParallel(workers, func(w int) {
		h := make(topKHeap[float64], 0, min(k, 256))
		for {
			idx := int(next.Add(1) - 1)
			if idx >= len(work) {
				break
			}
			s := work[idx]
			scanFloat32Range(query, s.chunk.vectors, s.chunk.ids, s.start, s.end, vs, k, &h)
		}
		heaps[w] = h
	})

	all := topKHeap[float64](slices.Grow(dst, k)[:0])
	for _, h := range heaps {
		for _, r := range h {
			all.push(r, k)
		}
	}
	all.sortAsc()
	return all
}

func scanFloat32Range(query, vecs []byte, ids []int64, start, end, vs, k int, h *topKHeap[float64]) {
	limitDist := math.Inf(1)
	if len(*h) == k {
		limitDist = (*h)[0].dist
	}
	var dists [512]float64
	for s := start; s < end; s += len(dists) {
		n := min(len(dists), end-s)
		scanFloat32Chunk(query, vecs[s*vs:], vs, n, dists[:n])
		subIDs := ids[s : s+n]
		for j, d := range dists[:n] {
			if d <= limitDist {
				h.push(ranked[float64]{d, subIDs[j]}, k)
				if len(*h) == k {
					limitDist = (*h)[0].dist
				}
			}
		}
	}
}

func (vi *vectorIndex) searchInt8(rawQuery []byte, k, workers int, dst []indexResult) []indexResult {
	var stackQ [2048]byte
	var q []byte
	if vi.vs <= len(stackQ) {
		q = stackQ[:vi.vs]
	} else {
		q = make([]byte, vi.vs)
	}
	quantizeBlobInto(q, rawQuery, float64(vi.cfg.quantMin), vi.cfg.quantInvStep)
	normQ := dotInt8(q, q)

	vs := vi.vs
	var merged topKHeap[int64]
	if workers <= 1 {
		merged = make(topKHeap[int64], 0, min(k, 256))
		for _, c := range vi.chunks {
			scanInt8Range(q, normQ, c.vectors, c.ids, c.norms, 0, c.size, vs, k, &merged)
		}
	} else {
		work := vi.buildWorkSlices(workers)
		workers = min(workers, len(work))
		heaps := make([]topKHeap[int64], workers)
		var next atomic.Int64
		runParallel(workers, func(w int) {
			h := make(topKHeap[int64], 0, min(k, 256))
			for {
				idx := int(next.Add(1) - 1)
				if idx >= len(work) {
					break
				}
				s := work[idx]
				scanInt8Range(q, normQ, s.chunk.vectors, s.chunk.ids, s.chunk.norms, s.start, s.end, vs, k, &h)
			}
			heaps[w] = h
		})

		merged = make(topKHeap[int64], 0, k)
		for _, h := range heaps {
			for _, r := range h {
				merged.push(r, k)
			}
		}
	}

	merged.sortAsc()
	scale2 := vi.cfg.quantScale2
	out := slices.Grow(dst, len(merged))[:0]
	for _, r := range merged {
		out = append(out, indexResult{dist: float64(r.dist) * scale2, id: r.id})
	}
	return out
}

func scanInt8Range(q []byte, normQ int64, vecs []byte, ids, norms []int64, start, end, vs, k int, h *topKHeap[int64]) {
	limitDist := int64(math.MaxInt64)
	if len(*h) == k {
		limitDist = (*h)[0].dist
	}
	var dists [512]int64
	for s := start; s < end; s += len(dists) {
		n := min(len(dists), end-s)
		scanInt8Chunk(q, vecs[s*vs:], norms[s:s+n], normQ, vs, n, dists[:n])
		subIDs := ids[s : s+n]
		for j, d := range dists[:n] {
			if d <= limitDist {
				h.push(ranked[int64]{d, subIDs[j]}, k)
				if len(*h) == k {
					limitDist = (*h)[0].dist
				}
			}
		}
	}
}

func (cur *indexCursor) Next() error {
	cur.pos++
	return nil
}

func (cur *indexCursor) EOF() bool {
	if cur.knn {
		return cur.pos >= len(cur.results)
	}
	return cur.pos >= len(cur.scanIDs)
}

func (cur *indexCursor) RowID() (int64, error) {
	if cur.knn {
		return cur.results[cur.pos].id, nil
	}
	return cur.scanIDs[cur.pos], nil
}

func (cur *indexCursor) Column(i int, noChange bool) (sqlite.Value, error) {
	switch i {
	case indexColEmbedding:
		if noChange {
			return sqlite.Unchanged(), nil
		}
		id, _ := cur.RowID()
		loc, ok := cur.vi.rowPos[id]
		if !ok {
			return sqlite.Value{}, nil
		}
		c := cur.vi.chunks[loc.chunkIdx]
		slot := int(loc.slot)
		vs := cur.vi.vs
		raw := c.vectors[slot*vs : (slot+1)*vs]
		if cur.vi.quantized {
			out := make([]byte, 2+vs)
			out[0] = 0x00
			out[1] = 0x01
			copy(out[2:], raw)
			return sqlite.BlobValue(out), nil
		}
		return sqlite.BlobValue(raw), nil
	case indexColDistance:
		if cur.knn {
			return sqlite.FloatValue(cur.results[cur.pos].dist), nil
		}
	case indexColK:
		if cur.knn {
			return sqlite.IntegerValue(cur.k), nil
		}
	}
	return sqlite.Value{}, nil
}

func (cur *indexCursor) Close() error {
	return nil
}
