"""Compact row input for graph operators and continuous workloads.

This is a workload input, not a replacement for mutable Graph and DiGraph.
Only explicit outgoing arcs are stored, with zero-based consecutive labels.
"""

import sys

from collections.abc import Mapping
from contextlib import contextmanager
from operator import index
from threading import RLock

import numpy as np

from ._csr_input import _csr_array
from ._csr_input import _csr_weights
from ._csr_input import validate_layout
from ._csr_input import validate_weights
from ._operations import EGO_NAMES
from ._weight_updates import _check_integer_costs
from ._weight_updates import packed_batch


def _diagonal(row, col, weights=None):
    """Check structural loops without expanding unit weights or dropping zeros."""
    from scipy.sparse import csr_matrix

    n = len(row) - 1
    data = weights if weights is not None else np.broadcast_to(np.uint8(1), col.shape)
    return csr_matrix((data, col, row), shape=(n, n)).diagonal()


def _symmetric(row, col, weights):
    from ._prepared_graph import _native

    validate = getattr(_native(), "_graph_symmetric_csr", None)
    if validate is not None:
        result = validate(row, col, weights)
        if result is not None:
            return result
    from scipy.sparse import csr_matrix

    n = len(row) - 1
    values = weights if weights is not None else np.broadcast_to(np.uint8(1), col.shape)
    transpose = csr_matrix((values, col, row), shape=(n, n)).T.tocsr()
    if not np.array_equal(transpose.indptr, row) or not np.array_equal(
        transpose.indices, col
    ):
        raise ValueError("Undirected CSR requires symmetric rows")
    if weights is not None and not np.array_equal(transpose.data, weights):
        raise ValueError("Undirected CSR requires matching reverse weights")
    del transpose
    loops = _diagonal(row, col)
    degree = np.diff(row).astype(np.int64)
    degree += loops
    first = int(np.argmax(row != 0)) - 1 if len(col) else -1
    return int(loops.sum()), (int(degree.max(initial=0)), int(degree @ degree), first)


class _RangeIndex(Mapping):
    def __init__(self, n):
        self.n = n

    def __getitem__(self, item):
        try:
            i = index(item)
            # A scalar ndarray has __index__ but cannot be a dictionary key.
            if type(item) is not int:
                hash(item)
                # On Python < 3.10 operator.index can return an int subclass.
                i = int.__index__(i)
        except TypeError:
            raise KeyError(item) from None
        if not 0 <= i < self.n:
            raise KeyError(item)
        return i

    def __iter__(self):
        return iter(range(self.n))

    def __len__(self):
        return self.n


def _nonunit_count(costs, positions=None):
    """Count nonunit arcs with bounded scratch, including a sparse patch."""
    if costs is None:
        return 0
    n = len(costs) if positions is None else len(positions)
    part = 1 << 18
    total = 0
    for lo in range(0, n, part):
        indices = slice(lo, lo + part)
        if positions is not None:
            indices = positions[indices]
        total += int(np.count_nonzero(costs[indices] != 1))
    return total


_HOST_ROWS_LIMIT = 64 << 20


class _HostRows:
    """One owned host layout and at most one normalized transition, never scores."""

    __slots__ = ("key", "view", "size", "rank")

    def __init__(self, key, view, size):
        self.key = key
        self.view = view
        self.size = size
        self.rank = None


class CSRGraph:
    """An owned CSR input for gpu.run. Weights may be patched in place.

    For directed=False, supply matching reverse arcs. Rows must be sorted,
    unique, and zero-based. Topology is immutable. No Python dict per vertex
    or per edge is built. The caller may reuse or release all source arrays.
    """

    cflag = False
    _compact_csr = True

    def __init__(self, offsets, indices, weights=None, *, directed=True, preload=None):
        self._initialize(offsets, indices, weights, directed, preload, private=False)

    @classmethod
    def _from_owned(
        cls, offsets, indices, weights, *, directed, preload=None, mirrored=None
    ):
        """Take private columns produced by our decoders, never caller arrays."""
        graph = cls.__new__(cls)
        graph._initialize(
            offsets,
            indices,
            weights,
            directed,
            preload,
            private=True,
            mirrored=mirrored,
        )
        return graph

    def _initialize(
        self,
        offsets,
        indices,
        weights,
        directed,
        preload,
        *,
        private,
        mirrored=None,
        verify_for=None,
    ):
        if not isinstance(directed, (bool, np.bool_)):
            raise TypeError("directed must be a boolean")
        self._directed = bool(directed)
        row, col = _csr_array(offsets), _csr_array(indices)
        if col.ndim == 1 and not col.size and isinstance(indices, (list, tuple)):
            col = np.empty(0, dtype=np.int32)
        if row.ndim != 1 or not row.size:
            raise ValueError("offsets must contain at least the initial zero")
        n = len(row) - 1
        native = owned = self._summary = None
        if col.size >= 1 << 18 or (
            col.size >= 1 << 14 and "cpp_easygraph" in sys.modules
        ):
            from ._prepared_graph import _native

            native = _native()
            if private and row.dtype == col.dtype == np.int32:
                copy_csr = getattr(native, "_graph_file_csr", None)
            else:
                copy_csr = getattr(native, "_graph_copy_csr", None)
            if copy_csr is not None:
                owned = copy_csr(row, col)
        if owned is None:
            validate_layout(row, col, n, None)
            self._row = (
                row
                if private and row.dtype == np.int32 and row.flags.c_contiguous
                else np.array(row, dtype=np.int32, copy=True)
            )
            self._col = (
                col
                if private and col.dtype == np.int32
                else np.array(col, dtype=np.int32, copy=True)
            )
        else:
            self._row, self._col, self._summary = owned
        self._row.flags.writeable = self._col.flags.writeable = False
        self._weight = None
        self._range = None
        self._profile = None
        self._nonunit = 0
        if weights is not None:
            prepared = None
            # Weight conversion can change the caller's indices after the copy.
            w = _csr_weights(weights, len(self._col))
            if native is not None and isinstance(weights, np.ndarray):
                if private:
                    inspect = getattr(native, "_graph_file_costs", None)
                    if inspect is not None and w.dtype == np.uint8:
                        prepared = inspect(w)
                else:
                    copy_costs = getattr(native, "_graph_counted_costs", None)
                    if copy_costs is not None:
                        prepared = copy_costs(w, n)
            if prepared is not None:
                w, self._range, self._nonunit = prepared
            elif not private and type(weights) not in (list, tuple, range):
                # Converting a plain sequence already made an owned array.
                w = w.copy()
            if prepared is None or w.shape != self._col.shape:
                validate_weights(w, len(self._col))
                _check_integer_costs(weights, w, n)
            if w.dtype.kind == "f" and w.dtype.itemsize > 8:
                raise ValueError("At most double precision is supported")
            if w.dtype.kind == "f" and w.dtype.itemsize == 2:
                w = w.astype(np.float32)
            elif not w.dtype.isnative:
                w = w.astype(w.dtype.newbyteorder("="))
            self._weight = w
            if w.dtype == np.uint8 and len(w) and self._range is None:
                self._range = (int(w.min()), int(w.max()))
            if prepared is None and self._range != (1, 1):
                self._nonunit = _nonunit_count(w)
        self._loops = None
        self.nodes = range(n)
        self._index = _RangeIndex(n)
        self._mutation_generation = 0
        self._cost_guard = RLock()
        self._cost_readers = 0
        self._compiled_topology = None
        self._reverse = None
        if preload is False:
            preload = None
        if preload is True:
            preload = "w1"
        if mirrored is not None and private and not self._directed:
            # The COO builder emits both directions. Native bulk loaders
            # have already verified every reverse edge before publication.
            self._loops, self._summary = mirrored
        elif not self._directed:
            checked = False
            if preload is not None:
                verify_for = preload
            if verify_for is not None and len(self._col) >= 1 << 23:
                from ._reciprocal import verify

                checked = verify(self, verify_for)
            if not checked:
                # The owned copy has already counted every non-unit cost
                # and obtained exact bounds for byte costs. A constant column
                # always matches its reverse. Check every arc and diagonal,
                # keeping the original weights for queries and future edits.
                uniform = not self._nonunit or (
                    self._range is not None and self._range[0] == self._range[1]
                )
                self._loops, self._summary = _symmetric(
                    self._row, self._col, None if uniform else self._weight
                )
        if preload is not None:
            from ._preload import preload as stage

            stage(self, preload)

    def __getstate__(self):
        # Pin the column with its metadata, then copy outside the lock.
        # Pickle may call user code long after this method returns.
        with self._read_costs(None, "weight") as snapshot:
            state = vars(snapshot)
            if snapshot._weight is not None:
                state["_weight"] = snapshot._weight.copy()
        # Derived native objects are process-local. A restored graph can
        # reconstruct them lazily from the canonical columns.
        state.pop("_cost_guard", None)
        state.pop("_cost_readers", None)
        state.pop("_centrality_rows", None)
        state.pop("_compiled_topology", None)
        state.pop("_reverse_costs", None)
        state["_reverse"] = None
        return state

    def __setstate__(self, state):
        vars(self).update(state)
        self._cost_guard = RLock()
        self._cost_readers = 0
        if "_nonunit" not in state:
            self._nonunit = _nonunit_count(self._weight)
            self._profile = None
        self._row.flags.writeable = self._col.flags.writeable = False

    def __copy__(self):
        other = type(self).__new__(type(self))
        other.__setstate__(self.__getstate__())
        return other

    def __deepcopy__(self, memo):
        from copy import deepcopy

        other = type(self).__new__(type(self))
        memo[id(self)] = other
        state = self.__getstate__()
        weights = state.pop("_weight")
        other.__setstate__(dict(deepcopy(state, memo), _weight=weights))
        return other

    @property
    def _weight_bytes(self):
        if self._weight is None:
            return 0
        return 1 if self._weight.dtype == np.uint8 else 8

    def _future_weight_bytes(self, changes):
        """Column width after any materialization or widening during W2."""
        width = self._weight_bytes
        if width != 8 and changes:
            for _, values in changes:
                if len(values) and (
                    not width
                    or values.max() > 255
                    or not np.equal(values, np.trunc(values)).all()
                ):
                    return 8
        return width

    def __len__(self):
        return len(self.nodes)

    def __contains__(self, item):
        return item in self._index

    number_of_nodes = __len__
    has_node = __contains__

    def __iter__(self):
        return iter(self.nodes)

    def __repr__(self):
        return (
            f"CSRGraph(nodes={len(self)}, arcs={len(self._col)},"
            f" weighted={self._weight is not None}, directed={self._directed})"
        )

    def is_directed(self):
        return self._directed

    @property
    def _loop_count(self):
        if self._loops is None:
            self._loops = int(_diagonal(self._row, self._col).sum())
        return self._loops

    def nbunch_iter(self, nodes=None):
        if nodes is None:
            return iter(self)
        from easygraph.functions._node_checks import node_bunch

        return node_bunch(self._index, nodes)

    def is_multigraph(self):
        return False

    def number_of_edges(self, u=None, v=None):
        if u is not None or v is not None:
            return int(self.has_edge(u, v))
        if self._directed:
            return len(self._col)
        return (len(self._col) + self._loops) // 2

    def _position(self, u, v):
        i, j = self._index[u], self._index[v]
        row = self._col[self._row[i] : self._row[i + 1]]
        k = int(row.searchsorted(np.int32(j)))
        if k >= len(row) or row[k] != j:
            raise KeyError((u, v))
        return int(self._row[i]) + k

    def neighbors(self, node):
        """Iterate the original labels of outgoing neighbors in CSR order."""
        try:
            i = self._index[node]
        except KeyError:
            from easygraph.classes.graph import _missing_neighbors

            return _missing_neighbors(node)
        row = self._col[self._row[i] : self._row[i + 1]]
        return (self.nodes[j] for j in row)

    def _adjacency(self, incoming=False):
        from easygraph.classes._csr_view import _Adjacency

        def readonly(a):
            # A consumer must not be able to re-enable writes through a row.
            return np.frombuffer(memoryview(a).toreadonly(), dtype=a.dtype)

        with self._cost_guard:
            row, col, weights = self._csr("weight", reverse=incoming)
            costs = None if self._weight is None else readonly(weights)
            return _Adjacency(readonly(row), readonly(col), costs, "weight", True)

    @property
    def adj(self):
        """Read-only outgoing rows. Acquire a fresh view after editing weights."""
        return self._adjacency()

    _adj = adj

    @property
    def pred(self):
        if not self._directed:
            raise AttributeError("An undirected graph has no predecessor view")
        return self._adjacency(incoming=True)

    _pred = pred

    def __getitem__(self, node):
        return self.adj[node]

    @property
    def edges(self):
        """Iterate edges in CSR order without building a list of all attributes."""
        for u, row in self.adj.items():
            for v, data in row.items():
                if self._directed or u <= v:
                    yield u, v, data

    successors = neighbors

    def predecessors(self, node):
        if not self._directed or node not in self:
            return self.neighbors(node)
        i = self._index[node]
        row, col, _ = self._csr(None, reverse=True)
        return iter(memoryview(col[row[i] : row[i + 1]]))

    def all_neighbors(self, node):
        if not self._directed or node not in self:
            return self.neighbors(node)
        from itertools import chain

        return chain(self.neighbors(node), self.predecessors(node))

    def degree_values(self, weight=None, *, incoming=True, outgoing=True):
        """Dense degree totals, counting a loop twice for total degree."""
        from ._csr_metrics import degree_values

        with self._cost_guard:
            return degree_values(self, weight, incoming, outgoing)

    def degree(self, weight="weight"):
        return dict(enumerate(memoryview(self.degree_values(weight))))

    def in_degree(self, weight="weight"):
        return dict(enumerate(memoryview(self.degree_values(weight, outgoing=False))))

    def out_degree(self, weight="weight"):
        return dict(enumerate(memoryview(self.degree_values(weight, incoming=False))))

    def size(self, weight=None):
        if weight != "weight" or self._weight is None:
            return self.number_of_edges()
        with self._cost_guard, np.errstate(over="ignore"):
            total = float(self._weight.sum(dtype=np.float64))
            if self._directed:
                return total
            # The two copies of an undirected edge can overflow even if
            # the sum of the unique weights fits in a float.
            if np.isinf(total):
                return sum(float(data["weight"]) for _, _, data in self.edges)
            if self._loops:
                loops = _diagonal(self._row, self._col, self._weight)
                diagonal = float(loops.sum(dtype=np.float64))
                return diagonal + (total - diagonal) / 2
            return total / 2

    def get_edge_data(self, u, v, default=None):
        """Return the read-only edge attributes, or default for an absent edge."""
        try:
            return self.adj[u][v]
        except (KeyError, TypeError):
            return default

    def has_edge(self, u, v):
        try:
            self._position(u, v)
        except KeyError:
            return False
        return True

    def _changes(self, batch):
        matrix = packed_batch(batch)
        if (matrix or type(batch) in (list, tuple)) and len(batch) >= 64:
            from ._prepared_graph import _native

            patch = getattr(_native(), "_graph_batch_patch", None)
            if patch is not None:
                rows = batch
                if matrix:
                    rows = np.require(
                        batch,
                        dtype=batch.dtype.newbyteorder("="),
                        requirements=("A", "C"),
                    )
                result = patch(self._row, self._col, rows, not self._directed)
                if result is not None:
                    return result
        if not self._directed:
            # Consecutive pairs also give last-write-wins semantics when a
            # batch names the same undirected edge in opposite orientations.
            pairs = []
            for u, v, value in batch:
                pairs.append((u, v, value))
                if u != v:
                    pairs.append((v, u, value))
            batch = pairs
        edits = {}
        limit = (1 << 53) // max(1, len(self))
        for u, v, value in batch:
            try:
                pos = self._position(u, v)
            except KeyError:
                raise ValueError(f"Unknown edge: {(u, v)!r}") from None
            if not isinstance(value, (float, int, np.integer, np.float32, np.float64)):
                raise ValueError("Expected nonnegative real weights")
            if isinstance(value, (int, np.integer)) and int(value) > limit:
                raise ValueError("Integer distance can exceed exact FP64 range")
            if value < 0 or not np.isfinite(float(value)):
                raise ValueError("Expected finite nonnegative weights")
            edits[pos] = float(value)
        return (
            np.fromiter(edits, dtype=np.int32, count=len(edits)),
            np.fromiter(edits.values(), dtype=np.float64, count=len(edits)),
        )

    def save_npz(self, path, *, ids=None):
        """Save this version as a new SciPy-compatible sparse matrix.

        Pass the sorted IDs from from_edgelist or from_npz to store original
        labels. The saved file has no CUDA state, partition or solver output.
        """
        from ._csr_archive import save

        save(self, path, ids)

    def weight_updates(self, sources, targets, weights):
        """Pack three 1-D columns into an owned batch for update_weights, W2 or Q3.

        Use integer vertex positions. Row order is preserved. Edge existence is
        checked when the batch is applied or the workflow is validated.
        """
        from ._weight_updates import from_columns

        return from_columns(sources, targets, weights, len(self))

    def update_weights(self, changes):
        """Validate and apply a batch of (source, destination, weight) tuples."""
        self._apply_changes(*self._changes(changes))

    def _apply_changes(self, positions, values):
        from easygraph._state_tracking import notify

        if not len(positions):
            return
        # Serialize edits to the same column, including the read of the
        # previous non-unit count. Readers can take a version at either
        # end of a save without holding this lock across filesystem I/O.
        with self._cost_guard:
            self._commit_costs(positions, values)
            # notify reads the generation from this graph. Publish the
            # positions before another writer can advance it.
            notify(self, positions, ("weight",))

    def _commit_costs(self, positions, values):
        w = self._weight
        if w is None:
            w = np.ones(len(self._col), dtype=np.float64)
            self._profile = None
        elif w.dtype != np.float64:
            # An integral float may fit the dtype but exceed the distance bound.
            limit = (1 << 53) // max(1, len(self))
            if (
                w.dtype.kind not in "iu"
                or values.max() > min(np.iinfo(w.dtype).max, limit)
                or not np.equal(values, np.trunc(values)).all()
            ):
                w = w.astype(np.float64)
        if w is self._weight and self._cost_readers:
            # Only a concurrent writer needs a private copy. SciPy may
            # still be traversing the old buffer with the GIL released.
            w = w.copy()
        # _changes already resolved duplicate positions and reverse arcs.
        # Account for the old values before assigning the new ones. A
        # round trip to unit costs needs no scan of the untouched arcs.
        count = self._nonunit + _nonunit_count(values)
        if self._nonunit:
            count -= _nonunit_count(w, positions)
        w[positions] = values
        if bool(count) != bool(self._nonunit):
            self._profile = None
        self._nonunit = count
        if self._range is not None:
            if w.dtype == np.uint8:
                # A conservative bound avoids reading all edges after each edit.
                lo, hi = self._range
                self._range = (
                    (min(lo, int(values.min())), max(hi, int(values.max())))
                    if count
                    else (1, 1)
                )
            else:
                self._range = None
                self._profile = None
        self._weight = w
        # Readers of the previous column no longer constrain this one.
        self._cost_readers = 0
        vars(self).pop("_reverse_costs", None)
        cached = getattr(self, "_centrality_rows", None)
        if cached is not None and cached.key is not None:
            del self._centrality_rows
        self._mutation_generation += 1

    def _neighbors(self, i):
        return self._col[self._row[i] : self._row[i + 1]]

    def _values(self, weight):
        if weight is None or self._weight is None:
            return np.broadcast_to(1.0, self._col.shape)
        if weight != "weight":
            raise ValueError("Compact inputs store one column named 'weight'")
        return self._weight

    def _csr(self, weight=None, reverse=False):
        generation = self._mutation_generation
        values = self._values(weight)
        if not reverse or not self._directed:
            return self._row, self._col, values
        from scipy.sparse import csr_matrix

        weighted = weight is not None and self._weight is not None
        cached = getattr(self, "_reverse_costs", None)
        if self._reverse is not None:
            if not weighted:
                return (*self._reverse, values)
            if cached is not None and cached[0] == generation:
                return (*self._reverse, cached[1])
        # Scatter endpoints and costs together. An unweighted reader never
        # expands an FP64 unit vector or retains a permutation of all arcs.
        data = values if weighted else np.broadcast_to(np.uint8(1), self._col.shape)
        matrix = csr_matrix((data, self._col, self._row), shape=(len(self), len(self)))
        incoming = matrix.transpose().tocsr()
        if self._reverse is None:
            incoming.indptr.flags.writeable = incoming.indices.flags.writeable = False
            self._reverse = incoming.indptr, incoming.indices
        if weighted:
            values = incoming.data
            values.flags.writeable = False
            if values.nbytes <= 64 << 20:
                self._reverse_costs = generation, values
        return (*self._reverse, values)

    def _centrality_view(self, build, weight, snapshot=None):
        """Retain at most one small, immutable native layout per graph."""
        if snapshot is None:
            snapshot = self
        with self._cost_guard:
            data = snapshot._weight if weight else None
            key = snapshot._mutation_generation if data is not None else None
            cached = getattr(self, "_centrality_rows", None)
        if cached is not None and cached.key == key:
            return cached.view
        view = build(self._row, self._col, data, self._directed)
        size = self._row.nbytes + self._col.nbytes
        if data is not None:
            size += 8 * self._col.size
        if view is not None and size <= _HOST_ROWS_LIMIT:
            with self._cost_guard:
                if key is None or key == self._mutation_generation:
                    self._centrality_rows = _HostRows(key, view, size)
        return view

    def _workflow_view(self, weight, *, rank=False, snapshot=None):
        """Share an immutable host snapshot, subject to the centrality cache limit."""
        if snapshot is None:
            snapshot = self
        # At most one int32 index plus one double per arc. Allow for
        # offsets, sinks and a permutation or reciprocal degrees. Reserve
        # 256 bytes for the final offset and the 49 int32 slice boundaries.
        extra = 256 + 12 * (self._col.size + len(self)) if rank else 0
        if not weight:
            cached = getattr(self, "_centrality_rows", None)
            if cached is not None and cached.size + extra <= _HOST_ROWS_LIMIT:
                if hasattr(cached.view, "weak_labels"):
                    return cached.view
        size = self._row.nbytes + self._col.nbytes + extra
        if weight and snapshot._weight is not None:
            size += 8 * self._col.size
        if size > _HOST_ROWS_LIMIT:
            return None
        from ._prepared_graph import _native

        native = _native()
        if not hasattr(getattr(native, "_CentralityRows", None), "weak_labels"):
            return None
        return self._centrality_view(native._graph_centrality_csr, weight, snapshot)

    def _host_transition(self, view, weighted):
        cached = getattr(self, "_centrality_rows", None)
        if cached is None or cached.view is not view:
            return view.transition(weighted)
        retained = cached.rank
        if retained is not None and retained[0] == weighted:
            return retained[1]
        walk = view.transition(weighted)
        cached.rank = (weighted, walk)
        return walk

    def _probabilities(self, weights):
        """Normalize one contiguous column and keep the original CSR index."""
        if weights.dtype == np.uint8 and len(weights) >= (1 << 18):
            from ._prepared_graph import _native

            build = getattr(_native(), "_graph_byte_probabilities", None)
            if build is not None:
                result = build(self._row, weights)
                if result is not None:
                    return result
        n = len(self)
        data = np.array(weights, dtype=np.float64, copy=True, order="C")
        starts = self._row[:-1]
        present = starts != self._row[1:]
        sums = np.zeros(n)
        with np.errstate(over="ignore"):
            sums[present] = np.add.reduceat(data, starts[present])
        for i in np.flatnonzero(np.isinf(sums)):
            row = data[starts[i] : self._row[i + 1]]
            row /= row.max()
            sums[i] = row.sum()
        dangling = sums == 0
        sums[dangling] = 1
        # Keep both row and edge scratch bounded, even when a
        # single hub has millions of neighbors.
        lo = 0
        while lo < n:
            start = int(self._row[lo])
            stop = min(len(weights), start + (1 << 20))
            hi = min(
                lo + (1 << 18),
                int(self._row.searchsorted(np.int32(stop), side="right")) - 1,
            )
            if hi <= lo:
                hi = lo + 1
                data[start : self._row[hi]] /= sums[lo]
            else:
                counts = np.diff(self._row[lo : hi + 1])
                data[start : self._row[hi]] /= np.repeat(sums[lo:hi], counts)
            lo = hi
        return data, dangling

    @contextmanager
    def _read_costs(self, op, weight):
        """Keep one column stable. Only serialization can publish an older version."""
        if weight is None:
            yield self
            return
        # Pin references only. Every pass, including delayed adjacency reads,
        # must use the same column even after a writer has detached it.
        snapshot = object.__new__(CSRGraph)
        with self._cost_guard:
            snapshot.__dict__ = vars(self).copy()
            self._cost_readers += 1
        try:
            yield snapshot
        finally:
            with self._cost_guard:
                changed = snapshot._mutation_generation != self._mutation_generation
                if not changed:
                    self._cost_readers -= 1
                    # Host metrics may have built incoming rows on the snapshot.
                    if self._loops is None:
                        self._loops = snapshot._loops
                    if self._reverse is None:
                        self._reverse = snapshot._reverse
                    if "_reverse_costs" in vars(snapshot):
                        self._reverse_costs = snapshot._reverse_costs
        if changed and op is not None:
            raise RuntimeError(f"Graph changed during {op} execution")

    def _cpu(self, op, params, dense):
        weight = params.get("weight")
        if weight not in (None, "weight"):
            raise ValueError("Compact inputs store one column named 'weight'")
        workers = params.get("n_workers")
        if workers is not None:
            from easygraph.functions.centrality._host import worker_limit

            workers = worker_limit(workers)
        with self._read_costs(op, weight) as snapshot:
            return self._host_query(op, params, dense, workers, snapshot)

    def _host_query(self, op, params, dense, workers, snapshot):
        generation = snapshot._mutation_generation
        n = len(self)
        weight = params.get("weight")
        if op in ("bc", "closeness"):
            from ._prepared_graph import _native

            build = getattr(_native(), "_graph_centrality_csr", None)
            if build is not None:
                view = self._centrality_view(build, weight, snapshot)
                if view is not None:
                    from easygraph.functions.centrality._host import evaluate

                    values = evaluate(
                        self,
                        view,
                        params.get("sources"),
                        op == "bc",
                        params.get("normalized", True),
                        params.get("endpoints", False),
                        workers,
                        dense,
                    )
                    if generation != self._mutation_generation:
                        raise RuntimeError("Graph changed during centrality execution")
                    if values is not None:
                        return values
        if op not in (
            "pr",
            "wcc",
            "scc",
            "bfs",
            "sssp",
            "bellman_ford",
            "dijkstra",
            "closeness",
        ):
            from ._csr_metrics import host_metrics

            return host_metrics(snapshot, op, params, dense)
        if op == "bfs" or snapshot._weight is None:
            weight = None
        view = None
        if op == "pr":
            alpha = params.get("alpha", 0.85)
            from easygraph.analysis import _iteration_policy

            limit, tol, lazy = _iteration_policy(
                n, alpha, params.get("max_iter"), params.get("tol")
            )
            if limit <= (1 << 31) - 1:
                view = self._workflow_view(weight, rank=True, snapshot=snapshot)
        elif op != "closeness":
            view = self._workflow_view(weight, snapshot=snapshot)
            if op == "scc" and not hasattr(view, "strong_labels"):
                view = None
        if view is None:
            from scipy.sparse import csgraph
            from scipy.sparse import csr_matrix

            w = snapshot._values(weight)
            scale = 1.0
            exact = None
            if (
                op == "closeness"
                and weight is not None
                and n > 2
                and w.dtype == np.float64
            ):
                # Preserve Dijkstra's infinity sentinel. A row sums at most
                # n-1 paths of n-1 edges. Change units exactly, once per query.
                limit = sys.float_info.max / n / n
                peak = float(w.max(initial=0))
                if peak > limit:
                    from math import frexp

                    scale = 2.0 ** (frexp(limit / peak)[1] - 1)
                    try:
                        with np.errstate(under="raise"):
                            w = w * scale
                    except FloatingPointError:
                        # No common FP64 scale preserves both extremes.
                        from easygraph.functions.centrality.closeness import (
                            _exact_closeness,
                        )

                        from ._csr_metrics import _Reference

                        exact = _Reference(snapshot)
            a = csr_matrix((w, self._col, self._row), shape=(n, n))
        if op in ("wcc", "scc"):
            if view is not None:
                labels = view.strong_labels() if op == "scc" else view.weak_labels()
                if dense:
                    return labels
            else:
                _, labels = csgraph.connected_components(
                    a,
                    directed=self._directed,
                    connection="strong" if op == "scc" else "weak",
                )
                if dense:
                    roots = np.full(n, n, dtype=np.int32)
                    np.minimum.at(roots, labels, np.arange(n, dtype=np.int32))
                    return roots[labels]
            groups = {}
            for i, k in enumerate(labels):
                groups.setdefault(int(k), set()).add(i)
            return iter(groups.values())
        if op == "pr":
            if view is not None:
                walk = self._host_transition(view, weight is not None)
                x = walk.dense(alpha, limit, tol, lazy)
                if generation != self._mutation_generation:
                    raise RuntimeError("Graph changed during PageRank execution")
                return x if dense else dict(enumerate(memoryview(x)))
            x = np.full(n, 1.0 / max(1, n))
            if n:
                if weight is None:
                    degree = np.diff(self._row)
                    dangling = degree == 0
                    degree[dangling] = 1
                    # Scale by outdegree without materializing an arc vector.
                    transition = a.T
                else:
                    # Normalize the matrix instead of the rank vector. A
                    # finite row may sum to infinity, and subnormal weights
                    # need direct division instead of multiplication by 1/sum.
                    data, dangling = self._probabilities(w)
                    transition = csr_matrix(
                        (data, self._col, self._row), shape=(n, n), copy=False
                    ).T
                threshold = tol * n
                for _ in range(limit):
                    y = (
                        alpha * (transition @ (x / degree if weight is None else x))
                        + (1 - alpha + alpha * x[dangling].sum()) / n
                    )
                    diff = np.abs(y - x).sum() if threshold else 0
                    x = (x + y) * 0.5 if lazy else y
                    if diff < threshold:
                        break
                x /= x.sum()
            return x if dense else dict(enumerate(memoryview(x)))
        if op == "closeness":
            sources = params.get("sources")
            if sources is None:
                sources = self.nodes

            def score(source):
                if exact is not None:
                    return _exact_closeness(exact, source, weight, n)
                dist = csgraph.dijkstra(
                    a,
                    directed=True,
                    indices=self._index[source],
                    unweighted=weight is None,
                )
                if weight is not None and generation != self._mutation_generation:
                    raise RuntimeError("Graph changed during centrality execution")
                finite = dist[np.isfinite(dist)]
                total = float(finite.sum())
                if not total:
                    return 0.0
                return ((len(finite) - 1) ** 2 / (n - 1)) * scale / total

            if workers is not None and workers > 1 and len(sources) > 1:
                from concurrent.futures import ThreadPoolExecutor

                # A future per source can dwarf the result on large inputs.
                # Submit at most one disjoint output stripe per worker.
                result = np.empty(len(sources), dtype=np.float64)
                batches = min(workers, len(sources))

                def stripe(start):
                    for i in range(start, len(sources), batches):
                        result[i] = score(sources[i])

                with ThreadPoolExecutor(max_workers=batches) as executor:
                    tuple(executor.map(stripe, range(batches)))
            else:
                result = np.fromiter(
                    map(score, sources), dtype=np.float64, count=len(sources)
                )
            return result if dense else result.tolist()
        single = op in ("bfs", "dijkstra")
        sources = (
            [params["source"]] if single else list(dict.fromkeys(params["sources"]))
        )
        if not sources:
            return np.empty((0, n)) if dense else {}
        if dense and not single and hasattr(view, "distance_rows"):
            # Allocate the final matrix once, sharing a frontier across rows.
            ids = [self._index[s] for s in sources]
            result = view.distance_rows(ids, weight is not None)
            if generation != self._mutation_generation:
                raise RuntimeError("Graph changed during path execution")
            return result
        check_generation = view is not None or weight is not None
        result = np.empty((len(sources), n)) if dense and len(sources) > 1 else {}
        for row, s in enumerate(sources):
            i = self._index[s]
            if view is not None:
                dist = view.distances(i, weight is not None, op == "bfs")
            else:
                dist = csgraph.dijkstra(
                    a, directed=True, indices=i, unweighted=weight is None
                )
            if check_generation and generation != self._mutation_generation:
                raise RuntimeError("Graph changed during path execution")
            if not dense:
                missing = -1 if view is not None and op == "bfs" else np.inf
                dist = {
                    v: int(x) if op == "bfs" else x
                    for v, x in enumerate(memoryview(dist))
                    if x != missing
                }
            elif op == "bfs" and view is None:
                dist = np.where(np.isfinite(dist), dist, -1).astype(np.int32)
            if single:
                return dist
            if dense and len(sources) == 1:
                return np.asarray(dist).reshape(1, n)
            result[row if dense else s] = dist
            del dist
        return result

    def prepare(
        self, *, devices=(0,), graph_id=None, projection="stored", partition="vertices"
    ):
        """Create a native Session input in memory without partition files."""
        from ._memory import prepare

        return prepare(
            self,
            devices=devices,
            graph_id=graph_id,
            projection=projection,
            partition=partition,
        )

    def write_partitions(
        self,
        directory,
        *,
        devices=(0,),
        graph_id=None,
        projection="stored",
        partition="vertices",
        weight_storage="float64",
    ):
        """Write a native session manifest. For exact costs in [0,255],
        weight_storage="uint8" saves seven disk bytes per arc. This never
        changes the native weight type, signatures or update precision.
        """
        from .io import write_partitioned_csr

        return write_partitioned_csr(
            self,
            directory,
            weight_storage=weight_storage,
            devices=devices,
            graph_id=graph_id,
            projection=projection,
            partition=partition,
        )

    def run(self, sequence="w1", **options):
        """Execute a graph workload. Compact inputs default to array returns."""
        if (
            __package__ + "._pipeline" not in sys.modules
            and len(self._col) >= 1 << 18
            and hasattr(sys.modules.get("cpp_easygraph"), "_CompactWorkflow")
        ):
            from ._csr_files import _prepare_graph_runtime

            _prepare_graph_runtime(options)
        from ._pipeline import run

        options.setdefault("output", "array")
        return run(self, sequence, **options)


def from_csr(
    offsets,
    indices=None,
    weights=None,
    *,
    directed=True,
    preload=None,
    file_format=None,
):
    """Copy a canonical square SciPy CSR or zero-based CSR arrays.

    Directed input is the default. For directed=False, provide symmetric
    rows with equal reverse weights. Each loop appears once. Updating an
    undirected edge changes both stored directions atomically.

    A sparse matrix supplies its data column unless weights are passed.
    The usual unweighted operators ignore that column. Explicit zeros
    represent real zero-cost arcs. By default the function preserves input
    order and does not initialize CUDA.

    In an active GPU scope, preload="bfs" (or another supported preload
    sequence) also stages the requested layouts. True uses W1. Large
    undirected inputs can use the uploaded copy for reverse-edge checks.
    The check finishes before the graph becomes available to the caller.

    For local paths set file_format="npy" for one NumPy vector per file
    or "raw" for little-endian int32 offsets and indices with uint8 costs.
    """
    if file_format is not None:
        from ._csr_files import columns

        return CSRGraph._from_owned(
            *columns(offsets, indices, weights, file_format),
            directed=directed,
            preload=preload,
        )
    if indices is None:
        matrix = offsets
        if (
            getattr(matrix, "format", None) != "csr"
            or len(matrix.shape) != 2
            or matrix.shape[0] != matrix.shape[1]
        ):
            raise ValueError("Supply a square CSR matrix or both offsets and indices")
        offsets, indices = matrix.indptr, matrix.indices
        if weights is None:
            weights = matrix.data
            if weights.dtype.kind == "b":
                weights = _csr_weights(weights, indices.size).astype(np.uint8)
    return CSRGraph(offsets, indices, weights, directed=directed, preload=preload)


def public_query(graph, operation, params):
    """Use the existing CSR backend even outside an explicit GPU session."""
    from ._operations import validate_output

    op = {"pagerank": "pr", "weak_wcc": "wcc"}.get(operation, operation)
    target = params.pop("target", None)
    validate_output(graph, op, params, "python")
    if target is None:
        return _ENTRIES[op](graph, **params)

    # Settled prefixes read the costs again to break ties in neighbor order.
    from ._csr_metrics import _Reference
    from ._path_output import ordered_neighbors
    from ._path_output import settled_prefix

    weight = params.get("weight")
    with graph._read_costs(op, weight) as snapshot:
        rows = _ENTRIES[op](graph, **params)
        if (
            weight is not None
            and snapshot._mutation_generation != graph._mutation_generation
        ):
            raise RuntimeError(f"Graph changed during {op} execution")
        if op == "bellman_ford":
            return {
                s: {target: r[target]} if target in r else r for s, r in rows.items()
            }
        neighbors = ordered_neighbors(_Reference(snapshot), weight)

        def prefix(s, row):
            return settled_prefix(s, target, lambda v: row.get(v, np.inf), neighbors)

        if "source" in params:
            return prefix(params["source"], rows)
        return {s: prefix(s, row) for s, row in rows.items()}


def _entry(op, contract):
    """Bind the same limited call signatures without importing the legacy API.

    Both mutable and compact inputs enter the same cooperative dispatcher.
    The CPU fallback reuses native rows when available and otherwise uses
    SciPy. Neither path expands compact inputs into adjacency dictionaries.
    """
    from inspect import signature

    from easygraph._gpu_operators import call_binder

    sig = signature(contract)
    bind = call_binder(sig)
    name = {"pr": "pagerank", "wcc": "weak_wcc"}.get(op, op)

    def submit(G, **params):
        from . import _cooperative as engine

        dispatch_name = "wcc" if op == "wcc" and not G.is_directed() else name
        value = engine.dispatch(dispatch_name, bind, (G,), params)
        if value is engine._UNHANDLED or value is engine._CPU_FALLBACK:
            _, values = bind((G,), params)
            if engine.current() is None or engine.is_gpu_suspended():
                return G._cpu(op, values, engine._array_output.get())
            return engine.fallback(
                op, lambda: G._cpu(op, values, engine._array_output.get())
            )
        return value

    submit.__signature__ = sig
    return submit


_ENTRIES = {
    "bfs": _entry("bfs", lambda G, source, target=None: None),
    "dijkstra": _entry(
        "dijkstra", lambda G, source, weight="weight", target=None: None
    ),
    "sssp": _entry("sssp", lambda G, sources, weight="weight", target=None: None),
    "pr": _entry(
        "pr", lambda G, alpha=0.85, weight=None, max_iter=None, tol=None: None
    ),
    "wcc": _entry("wcc", lambda G: None),
    "scc": _entry("scc", lambda G: None),
    "bellman_ford": _entry(
        "bellman_ford", lambda G, sources, weight="weight", target=None: None
    ),
    "lcc": _entry("lcc", lambda G, nodes=None, weight=None, n_workers=None: None),
    "kcore": _entry("kcore", lambda G: None),
    "bc": _entry(
        "bc",
        lambda G, weight=None, sources=None, normalized=True, endpoints=False, n_workers=None: None,
    ),
    "closeness": _entry(
        "closeness", lambda G, weight=None, sources=None, n_workers=None: None
    ),
    "mst": _entry(
        "mst", lambda G, weight="weight", algorithm="kruskal", ignore_nan=False: None
    ),
    "ego_metrics": _entry(
        "ego_metrics", lambda G, nodes=None, weight=None, *, metrics=None: None
    ),
    **{
        op: _entry(op, lambda G, nodes=None, weight=None, n_workers=None: None)
        for op in EGO_NAMES
    },
}
