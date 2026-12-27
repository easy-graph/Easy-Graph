"""Native outgoing CSR admission without rebuilding its outgoing CSR.

Initial CSR is copied and validated inside register().  The outgoing layout is
published directly; an incoming layout and immutable journal authority are
produced once.  All later mutation, budgeting, recovery and kernels are inherited.
"""
import weakref

from dataclasses import dataclass
from functools import partial
from time import perf_counter

import numpy as np

from easygraph.gpu._arena.replacement import ReplacementSession
from easygraph.gpu._arena.retained_node_map import ImmutableNodeDomain
from easygraph.gpu._arena.round2_topology.gpu_adapter import PreparedState
from easygraph.gpu._arena.round2_topology.state import Direction
from easygraph.gpu._arena.round7_recovery.host_authority_v2 import IndexedEdgeMap
from easygraph.gpu._arena.round8_cold.authority import ColdPreparation
from easygraph.gpu._arena.round8_columns.authority import Store
from easygraph.gpu._arena.round8_columns.session import PacketPrice
from easygraph.gpu._arena.round8_lazy.session import LazySession
from easygraph.gpu._arena.round8_startup.session import StartupTransferKernels


@dataclass(frozen=True)
class CSRInput:
    """Outgoing row offsets and destination positions in the supplied node order."""

    row: np.ndarray
    col: np.ndarray


def _owned_indices(array):
    # A wide integer can wrap to a valid position when narrowed to int32.
    if array.size and not np.can_cast(array.dtype, np.int32):
        if int(array.max()) >= 1 << 31 or int(array.min()) < -(1 << 31):
            raise ValueError("CSR indices must fit signed int32")
    return array.astype(np.int32, copy=True)


def _owned_csr(nodes, edges, weights):
    nodes = np.asarray(nodes)
    row, col = np.asarray(edges.row), np.asarray(edges.col)
    # Weight conversion can call user code that edits any of the input arrays.
    if weights is not None:
        if np.iscomplexobj(weights):
            raise ValueError("Real weights required")
        weights = np.array(weights, dtype=np.float64, copy=True)
    if nodes.ndim != 1 or nodes.dtype.kind not in "iu":
        raise ValueError("Sorted integer node labels required")
    n = len(nodes)
    if n >= 1 << 31:
        raise ValueError("Node positions must fit signed int32")
    if nodes.dtype.kind == "u" and nodes.size and int(nodes.max()) >= 1 << 63:
        raise ValueError("Node label exceeds int64")
    nodes = nodes.astype(np.int64, copy=True)
    if np.any(nodes[1:] <= nodes[:-1]):
        raise ValueError("Sorted unique int64 node labels required")
    if (
        row.ndim != 1
        or col.ndim != 1
        or row.dtype.kind not in "iu"
        or col.dtype.kind not in "iu"
    ):
        raise ValueError("Integer CSR row/column arrays required")
    m = len(col)
    if m >= 1 << 31 or len(row) != n + 1:
        raise ValueError("Invalid CSR row offsets")
    if weights is None:
        weights = np.ones(m, np.float64)
    elif (
        weights.shape != (m,) or not np.all(np.isfinite(weights)) or np.any(weights < 0)
    ):
        raise ValueError("Finite nonnegative edge weights required")
    row = _owned_indices(row)
    if int(row[0]) != 0 or int(row[-1]) != m or np.any(row[1:] < row[:-1]):
        raise ValueError("Invalid CSR row offsets")
    col = _owned_indices(col)
    if m and (int(col.min()) < 0 or int(col.max()) >= n):
        raise ValueError("CSR destination outside node domain")
    return nodes, row, col, weights


def _canonical(row, col):
    # Compare adjacent columns only within rows. Repeated offsets are isolates.
    if len(col) < 2:
        return True
    invalid = np.empty(len(col) + 1, dtype=bool)
    np.less_equal(col[1:], col[:-1], out=invalid[1:-1])
    # Validated offsets include both 0 and m, so no boundary copy is needed.
    invalid[row] = False
    return not invalid.any()


def _pairs(nodes, src, col):
    pairs = np.empty((len(col), 2), np.int64)
    pairs[:, 0] = nodes[src]
    pairs[:, 1] = nodes[col]
    return pairs


class CSRPreparation(ColdPreparation):
    def __init__(self, authority, labels, nodes, state):
        super().__init__(authority, labels, nodes, None)
        self.state = state

    @property
    def payload_bytes(self):
        if self.state is None:
            return 0
        state = self.state
        arrays = [
            state.nodes,
            state.outgoing.row,
            state.outgoing.col,
            state.outgoing.ids,
            state.incoming.row,
            state.incoming.col,
            state.incoming.ids,
            state.values,
            state.in_weight,
            state.sums,
            state.degree,
        ]
        return sum(x.nbytes for x in {id(x): x for x in arrays}.values())

    def release(self):
        self.state = None
        super().release()


class CSRStore(Store):
    _csr_timer = "csr_input_seconds"

    def _input(self, nodes, edges, weights):
        if not isinstance(edges, CSRInput):
            return super()._input(nodes, edges, weights)
        started = perf_counter()
        fallback = None
        try:
            nodes, row, col, values = _owned_csr(nodes, edges, weights)
            if not _canonical(row, col):
                # Private CSRInput retains the stable COO duplicate fold.
                fallback = perf_counter()
                self.cold_count["csr_noncanonical_fallbacks"] += 1
                src = np.repeat(np.arange(len(nodes), dtype=np.int32), np.diff(row))
                return super()._input(nodes, _pairs(nodes, src, col), values)
            result = self._prepare_csr(nodes, row, col, values, started)
            self.cold_count["csr_direct_admissions"] += 1
            return result
        finally:
            finished = perf_counter()
            self.cold_count[self._csr_timer] += finished - started
            if fallback is not None and self._csr_timer != "csr_input_seconds":
                self.cold_count["csr_input_seconds"] += finished - fallback

    @staticmethod
    def _domain(labels):
        return ImmutableNodeDomain(labels, {v: i for i, v in enumerate(labels)})

    @staticmethod
    def _incoming(outgoing, src, n):
        order = np.argsort(outgoing.col, kind="stable").astype(np.int32)
        row = np.r_[0, np.cumsum(np.bincount(outgoing.col, minlength=n))].astype(
            np.int32
        )
        return Direction(row, src[order], order)

    def _prepare_csr(self, nodes, row, col, values, started):
        n, m = len(nodes), len(col)
        counts = np.diff(row)
        src = np.repeat(np.arange(n, dtype=np.int32), counts)
        pairs = _pairs(nodes, src, col)
        base = IndexedEdgeMap(pairs, values)
        labels = tuple(nodes.tolist())
        state = PreparedState.__new__(PreparedState)
        state.nodes, state.domain = nodes, self._domain(labels)
        state.m, state.capacity = m, max(1, 2 * m)
        state.values = np.empty(state.capacity, np.float64)
        state.values[:m] = values
        state.outgoing = Direction(row, col, np.arange(m, dtype=np.int32))
        state.incoming = self._incoming(state.outgoing, src, n)
        state.in_weight = values[state.incoming.ids]
        state.degree = counts.astype(np.float64)
        state.sums = np.bincount(src, weights=values, minlength=n).astype(
            np.float64, copy=False
        )
        state.graph, state.version, state.readers = None, 0, 0
        state.initialization_seconds = perf_counter() - started
        self._cold_frames[-1] = CSRPreparation(weakref.ref(base), labels, nodes, state)
        self.cold_count["csr_outgoing_rebuilds_avoided"] += 1
        self.cold_count["csr_persistent_authority_pair_bytes"] += pairs.nbytes
        self._cold_observe()
        return labels, frozenset(labels), base

    def _materialize(self, ref, nodes, edges, previous, changes, version):
        prep = self._cold_frames[-1] if self._cold_frames else None
        if not isinstance(prep, CSRPreparation) or not prep.matches(
            nodes, edges, previous, changes, version
        ):
            return super()._materialize(ref, nodes, edges, previous, changes, version)
        self._remove_certificate(ref)
        state = prep.state
        state._r8_authority = weakref.ref(edges)
        prep.consumed = True
        self.cold_count["csr_prepared_publications"] += 1
        self.cold_last_identity = dict(
            authority=id(edges),
            labels=id(nodes),
            prepared_nodes=id(state.nodes),
            published_nodes=id(state.nodes),
            shared_domain_labels=state.domain.nodes is nodes,
            consumed_once=True,
        )
        prep.release()
        self._cold_observe()
        return state


class CSRSession(ReplacementSession):
    """Same typed-session API; each input may use COO or CSRInput in 'edges'."""

    _csr_store = CSRStore

    def __init__(
        self,
        *args,
        lazy_module=True,
        change_budget_bytes=8 << 20,
        input_lut_budget_bytes=8 << 20,
        packed_input_sort=True,
        **kwargs,
    ):
        kernels = StartupTransferKernels("nvrtc", "demand")
        factory = partial(
            self._csr_store,
            change_budget_bytes=change_budget_bytes,
            input_lut_budget_bytes=input_lut_budget_bytes,
            packed_input_sort=packed_input_sort,
        )
        LazySession.__init__(
            self, *args, lazy_module=lazy_module, store_factory=factory, **kwargs
        )
        self.fast_input = True
        self.input_lut_budget_bytes = input_lut_budget_bytes
        self.packed_input_sort = packed_input_sort
        self.packet_price = PacketPrice()
        self.transfer_kernels = kernels
