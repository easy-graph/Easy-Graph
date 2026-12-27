"""Private producer ownership transfer with the final demand-state semantics.

Ordinary caller-owned CSRInput remains copied/validated by DemandCSRStore. The
private producer alone can hand over its newly allocated, validated immutable
CSR arrays once. Every producer copy and validation is charged by the replay.
"""
from time import perf_counter

import numpy as np

from easygraph.gpu._arena.canonical_csr_v4 import prepare
from easygraph.gpu._arena.input_hotpath.csr_session_v4 import DemandCSRSession
from easygraph.gpu._arena.input_hotpath.csr_session_v4 import DemandCSRStore
from easygraph.gpu._arena.trace_backends import EGGPUAdapter
from easygraph.gpu._arena.weighted_host_v1 import SegmentedDemandState


_PRODUCER = object()


class _ProducedCSR:
    """Internal single-consumer capability, never accepted from public arrays."""

    __slots__ = ("_arrays",)

    def __init__(self, seal, arrays):
        if seal is not _PRODUCER:
            raise TypeError("Only the private producer can issue this capability")
        self._arrays = arrays

    def _consume(self):
        if self._arrays is None:
            raise RuntimeError("CSR ownership has already been transferred")
        arrays = self._arrays
        self._arrays = None
        return arrays


def _coo_arrays(nodes, edges, weights):
    """Own the labels once, even if the ordered producer declines the input."""
    nodes, edges, weights = np.asarray(nodes), np.asarray(edges), np.asarray(weights)
    if nodes.ndim != 1 or nodes.dtype.kind not in "iu":
        raise ValueError("Integer node labels required")
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("Integer endpoint pairs required")
    for array in (nodes, edges):
        if array.dtype.kind == "u" and array.size and int(array.max()) >= 1 << 63:
            raise ValueError("Label exceeds int64 domain")
    if len(nodes) >= 1 << 31 or len(edges) >= 1 << 31:
        raise ValueError("Signed int32 CSR capacity required")
    if np.iscomplexobj(weights):
        raise ValueError("Real weights required")
    if weights.shape != (len(edges),):
        raise ValueError("One weight per edge required")
    return nodes.astype(np.int64, copy=True), edges, weights


def _portable_csr(owned_nodes, edges, owned_weights, started, scan_seconds=0.0):
    if not np.isfinite(owned_weights).all() or np.any(owned_weights < 0):
        raise ValueError("Finite nonnegative weights required")
    ownership_prefix = perf_counter() - started - scan_seconds
    if not len(owned_nodes):
        if len(edges):
            raise ValueError("Edges outside empty node domain")
        row, col = np.zeros(1, np.int32), np.empty(0, np.int32)
        values = owned_weights
        profile = dict(
            mapping="empty_domain",
            input_sorted_unique=True,
            sorting_performed=False,
            stages={},
            total_seconds=0.0,
        )
    else:
        arrays, _, profile = prepare(owned_nodes, edges, owned_weights, "eggpu")
        row, col = arrays["offsets"].view(np.int32), arrays["indices"].view(np.int32)
        values = arrays["weights"]
        # Mark both owning arrays and their dtype views readonly.
        arrays["offsets"].flags.writeable = False
        arrays["indices"].flags.writeable = False
    for array in (owned_nodes, owned_weights, row, col, values):
        array.flags.writeable = False
    certificate = _ProducedCSR(_PRODUCER, (owned_nodes, row, col, values))
    profile = dict(
        profile,
        ownership_validation_copy_seconds=ownership_prefix,
        producer_total_seconds=perf_counter() - started,
        transfer_payload_bytes=row.nbytes + col.nbytes,
        contract=(
            "Private newly produced canonical CSR ownership; caller nodes/weights"
            " copied, endpoints validated, every cost charged."
        ),
    )
    return owned_nodes, certificate, profile


def _produce(nodes, edges, weights):
    started = perf_counter()
    owned_nodes, edges, weights = _coo_arrays(nodes, edges, weights)
    owned_weights = np.array(weights, dtype=np.float64, copy=True)
    return _portable_csr(owned_nodes, edges, owned_weights, started)


def _prepare_owned(data, produce):
    """Common loaded COO -> private prepared state; all costs belong to caller."""
    prepared, profiles = {}, {}
    for name, item in data.items():
        nodes, certificate, profile = produce(
            item["nodes"], item["edges"], item["weights"]
        )
        prepared[name] = dict(nodes=nodes, edges=certificate, weights=None)
        profiles[name] = profile
    return prepared, profiles


def prepare_owned(data):
    return _prepare_owned(data, _produce)


class OwnedCSRStore(DemandCSRStore):
    _state_type = SegmentedDemandState

    def _input(self, nodes, edges, weights):
        if not isinstance(edges, _ProducedCSR):
            return super()._input(nodes, edges, weights)
        if weights is not None:
            raise ValueError("A private CSR capability carries its own weights")
        started = perf_counter()
        try:
            owned_nodes, row, col, values = edges._consume()
            if nodes is not None and nodes is not owned_nodes:
                raise ValueError("Private producer node identity mismatch")
            result = self._prepare_csr(owned_nodes, row, col, values, started)
            self.cold_count["private_owned_csr_admissions"] += 1
            self.cold_count["private_owned_csr_transferred_payload_bytes"] += (
                row.nbytes + col.nbytes
            )
            return result
        finally:
            self.cold_count["private_owned_csr_admission_seconds"] += (
                perf_counter() - started
            )


class OwnedCSRSession(DemandCSRSession):
    """Final session constructor with only its host-store factory substituted."""

    _csr_store = OwnedCSRStore


class OwnedCandidateAdapter(EGGPUAdapter):
    def __init__(self, data, *, budget_bytes, **kwargs):
        from easygraph.gpu._arena.bulk_assign import assignment_session
        from easygraph.gpu._arena.connectivity import ConnectivityExecutor
        from easygraph.gpu._arena.connectivity import connectivity_session
        from easygraph.gpu._arena.kernel_pr_v4 import HybridRowsExecutor
        from easygraph.gpu._arena.kernel_sssp_v4 import SparseCooperativeSSSP
        from easygraph.gpu._arena.public_session_release import PublicExecutor

        self.nodes = {k: v["nodes"] for k, v in data.items()}
        cls = assignment_session(connectivity_session(OwnedCSRSession))
        inputs = [
            dict(name=k, nodes=v["nodes"], edges=v["edges"], weights=v["weights"])
            for k, v in data.items()
        ]
        self.session = cls(
            inputs,
            budget_bytes,
            4 << 20,
            "ordinary",
            None,
            host_producer="shared",
            host_index_budget_bytes=0,
            change_budget_bytes=8 << 20,
        )
        self.session.executor = ConnectivityExecutor(
            HybridRowsExecutor(PublicExecutor(self.session.executor.base))
        )
        self.session.native_sssp = SparseCooperativeSSSP(self.session.native_sssp)
        self.candidate, self.last = True, {}
