"""Owned canonical COO -> CSR without a materialized dense endpoint table.

The fast path validates original labels, edge order and weights while copying
into fresh CSR arrays. Noncanonical edge order uses the existing sorting path.
No public caller array is adopted, mutated, or certified without validation.
"""
from time import perf_counter

import numpy as np

from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import _PRODUCER
from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import _coo_arrays
from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import _portable_csr
from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import _prepare_owned
from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import _ProducedCSR
from easygraph.gpu._prepared_graph import _native


def _produce(nodes, edges, weights):
    started = perf_counter()
    owned_nodes, edges, weights = _coo_arrays(nodes, edges, weights)
    borrowed = weights.dtype == np.float64
    if not borrowed:
        weights = np.array(weights, dtype=np.float64, copy=True)
    # The optional extension has no JIT startup or runtime dependency.
    # It declines unordered pairs and unsupported layouts. In either case
    # the portable builder owns, validates and sorts the original input.
    collect = getattr(_native(), "_graph_ordered_rows", None)
    scan_seconds = 0.0
    result = None
    if collect is not None and len(owned_nodes) and edges.dtype.kind == "i":
        validation_setup = perf_counter() - started
        scan_started = perf_counter()
        result = collect(owned_nodes, edges, weights)
        scan_seconds = perf_counter() - scan_started
    if result is None:
        # The conversion above already owns its buffer. Copy borrowed FP64 input.
        if borrowed:
            weights = weights.copy()
        answer = _portable_csr(owned_nodes, edges, weights, started, scan_seconds)
        answer[2]["fused_fallback_scan_seconds"] = scan_seconds
        return answer
    row, col, values, lookup_bytes = result
    contiguous = lookup_bytes == 0
    for array in (owned_nodes, row, col, values):
        array.flags.writeable = False
    certificate = _ProducedCSR(_PRODUCER, (owned_nodes, row, col, values))
    profile = dict(
        mapping="fused_contiguous" if contiguous else "fused_bounded_lookup",
        input_sorted_unique=True,
        sorting_performed=False,
        validation_setup_seconds=validation_setup,
        fused_validation_copy_build_seconds=scan_seconds,
        lookup_temporary_bytes=lookup_bytes,
        dense_endpoint_temporary_bytes=0,
        producer_total_seconds=perf_counter() - started,
        transfer_payload_bytes=row.nbytes + col.nbytes,
        contract=(
            "Original caller COO to newly owned validated CSR; validation, copying and"
            " fallback are timed."
        ),
    )
    return owned_nodes, certificate, profile


def prepare_owned(data):
    return _prepare_owned(data, _produce)
