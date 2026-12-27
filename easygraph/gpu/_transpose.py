"""Build an incoming CSR shard directly from resident outgoing indices."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from ._prefix import inclusive

from ._cooperative_cuda import replicas
from ._cooperative_cuda import upload_vector


_SOURCE = Path(__file__).with_name("_transpose.cuh").read_text(encoding="utf-8")


@lru_cache(maxsize=3)
def _kernel(name):
    import cupy as cp

    from ._bundled_paths import named

    return named(cp.RawKernel(_SOURCE, name), name)


def forward_copies(graph, devices, rows, columns):
    """Prepare the common CSR when multiple cards need it on the same call."""
    if len(devices) < 2 or len(columns) < (8 << 20):
        return {}
    key = "forward.delta" if graph.pack_columns else "forward.i32"
    ids = replicas(graph, devices, key, columns, np.int32)
    if not ids:
        return {}
    offsets = replicas(graph, tuple(ids), key, rows, np.int32)
    return {d: (offsets.get(d), col) for d, col in ids.items()}


def prepare_forward(graph, devices):
    """Share the first host read across rank and later forward operations.

    A reciprocal walk can use a local slice of this copy. A directed walk
    can transpose it. Do not displace other retained graphs speculatively.
    """
    if len(devices) < 2 or not graph.reuse_forward:
        return
    missing = graph.storage.missing(graph.key, None, devices, "forward.i32")
    if len(missing) < 2:
        return
    rows, columns, _ = graph.csr()
    # Allow space for an incoming layout, reciprocal degrees and hub indices.
    if len(columns) < (8 << 20) or not graph.storage.fits(
        missing, 8 * len(columns) + 24 * graph.n + 4096
    ):
        return
    import cupy as cp

    copies = forward_copies(graph, missing, rows, columns)
    for device in missing:
        if device in copies:
            with cp.cuda.Device(device):
                forward(graph, device, topology=(rows, columns), copies=copies)


def forward(graph, device, retain=True, *, topology=None, copies=None):
    def upload():
        rows, columns = topology if topology is not None else graph.csr()[:2]
        if copies and device in copies:
            row, col = copies.pop(device)
            return (upload_vector(rows, np.int32) if row is None else row), col
        return upload_vector(rows, np.int32), upload_vector(columns, np.int32)

    if retain and graph.pack_columns:
        from ._packed_csr import retained

        return retained(graph, device, upload, len(graph.original._col))

    return graph.device_cache(
        device, "forward.i32", upload, dependency=None, retain=retain
    )


def forward_part(graph, device, lo, hi, rows, columns):
    """Share a resident full layout. On a miss upload only this shard."""
    if lo == 0 and hi == graph.n:
        return forward(graph, device, topology=(rows, columns))
    first, last = int(rows[lo]), int(rows[hi])
    whole = graph.storage.borrow_topology(graph.key, device, "forward.i32")
    if whole is not None:
        ptr = whole[0][lo : hi + 1]
        return (ptr - np.int32(first) if first else ptr), whole[1][first:last]
    ptr = rows[lo : hi + 1]
    return (
        upload_vector(ptr - first if first else ptr, np.int32),
        upload_vector(columns[first:last], np.int32),
    )


def reciprocal(graph, device, *, outgoing=None):
    """Prove adjacency symmetry just once per immutable, sorted CSR layout."""
    import cupy as cp

    if not graph.directed:
        # A simple undirected Graph stores both arcs by construction.
        return True

    def audit():
        rows, columns, _ = graph.csr()
        m = len(columns)
        if not m:
            return True
        # A failed probe can reject the fast path. A pass always triggers
        # exhaustive verification, including rows not seen in the sample.
        for pos in np.linspace(0, m - 1, min(64, m), dtype=np.int32):
            u = rows.searchsorted(pos, side="right") - 1
            v = columns[pos]
            segment = columns[rows[v] : rows[v + 1]]
            j = segment.searchsorted(np.int32(u))
            if j == len(segment) or segment[j] != u:
                return False
        with cp.cuda.Device(device):
            row, col = outgoing if outgoing is not None else forward(graph, device)
            summary = graph.original._summary if graph.compact else None
            by_row = bool(summary and summary[0] <= 32 and m <= 4 * graph.n)
            work = graph.n if by_row else m
            found = cp.zeros(1, dtype=cp.int32)
            _kernel("reciprocal")(
                ((work + 255) // 256,),
                (256,),
                (row, col, found, np.int32(graph.n), np.int32(m), np.int32(by_row)),
            )
            return int(found.item()) == m

    return graph.host_cache("rank.reciprocal", audit, dependency=None)


def incoming(graph, device, lo, hi, copies=None, *, outgoing=None, cut=0):
    """Unweighted PageRank needs a sum per row, not a sorted reverse order.

    Only integer endpoints are scattered. Each slot has one writer. The
    outgoing layout is borrowed on a hit. Avoid defeating LRU by admitting a
    transient full copy while building an incoming partition on a miss.
    """
    import cupy as cp

    rows, columns, _ = graph.csr()
    m = len(columns)
    ptr = cp.zeros(hi - lo + 1, dtype=cp.int32)
    if not m:
        return (
            ptr,
            cp.empty(0, dtype=cp.int32),
            ptr if lo == 0 and hi == graph.n else None,
            None,
        )
    # A following forward traversal on the same graph can use this exact
    # allocation. A standalone PageRank should not displace persistent views.
    # A caller using both directions owns a live outgoing view. It need
    # not fit the retention budget to be reused within the same operation.
    if outgoing is None:
        outgoing = forward(
            graph,
            device,
            retain=getattr(graph, "reuse_forward", False),
            topology=(rows, columns),
            copies=copies,
        )
    row, col = outgoing
    shape = ((m + 255) // 256,)
    bounds = np.int32(m), np.int32(lo), np.int32(hi)
    _kernel("histogram")(shape, (256,), (col, ptr, *bounds))
    ptr = inclusive(ptr)
    length = m if lo == 0 and hi == graph.n else int(ptr[-1])
    ids = cp.empty(length, dtype=cp.int32)
    # Device-to-device copy of the contiguous row starts. The cursor is
    # private and all consumers are ordered on the current stream.
    starts = cp.empty(hi - lo, dtype=cp.int32)
    if starts.size:
        starts.data.copy_from_device_async(
            ptr.data, starts.nbytes, cp.cuda.get_current_stream()
        )
    slots, inverse = np.uint64(0), None
    if cut:
        from ._rank_locality import order

        slots, inverse = order(row, cut)
    _kernel("transpose")(
        shape, (256,), (row, col, starts, ids, np.int32(graph.n), *bounds, slots)
    )
    # The caller can derive out-degrees before releasing a temporary CSR.
    return ptr, ids, row, inverse


def inbound_index(
    graph, device, lo, hi, *, rows=None, src=None, copies=None, outgoing=None
):
    """One incoming CSR layout per partition, independent of row consumers.

    A weighted walk uses the host order because its probabilities are
    aligned with those sources. Integer-only traversals share a transpose
    with unweighted PageRank, regardless of the order within a row.
    """
    out_ptr = None

    def layout():
        nonlocal out_ptr
        if rows is not None:
            start, stop = rows[lo], rows[hi]
            return (
                upload_vector(rows[lo : hi + 1] - start, np.int32),
                upload_vector(src[start:stop], np.int32),
            )
        if graph.compact:
            weighted = graph.storage.borrow_topology(
                graph.key, device, ("rank.byte", lo, hi)
            )
            if weighted is not None:
                # This branch only serves callers independent of in-row
                # ordering. Host probabilities always use the rows above.
                return weighted
        if reciprocal(graph, device, outgoing=outgoing):
            if outgoing is not None and lo == 0 and hi == graph.n:
                out_ptr = outgoing[0]
                return outgoing
            row, col, _ = graph.csr()
            offsets, ids = forward_part(graph, device, lo, hi, row, col)
            if lo == 0 and hi == graph.n:
                out_ptr = offsets
            return offsets, ids
        if graph.n >= 1 << 20:
            grouped = graph.storage.borrow_topology(
                graph.key, device, ("rank.grouped", lo, hi)
            )
            if grouped is not None:
                offsets, slots, inverse = grouped
                return offsets, inverse[slots]
        offsets, ids, out_ptr, _ = incoming(
            graph, device, lo, hi, copies, outgoing=outgoing
        )
        return offsets, ids

    index = graph.device_cache(
        device, ("rank.index", lo, hi, rows is None), layout, dependency=None
    )
    return index, out_ptr
