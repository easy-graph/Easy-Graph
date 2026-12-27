"""Weak components via sampled union-find on disjoint CSR row ranges.

Every sample is a set of real arcs. Each GPU joins its remaining local arcs.
If all GPUs have the same sample, only the sample roots whose parents
changed need to cross the cut. No materialized component result is cached.
"""

import os

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._cooperative_cuda import UnsupportedInput
from ._cooperative_cuda import can_read_peers
from ._cooperative_cuda import download
from ._cooperative_cuda import pinned_array
from ._prepared_graph import _native


_LARGE = 1 << 18
_PREFILL_LIMIT = 1 << 23
_STAGE_WORK = 16 << 20


@lru_cache(maxsize=None)
def _kernel(name):
    import cupy as cp

    from ._bundled_paths import named

    return named(cp.RawKernel(union_source() + _CUDA, name), name)


def _run_rows(kernel, n, args):
    if n:
        _kernel(kernel)(((n + 127) // 128,), (128,), args)


def _plausible_sample(rows, cols, valid):
    """Avoid speculative transfers when a few hubs stay in separate groups."""
    hubs = np.unique(cols[rows[valid]])
    if len(hubs) > 32:
        # Diffuse first neighbors. Exploring more rows would defeat this
        # small, bounded test. Let the GPU check the actual forest.
        return True
    adj = defaultdict(set)
    for v in hubs.tolist():
        for u in cols[rows[v] : min(int(rows[v]) + 2, rows[v + 1])].tolist():
            adj[v].add(u)
            adj[u].add(v)
    seen = {int(hubs[0])}
    todo = list(seen)
    while todo:
        for u in adj[todo.pop()]:
            if u not in seen:
                seen.add(u)
                todo.append(u)
    return all(v in seen for v in hubs.tolist())


def _sample_plan(rows, cols):
    """Try more widely spaced neighbors when most arcs stay in one half."""
    n = len(rows) - 1
    ids = np.linspace(0, n - 1, min(n, 1024), dtype=np.int32)
    valid = ids[rows[ids] < rows[ids + 1]]
    # An average over *all* rows can hide long adjacency lists when
    # only a few vertices have outgoing edges. Use the sampled fraction
    # of nonempty rows to estimate the work per active row.
    active = max(1, len(valid)) * n
    volume = len(cols) * len(ids)
    if len(cols) < 6 * n:
        bits = 2 if volume <= 4 * active else 4 if volume >= 32 * active else 3
        return False, bits, False
    cross = np.where(
        valid < n // 2, cols[rows[valid + 1] - 1] >= n // 2, cols[rows[valid]] < n // 2
    )
    ends = np.count_nonzero(cross) * 4 < len(ids)
    # Long and skewed rows amortize a wider group. For regular graphs
    # without sampled sinks a full row scan is often unnecessary, so
    # keep the cost of launching empty groups small. Samples never
    # authorize skipping an arc or abandoning a component.
    if len(valid) == len(ids):
        bits = 2
    elif volume >= 32 * active:
        bits = 4
    else:
        bits = 3
    # On nonlocal layouts, seeding from both partitions distributes
    # contention. On banded rows, finish local runs in order first.
    probe = (
        not ends
        and bits == 2
        and len(cols) >= 32 * n
        and _plausible_sample(rows, cols, valid)
    )
    return bool(ends), bits, probe


def _stage_parts(graph, partitions, rows, cols):
    """Interleave first uploads on the owners' streams without replicating CSR."""
    from ._cooperative_cuda import stage_columns

    if len(cols) + graph.n < _STAGE_WORK:
        return {}
    missing = graph.storage.missing
    need = [
        (d, lo, hi)
        for d, lo, hi in partitions
        if missing(graph.key, None, (d,), ("wcc", lo, hi))
        and missing(graph.key, None, (d,), "forward.i32")
    ]
    if len(need) < 2:
        return {}
    data = tuple(
        (vector, (d,))
        for d, lo, hi in need
        for vector in (rows[lo : hi + 1], cols[rows[lo] : rows[hi]])
    )
    views = stage_columns(data, np.int32)
    return {
        d: (views[2 * i][d], views[2 * i + 1][d]) for i, (d, _, _) in enumerate(need)
    }


def _shards(graph, partitions, rows, cols):
    from ._transpose import forward_part

    staged = None

    def build(d, lo, hi):
        nonlocal staged
        if staged is None:
            staged = _stage_parts(graph, partitions, rows, cols)
        if d not in staged:
            return forward_part(graph, d, lo, hi, rows, cols)
        # The upload owns the slice. Rebase it on this device only. Never
        # modify the offsets of a borrowed forward layout or the host graph.
        ptr, ids = staged.pop(d)
        if rows[lo]:
            ptr -= np.int32(rows[lo])
        return ptr, ids

    def part(d, lo, hi):
        if hi - lo == graph.n:
            return forward_part(graph, d, lo, hi, rows, cols)
        return graph.device_cache(
            d,
            ("wcc", lo, hi),
            lambda: build(d, lo, hi),
            dependency=None,
        )

    return [(d, lo, hi, *part(d, lo, hi)) for d, lo, hi in partitions]


def _pack(shard, ends):
    import cupy as cp

    _, lo, hi, ptr, neighbors = shard
    result = cp.empty((hi - lo, 2), dtype=cp.int32)
    _run_rows(
        "wcc_pairs",
        hi - lo,
        (ptr, neighbors, result, np.int32(hi - lo), np.int32(ends)),
    )
    return result


def _sample_views(graph, shards, ends, buffers):
    """Store edges only. Admit remote inputs before optional local copies."""
    import cupy as cp

    n = graph.n
    local, remote, staged = {}, {}, {}
    for d, lo, hi, _, _ in shards:
        value = graph.storage.borrow_topology(graph.key, d, ("wcc.local", lo, hi))
        if value is not None:
            local[d] = value
    retained = set(local)

    def pack(shard):
        d = shard[0]
        if d not in local:
            with cp.cuda.Device(d):
                local[d] = _pack(shard, ends)
        return local[d]

    def replica(d, rows):
        result = cp.empty((n - rows, 2), dtype=cp.int32)
        offset = 0
        for shard in shards:
            other, lo, hi = shard[:3]
            if other == d:
                continue
            count = hi - lo
            target = result[offset : offset + count]
            values = pack(shard)
            # With one consumer the CUDA driver can stage a copy without
            # peer access. Avoid pinning an entire endpoint array. If that
            # copy is unavailable, copy_part uses a bounded host buffer.
            if len(shards) == 2 or can_read_peers(
                os.getpid(), (min(d, other), max(d, other))
            ):
                from ._device_output import copy_part

                copy_part(target, values)
            else:
                # Stage each source once even when several workers lack
                # peer access. All destinations read identical pairs.
                if other not in staged:
                    host = pinned_array(values.shape, np.int32)
                    with cp.cuda.Device(other):
                        values.get(out=host)
                    staged[other] = host
                    buffers.append(host)
                target.set(staged[other])
            offset += count
        return result

    # Complete all exchanges before launching any forest. Otherwise
    # downloading a later worker's input from the first GPU would also
    # wait for that GPU's unrelated union operations on the same stream.
    if len(shards) > 1:
        for d, lo, hi, _, _ in shards:
            remote[d] = graph.device_cache(
                d,
                ("wcc.sample", lo, hi),
                lambda device=d, count=hi - lo: replica(device, count),
                dependency=None,
            )
    for shard in shards:
        d, lo, hi = shard[:3]
        if d not in retained and graph.storage.fits((d,), (8 * (hi - lo) + 511) & ~511):
            local[d] = graph.device_cache(
                d, ("wcc.local", lo, hi), lambda part=shard: pack(part), dependency=None
            )
    return local, remote


def _local_forest(graph, shard, pairs, ends, local, bits):
    import cupy as cp

    d, lo, hi, ptr, neighbors = shard
    n = graph.n
    split = len(neighbors) > _LARGE
    if split:
        # Use only a proven maximum, never the sampled cut statistics.
        summary = graph.original._summary if graph.compact else None
        if summary is not None:
            split = summary[0] > 1024
        elif graph.profile is not None:
            split = graph.profile.max_degree > 1024
    if split:
        from ._row_pieces import build_pieces

        def schedule():
            tasks = build_pieces(ptr, len(neighbors), 1024)
            # One scalar read on a layout miss replaces a prefix scan and
            # the host round trips needed to size its intermediate arrays.
            return tasks[1 : 1 + int(tasks[0, 0])]

        tiles = graph.device_cache(d, ("wcc.tail", lo, hi), schedule, dependency=None)
    tree = cp.empty(n, dtype=cp.int32)
    seed = cp.empty_like(tree)
    masks = cp.empty(1 + (n + 31) // 32, dtype=cp.uint32)
    bounds = np.int32(lo), np.int32(hi)
    length = np.int32(n)
    if local is None:
        _run_rows("wcc_init", n, (tree, ptr, neighbors, *bounds, length, masks))
        _run_rows(
            "wcc_sample", hi - lo, (tree, ptr, neighbors, *bounds, np.int32(ends))
        )
    else:
        joint = pairs is not None and not ends and n >= 1 << 20
        remote = pairs if joint else np.uint64(0)
        _run_rows("packed_init", n, (tree, local, remote, *bounds, length, masks))
        _run_rows(
            "packed_union",
            n if joint else hi - lo,
            (tree, local, remote, *bounds, length),
        )
        if joint:
            pairs = None
    if pairs is not None:
        _run_rows("sample_others", n, (tree, pairs, *bounds, length))
    _run_rows("wcc_roots", n, (tree, seed, masks, length))
    # If sampling the last edge we may see it twice. Avoid an extra branch
    # per tile. Every omitted arc has already been joined in the sample.
    _run_rows(
        "wcc_join",
        (hi - lo) << bits,
        (
            tree,
            seed,
            masks,
            ptr,
            neighbors,
            *bounds,
            np.int32(1 if ends else 2),
            np.int32(split),
            np.int32(bits),
        ),
    )
    if split:
        _run_rows(
            "wcc_tail",
            len(tiles) * 128,
            (tree, seed, masks, ptr, neighbors, np.int32(lo), tiles),
        )
    return tree, seed


def _packet(tree, seed, shared):
    import cupy as cp

    n = len(tree)
    if shared:
        packet = cp.empty(n // 2 + 2, dtype=cp.int32)
        packet[:1].fill(0)
        _run_rows("cc_touched", n, (tree, seed, packet, np.int32(n)))
        return packet
    _run_rows("flatten", n, (tree, np.int64(n)))
    seed[:1].fill(0)
    _run_rows("wcc_pack", n, (tree, seed, np.int32(n)))
    return seed


def _merge(partial, peers, shared, buffers):
    import cupy as cp

    device, combined, _ = partial[0]
    n = len(combined)
    for other, tree, packet in partial[1:]:
        merge, items = "wcc_merge", n
        with cp.cuda.Device(other):
            if other in peers:
                # Same-process peer pointers remain live through the host
                # return. Device reads require the producer to be finished.
                cp.cuda.get_current_stream().synchronize()
            else:
                values = tree
                if packet is not None:
                    count = int(packet[0])
                    if shared:
                        if not count:
                            continue
                        if count <= n // 4:
                            values = packet[: 1 + 2 * count]
                            merge, items = "cc_absorb", count
                    else:
                        size = 1 + 2 * ((n + 31) // 32) + 2 * count
                        if size <= n // 2:
                            values = packet[:size]
                            merge = "wcc_unpack"
                host = pinned_array(values.shape, np.int32)
                values.get(out=host)
                buffers.append(host)
        with cp.cuda.Device(device):
            src = tree if other in peers else cp.asarray(host)
            _run_rows(
                merge, items, (combined, np.uint64(src.data.ptr), np.int32(items))
            )


def _sparse_labels(n, patch, labels=None):
    if labels is None:
        # Without a prefilled result, fault in only the pages we touch.
        import mmap

        try:
            data = mmap.mmap(-1, 4 * n, access=mmap.ACCESS_COPY)
        except (OSError, ValueError, OverflowError):
            labels = np.zeros(n, dtype=np.int32)
        else:
            labels = np.frombuffer(data, dtype=np.int32)
    if len(patch):
        labels[patch[:, 0]] = patch[:, 1]
    return labels


def _labels(tree, seed, prefilled=None):
    n = len(tree)
    if n >= _LARGE:
        seed[:1].fill(0)
        _run_rows("wcc_finish", n, (tree, seed, np.int32(n)))
        count = int(seed[0])
        # wcc_finish counts every nonzero label but stores only n // 48 pairs.
        if not count:
            return _sparse_labels(n, (), prefilled)
        if (prefilled is not None or n >= _PREFILL_LIMIT) and count <= n // 48:
            patch = seed[1 : 1 + 2 * count].get().reshape(count, 2)
            return _sparse_labels(n, patch, prefilled)
        if prefilled is not None:
            tree.get(out=prefilled)
            return prefilled
    else:
        _run_rows("flatten", n, (tree, np.int64(n)))
    return download(tree, minimum=16384)


_FIRST = "wcc.first"


def _plan(graph, rows, cols):
    if graph.n < _LARGE:
        return False, 3, False
    return graph.host_cache(
        "wcc.endpoints", lambda: _sample_plan(rows, cols), dependency=None
    )


def _first_views(graph, partitions, rows, cols):
    """Borrow or stage endpoint pairs, without computing any parents."""
    from ._cooperative_cuda import stage_columns

    hint = graph.host_cache("wcc.prefilter", dict, dependency=None)
    if hint:
        return None
    key = _FIRST
    ids = tuple(d for d, _, _ in partitions)
    missing = graph.storage.missing(graph.key, None, ids, key)
    views = {}
    if missing:
        if graph.storage.missing(graph.key, None, missing, "forward.i32") != missing:
            return None
        read = getattr(_native(), "_graph_first_neighbors", None)
        pairs = None if read is None else read(rows, cols)
        if pairs is None:
            hint["declined"] = True
            return None
        views = stage_columns(((pairs, missing),), np.int32)[0]
    for d in ids:
        if d not in views:
            cached = graph.storage.borrow_topology(graph.key, d, key)
            if cached is None:
                return None
            views[d] = cached
    return views, missing


def _retain_first(graph, views, missing):
    for d in missing:
        graph.device_cache(d, _FIRST, lambda device=d: views[device], dependency=None)


def prepare(graph, devices):
    """Prepare the input that the next weak-component query will read."""
    from ._cooperative_paths import _ranges

    rows, cols, _ = graph.csr()
    partitions = _ranges(rows, devices)
    if graph.compact and _plan(graph, rows, cols)[2]:
        sample = _first_views(graph, partitions, rows, cols)
        if sample is not None:
            _retain_first(graph, *sample)
            return
    _shards(graph, partitions, rows, cols)


def _connected_sample(graph, partitions, rows, cols):
    """Only an all-vertex check on real arcs can certify connectivity."""
    import cupy as cp

    from ._cooperative_cuda import drain

    sample = _first_views(graph, partitions, rows, cols)
    if sample is None:
        return False
    views, missing = sample
    n = graph.n
    bounds = np.int32(0), np.int32(n), np.int32(n)
    submitted, jobs = [], []
    try:
        for d, lo, hi in partitions:
            with cp.cuda.Device(d):
                submitted.append((d, cp.cuda.get_current_stream()))
                tree = cp.empty(n, dtype=cp.int32)
                failed = cp.empty(1, dtype=cp.uint32)
                args = tree, views[d], np.uint64(0), *bounds
                jobs.append((d, tree, failed))
                _run_rows("packed_init", n, (*args, failed))
                _run_rows("packed_union", n, args)
                _run_rows(
                    "check_roots", hi - lo, (tree, np.int32(lo), np.int32(hi), failed)
                )
        rejected = False
        for d, _, failed in jobs:
            with cp.cuda.Device(d):
                rejected |= bool(int(failed[0]))
    except BaseException:
        drain(submitted)
        raise
    if rejected:
        # A disconnected sample says nothing about unsampled edges.
        graph.host_cache("wcc.prefilter", dict, dependency=None)["declined"] = True
        # A failed sample never helps this topology again. This includes
        # copies prepared on devices outside the current query.
        graph.storage.retire_topology(graph.key, _FIRST)
        return False
    _retain_first(graph, views, missing)
    return True


# Keep small forests on one resident grid. The ordinary partitioned
# kernels handle larger inputs, multiple devices and older GPUs.
_SMALL_CUDA = (
    Path(__file__).with_name("_components_small.cuh").read_text(encoding="utf-8")
)


@lru_cache(maxsize=1)
def _small_kernel():
    import cupy as cp

    from ._bundled_paths import named

    kernel = cp.RawKernel(
        union_source() + _SMALL_CUDA,
        "local_wcc",
        enable_cooperative_groups=True,
    )
    return named(kernel, "local_wcc")


def _small_forest(graph, device, rows, cols):
    import cupy as cp

    from ._cooperative_cuda import cooperative_blocks
    from ._cooperative_cuda import cooperative_grid
    from ._row_pieces import pieces
    from ._transpose import forward

    cap = cooperative_blocks(os.getpid(), device)
    if not cap:
        return None
    n = graph.n
    with cp.cuda.Device(device):
        ptr, neighbors = forward(graph, device, topology=(rows, cols))
        tree = cp.empty(n, dtype=cp.int32)
        kernel = _small_kernel()
        blocks = cooperative_grid(kernel, min(cap * 3, (8 * n + 127) // 128), cap)
        chunk = 128
        chunks = pieces(graph, device, ptr, len(neighbors), chunk)
        kernel(
            (blocks,),
            (chunk,),
            (ptr, neighbors, tree, np.int32(n), chunks, np.int32(chunk)),
        )
        graph.solver = "resident union-find"
        if getattr(graph, "device_output", False):
            cp.cuda.get_current_stream().synchronize()
            return tree
        return materialize_components(graph, download(tree, minimum=16384))


def components(graph, devices):
    import cupy as cp

    from ._cooperative_paths import _ranges

    n = graph.n
    if n > np.iinfo(np.int32).max:
        raise UnsupportedInput("WCC GPU parent indices exceed int32")
    if not n:
        return np.empty(0, dtype=np.int32) if graph.array_output else iter(())
    rows, cols, _ = graph.csr()
    if len(cols) >= 1 << 31:
        raise UnsupportedInput("WCC CSR requires 32-bit offsets")
    if (
        len(devices) == 1
        and 4096 <= n < _LARGE
        and len(cols) < (1 << 22)
        and os.environ.get("EGGPU_WCC_LOCAL_GRID", "1") != "0"
    ):
        labels = _small_forest(graph, devices[0], rows, cols)
        if labels is not None:
            return labels
    partitions = _ranges(rows, devices)
    # Only the reducer consumes remote roots. An unrelated pair of workers
    # lacking peer access need not change either transfer to the reducer.
    reducer = partitions[0][0]
    peers = {
        d
        for d, _, _ in partitions[1:]
        if can_read_peers(os.getpid(), (min(reducer, d), max(reducer, d)))
    }
    # A common sample is worth its preparation only if there is enough
    # remaining work. Each replica needs at most eight bytes per remote row.
    dense = n >= _LARGE and len(cols) >= 6 * n
    shared = dense and len(partitions) > 1
    ends, bits, probe = _plan(graph, rows, cols)
    if graph.compact and probe and _connected_sample(graph, partitions, rows, cols):
        if graph.device_output:
            with cp.cuda.Device(reducer):
                labels = cp.zeros(n, dtype=cp.int32)
                cp.cuda.get_current_stream().synchronize()
                return labels
        if graph.array_output:
            return _sparse_labels(n, ())
        return iter([set(graph.labels)])
    shards = _shards(graph, partitions, rows, cols)
    partial, buffers = [], []
    try:
        local, remote = (
            _sample_views(graph, shards, ends, buffers) if dense else ({}, {})
        )
        for shard in shards:
            d = shard[0]
            with cp.cuda.Device(d):
                tree, seed = _local_forest(
                    graph, shard, remote.get(d), ends, local.get(d), bits
                )
                packet = None
                if not partial:
                    scratch = seed
                elif d not in peers and n >= _LARGE:
                    packet = _packet(tree, seed, shared)
                partial.append((d, tree, packet))
        device_output = getattr(graph, "device_output", False)
        prefilled = None
        if dense and n < _PREFILL_LIMIT and not device_output:
            # Clear the final buffer while the local forests run, before
            # the first merge wait. Limit speculative writes to <32 MiB.
            # Keep page-locked memory available for inter-device staging.
            prefilled = np.empty(n, dtype=np.int32)
            prefilled.fill(0)
        _merge(partial, peers, shared, buffers)
        with cp.cuda.Device(reducer):
            if device_output:
                tree = partial[0][1]
                _run_rows("flatten", n, (tree, np.int64(n)))
                cp.cuda.get_current_stream().synchronize()
                return tree
            identifiers = _labels(partial[0][1], scratch, prefilled)
    except BaseException:
        # Retain pinned inputs and peer forests until all consumers stop.
        from ._cooperative_cuda import drain

        streams = []
        for d, _, _ in partitions:
            with cp.cuda.Device(d):
                streams.append((d, cp.cuda.get_current_stream()))
        drain(streams)
        raise
    return materialize_components(graph, identifiers)


def materialize_components(graph, identifiers):
    if getattr(graph, "array_output", False):
        return identifiers
    return iter(component_groups(graph.labels, identifiers))


def component_groups(labels, identifiers):
    """Group canonical minimum vertex IDs in first-encounter order."""
    if len(labels) and identifiers.max() == 0:
        return [set(labels)]
    if type(labels) is tuple and len(labels) >= 128:
        build = getattr(_native(), "_graph_components", None)
        if build is not None:
            result = build(labels, identifiers)
            if result is not None:
                return result
    groups = defaultdict(set)
    for label, component in zip(labels, memoryview(identifiers)):
        groups[component].add(label)
    return list(groups.values())


@lru_cache(maxsize=1)
def union_source():
    return Path(__file__).with_name("_union.cuh").read_text(encoding="utf-8")


_CUDA = Path(__file__).with_name("_components.cuh").read_text(encoding="utf-8")
