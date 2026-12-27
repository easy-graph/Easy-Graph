"""Borrow immutable incoming CSR layouts for direction-optimizing BFS.

The heuristic affects work only. A pull step still tests every undiscovered
destination against the completed levels. A missing partition, a source index
for just part of a graph, or an unverified symmetry hint is never sufficient.
"""

import numpy as np


def _distributed(graph, rows, columns):
    """Avoid dense sweeps over mostly local web or road frontiers."""
    profile = getattr(graph, "profile", None)
    if profile is not None and profile.remote_source_fraction is not None:
        return profile.remote_source_fraction >= 1 / 3
    # Two endpoints suffice for sorted CSR and give a lower bound otherwise.
    n = graph.n
    sample = np.linspace(0, n - 1, min(n, 2048), dtype=np.int32)
    lo, hi = rows[sample], rows[sample + 1]
    live = sample[lo < hi]
    first, last = columns[rows[live]], columns[rows[live + 1] - 1]
    cross = np.where(
        live < n // 2,
        np.maximum(first, last) >= n // 2,
        np.minimum(first, last) < n // 2,
    )
    return 3 * np.count_nonzero(cross) >= len(sample)


def incoming_views(graph, devices, rows, columns):
    """Return one full reverse view per device, or stick to the frontier."""
    n = graph.n
    if len(columns) < 8 * n:
        return None
    keys = {}
    symmetric = not graph.directed or graph.topology_hint("rank.reciprocal")
    build = False
    if not symmetric:
        for d in devices:
            for k in (
                ("rank.index", 0, n, True),
                ("rank.index", 0, n, False),
                ("rank.grouped", 0, n),
                ("rank.byte", 0, n),
            ):
                weight = "weight" if k[0] == "rank.byte" else None
                if not graph.storage.missing(graph.key, weight, (d,), k):
                    keys[d] = k
                    break
            else:
                # Do not transpose for an isolated traversal. A new session
                # with many known visits may amortize it on one device.
                if len(devices) > 1 or graph.bfs_queries < 16 or not graph.compact:
                    return None
                build = True
    if not graph.host_cache(
        "bfs.distributed", lambda: _distributed(graph, rows, columns), dependency=None
    ):
        return None
    if symmetric:
        # An empty tuple means the same device's outgoing arrays are valid.
        return dict.fromkeys(devices, ())
    if build:
        return _prepare(graph, devices[0], len(columns))
    views = {}
    for d, key in keys.items():
        view = graph.storage.borrow_topology(graph.key, d, key)
        if view is None:
            return None
        views[d] = view
    return views


def _prepare(graph, device, m):
    """Admit a second CSR only with surplus cache and CUDA workspace."""
    import cupy as cp

    from ._operations import frontier_workspace
    from ._transpose import inbound_index

    def attempt():
        n = graph.n
        if graph.pack_columns:
            return False
        # Reserve both directions, the output, queues, and temporary cursors.
        size = 8 * (m + n + 1) + 4096
        if not graph.storage.fits((device,), size):
            return False
        workspace = frontier_workspace(n, m, 1, 1, False)
        with cp.cuda.Device(device):
            free, _ = cp.cuda.runtime.memGetInfo()
            if size + workspace + 8 * n > free * 0.75:
                return False
            try:
                from ._transpose import forward

                inbound_index(graph, device, 0, n, outgoing=forward(graph, device))
            except cp.cuda.memory.OutOfMemoryError:
                return False
        return True

    # A failed admission is final for this device in this session. Never
    # retry the transpose each round after eviction or memory pressure.
    if not graph.host_cache(("bfs.prepare", device), attempt, dependency=None):
        return None
    view = graph.storage.borrow_topology(
        graph.key, device, ("rank.index", 0, graph.n, True)
    )
    return None if view is None else {device: view}


# Called only inside an unweighted, single-source cooperative grid.
# Keep the two visits to the bitmap separate: a destination discovered in
# this level cannot supply evidence for a second discovery in the same level.
