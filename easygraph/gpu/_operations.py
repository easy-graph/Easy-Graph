"""Resolve the same operator names used in EasyGraph's public dispatch."""

from functools import lru_cache

from easygraph._gpu_operators import DIRECT_PUBLIC_FUNCTIONS


_NAMES = dict(DIRECT_PUBLIC_FUNCTIONS)
_ALIASES = {name: op for op, name in DIRECT_PUBLIC_FUNCTIONS}
_ALIASES.update(
    pr="pagerank", weakly_connected_components="wcc", single_source_bfs="bfs"
)


ROW_METRICS = frozenset(
    (
        "bc",
        "closeness",
        "lcc",
        "effective_size",
        "efficiency",
        "constraint",
        "hierarchy",
        "ego_metrics",
    )
)


EGO_NAMES = ("effective_size", "efficiency", "constraint", "hierarchy")


def ego_names(metrics):
    """Preserve metric row order and consume iterators once before a workflow."""
    names = EGO_NAMES if metrics is None else tuple(dict.fromkeys(metrics))
    if not names or any(name not in EGO_NAMES for name in names):
        raise ValueError("Expected one or more structural-hole metric names")
    return names


def row_counts(count, rates):
    """Split integer work proportionally, then minimize the last worker's time.

    Each selected worker gets at least one row when possible. Rounding
    requires fewer than width adjustments, independent of the graph size.
    """
    active = tuple(rates[:count])
    if len(active) > 64:
        return _counts.__wrapped__(count, active)
    return _counts(count, active)


@lru_cache(maxsize=512)
def _counts(count, active):
    if not active:
        return ()
    total = sum(active)
    sizes = [max(1, int(count * rate / total)) for rate in active]
    delta = count - sum(sizes)
    for _ in range(max(0, delta)):
        chosen = min(range(len(active)), key=lambda i: (sizes[i] + 1) / active[i])
        sizes[chosen] += 1
    for _ in range(max(0, -delta)):
        chosen = max(
            (i for i, x in enumerate(sizes) if x > 1),
            key=lambda i: sizes[i] / active[i],
        )
        sizes[chosen] -= 1
    return tuple(sizes)


def shard_counts(count, width, rates=None):
    """Nonempty integer groups in dispatch order, before clipping the last tile."""
    used = min(width, count)
    if used == 0:
        return ()
    if rates and count > width:
        return row_counts(count, rates)
    # Match the contiguous i*n//w split. The last worker, which may
    # receive a partial 32-source word, gets the ceiling of n/w units.
    if count % used == 0:
        return (count // used,) * used
    return tuple((i + 1) * count // used - i * count // used for i in range(used))


def source_shards(count, width, rates=None, tile=1):
    """Use every selected card when possible and keep whole tiles together."""
    groups = (count + tile - 1) // tile
    if groups < width:
        tile, groups = 1, count
    return shard_counts(groups, width, rates), tile


def share_source(op, n, arcs, count, width, profile=None):
    """Choose breadth-first search with several blocks for each source.

    Synchronizing a grid pays off for a wide frontier, but is expensive on
    a long, narrow graph. With many concurrent sources a single block per
    source often makes better use of the SMs.
    """
    if n < 1024 or not arcs or max(n, arcs) >= (1 << 31) - 1:
        return False
    rows = (count + width - 1) // width
    if profile is not None:
        if (
            arcs <= 5 * n
            and profile.diameter_lower_bound >= 16
            and profile.degree_cv <= 1
        ):
            return False
        if op == "bc" and n >= 1 << 17:
            # A large row spills past L2 when assigned one block per
            # source. The grid path also splits hubs between many warps.
            if n >= 1 << 19 and (arcs >= 4 * n or profile.max_degree >= 512):
                return True
            if arcs >= 5 * n and (profile.degree_cv <= 1 or arcs >= 8 * n):
                return True
    if op == "closeness" and arcs < 3 * n:
        return rows <= 8
    # Full grids contain up to 16 rows. On large, wide frontiers the
    # first grid still pays for a partially filled second launch.
    tail = min(16, (arcs // (1 << 15))) if arcs >= 5 * n else 0
    if op == "bc" and profile is not None and profile.degree_cv > 1:
        tail //= 2
    return rows <= 16 + tail


def centrality_workspace(profile):
    """Soft cap on independent per-source workspaces, in bytes."""
    if profile is None or profile.nodes < 32768:
        return 128 << 20
    if (
        profile.diameter_lower_bound >= 16
        and profile.mean_degree <= 5
        and profile.degree_cv <= 1
    ):
        # Narrow, deep frontiers benefit from many simultaneous sources.
        return 384 << 20
    if profile.degree_cv > 1:
        # Many sparse or unreachable rows on real directed networks.
        return 192 << 20
    return 64 << 20


def brandes_chunk(arcs, depth, peak):
    """Bound the piece list and all partial-sum stripes together to 64 MiB."""
    chunk = 64
    while 8 * (1 + (arcs // chunk) * (1 + depth)) > (64 << 20):
        chunk *= 2
    return chunk if peak >= 256 and peak > chunk else 0


def centrality_threads(n, arcs, sources, bc):
    """Limit per-source resources on small graphs and long batches."""
    if not bc and n >= 1024 and sources <= 128 and arcs >= 4 * n:
        return 1024
    if n < 4096 or (arcs < 4 * n and n < 16384):
        return 256
    if n >= 65536 or (bc and n >= 8192 and sources <= 256):
        return 1024
    return 512


BIT_DEPTH_LIMIT = 96


def bit_parallel_closeness(n, arcs, count, diameter=0):
    """Structural admission shared by the kernel and placement estimator."""
    return (
        diameter < BIT_DEPTH_LIMIT
        and 2048 <= n <= 1 << 24
        and 4 * n <= arcs < 1 << 31
        and 32 <= count < 1 << 31
    )


def source_batch(n, arcs, count, width, weighted):
    """Upper bound on simultaneous traversals per device.

    Stage at most 16 MiB of results and 64 MiB of live queues per card.
    One row remains admissible when a single result exceeds either bound.
    """
    if not n or count <= width or arcs >= 16 << 20 or (not weighted and n >= 1 << 19):
        return 1
    return max(
        1,
        min(
            16,
            (count + width - 1) // width,
            (2 << 20) // n,
            (16 << 20) // queue_words(n, arcs),
        ),
    )


def dense_path_matrix(n, count, width):
    """Permit pinned FP64 returns within a bounded per-request range."""
    return count >= max(width, 2) and 128 << 10 <= count * n * 8 <= 256 << 20


def path_depth(n, count, width, depth):
    """Split long transfers into two waves when one complete wave would fit."""
    if (
        n >= 1 << 17
        and count >= 6 * width
        and n * count >= (3 << 19) * width
        and count <= depth * width
    ):
        return (count + 2 * width - 1) // (2 * width)
    return depth


def queue_words(n, arcs):
    """Worst-case int32 work space for one traversal with any frontier kernel."""
    # The optional short-row view adds four words per vertex, shared
    # by all queue stripes, a bounded spill area and a counter.
    work = 7 * n + (n >> 4) + 9 if 65536 <= n < 1 << 27 and arcs <= 4 * n else 6 * n + 4
    return max(work, 4 * n + 2 * (arcs >> 8) + 3)


def frontier_workspace(n, arcs, count, width, weighted, *, dependencies=False):
    """Bound live queues, distance rows and on-device Brandes state.

    A non-cooperative batch may still stage several consecutive FP32
    result rows. The bound covers the larger of the two layouts.
    """
    rows = max(1, (count + width - 1) // width)
    depth = source_batch(n, arcs, count, width, weighted)
    staged = max(1, min(16, rows, (4 << 20) // max(1, n)))
    queue = 4 * queue_words(n, arcs)
    extra = (8 * n + 12) if dependencies else 0
    grouped = depth * (queue + 8 * n + extra)
    # Several sequential rows can share one queue. If that queue is too
    # small for the entire dependency batch, a separate order is needed.
    separate = 12 * (n + 1) * staged if dependencies and staged > 1 else 0
    sequential = (
        queue + min(staged * 8 * n, max(16 << 20, 8 * n)) + staged * extra + separate
    )
    return max(grouped, sequential)


def operators():
    """Return a copy of the operator ID to EasyGraph function name mapping."""
    return dict(_NAMES)


def _reusable_layout(graph, op, params):
    """Single-operation layout reuse known before a compact workflow starts."""
    return getattr(graph, "_compact_csr", False) and (
        op in ("scc", "kcore", "wcc", "bfs")
        or (op == "pr" and params.get("weight") is None)
    )


def operation(name):
    """Resolve an operator key or one of the public EasyGraph functions."""
    if not isinstance(name, str):
        if callable(name):
            import easygraph as eg

            from . import ego_metrics

            if name is ego_metrics:
                return "ego_metrics"
            # A function reference is a convenient spelling, not a callback.
            # Compare identities only. A same-named function from another
            # library must not silently switch semantics or be called.
            namespace = vars(eg)
            for public in (
                *_NAMES.values(),
                "weakly_connected_components",
                "single_source_bfs",
                "BFS",
            ):
                if namespace.get(public) is name:
                    return operation(public)
        raise TypeError(
            "expected an operator name or a supported easygraph function "
            "such as eg.pagerank"
        )
    name = name.lower()
    key = _ALIASES.get(name, name)
    if key not in _NAMES and key != "ego_metrics":
        raise ValueError(
            f"Unknown EGGPU operator {name!r}. See easygraph.gpu.operators()."
        )
    return "pr" if key == "pagerank" else key


def array_mode(output):
    """Keep device returns separate from host timings in every placement key."""
    if output == "cupy":
        return "cupy"
    if output not in ("array", "python"):
        raise ValueError("Expected output='array', 'cupy' or 'python'")
    return output == "array"


def workflow_graph(graph, weight=None):
    """Use the same compact snapshot for planning, calls and workflows."""
    if getattr(graph, "_eggpu_bulk_csr", False):
        if weight is not None and not (isinstance(weight, str) and weight == "weight"):
            return graph
        view = getattr(graph, "_workflow_input", None)
        if view is not None:
            return view
    return graph


def validate_output(graph, op, params, output, default_weight="weight"):
    """Check a private argument copy and freeze selected dense ego columns."""
    dense = array_mode(output)
    if getattr(graph, "_compact_csr", False):
        if params.get("target") is not None or params.get(
            "weight", default_weight
        ) not in ("weight", None):
            raise ValueError(
                "Compact inputs require full paths and the standard weight column"
            )
        if op == "scc" and not graph.is_directed():
            raise ValueError("Compact inputs require a directed graph for SCC")
        if op == "mst" and graph.is_directed():
            raise ValueError("Compact inputs require an undirected graph for MST")
    if dense:
        selected = params.get("nodes")
        if params.get("target") is not None or (
            selected is not None and op != "ego_metrics" and op not in EGO_NAMES
        ):
            raise ValueError(
                "array output does not accept a node or target filter here"
            )
        if selected is not None:
            # The public Python scores are mappings keyed by vertex. Apply
            # their first-occurrence rule before preview or device planning.
            chosen = tuple(dict.fromkeys(selected))
            if any(node not in graph for node in chosen):
                raise ValueError("Structural-hole nodes must belong to the graph")
            params["nodes"] = chosen
        if op == "mst" and graph.is_directed():
            raise ValueError("array output for a forest requires an undirected graph")


def function(name, graph):
    if getattr(graph, "_compact_csr", False):
        from ._compact import _ENTRIES

        if name not in _ENTRIES:
            raise ValueError(f"Operator {name!r} does not accept a compact input")
        return _ENTRIES[name]

    import easygraph as eg

    if name == "ego_metrics":
        return eg.gpu.ego_metrics
    if name == "wcc" and graph.is_directed():
        return eg.weakly_connected_components
    return getattr(eg, _NAMES["pagerank" if name == "pr" else name])
