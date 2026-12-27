"""Bounded graph features and topology-aware GPU subset ranking.

The score is dimensionless. It is a prior for new graphs, never presented as
measured latency. Explicit timing observations can replace the prior.
"""

import sys

from bisect import bisect_right
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import fields
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from itertools import dropwhile
from itertools import islice
from math import ceil
from math import fsum
from math import sqrt
from operator import index
from typing import NamedTuple
from typing import Optional
from typing import Tuple

import numpy as np

from . import _width_policy
from ._inventory import _placement_inventory as mygpu
from ._inventory import _subset
from ._operations import EGO_NAMES
from ._operations import ROW_METRICS
from ._operations import _reusable_layout
from ._operations import array_mode
from ._operations import bit_parallel_closeness
from ._operations import brandes_chunk
from ._operations import centrality_threads
from ._operations import centrality_workspace
from ._operations import dense_path_matrix
from ._operations import ego_names
from ._operations import frontier_workspace
from ._operations import operation
from ._operations import path_depth
from ._operations import queue_words
from ._operations import row_counts
from ._operations import share_source
from ._operations import source_batch
from ._operations import source_shards
from ._operations import validate_output
from ._operations import workflow_graph
from ._ordinals import _count
from ._ordinals import _ids as _ids


@dataclass(frozen=True)
class GraphProfile:
    nodes: int
    edges: int
    arcs: int
    directed: bool
    mean_degree: float
    max_degree: int
    degree_cv: float
    max_degree_centrality: float
    diameter_lower_bound: int
    sampled_arcs: int
    weight_bytes: int = 8
    remote_source_fraction: Optional[float] = None
    sink_fraction: Optional[float] = None
    unit_weights: bool = False
    low_degree_fraction: Optional[float] = None
    compact: bool = False

    def to_dict(self):
        """Statistics suitable for JSON, without node or edge data."""
        from ._profile_input import read_profile

        return asdict(read_profile(self))


@dataclass(frozen=True)
class Candidate:
    """One ordered placement. Memory is the peak on the busiest device."""

    devices: Tuple[int, ...]
    score: float
    path: str
    memory_per_device: int
    measured_ms: Optional[float] = None
    transfer_gbs: Optional[float] = None
    compute_score: float = 0.0
    launch_score: float = 0.0
    exchange_score: float = 0.0
    estimated_link_gbs: Optional[float] = None
    work_share: Tuple[float, ...] = ()


@dataclass(frozen=True, repr=False)
class Recommendation:
    operation: str
    devices: Tuple[int, ...]
    reason: str
    graph: GraphProfile
    candidates: Tuple[Candidate, ...]
    offline: bool = False
    requires_neighborhood: bool = False
    max_slowdown: float = _width_policy.DEFAULT

    @property
    def count(self):
        return len(self.devices)

    def __repr__(self):
        ids = list(self.devices)
        selection = f"GPUs {ids}" if ids else "no GPU selected"
        return (
            f"{self.operation} on {self.graph.nodes:,} vertices,"
            f" {self.graph.edges:,} edges | {selection} | {self.reason}"
        )

    def to_dict(self):
        """Return graph statistics and independent dictionaries for the groups."""
        # Graph and candidate values are scalars or immutable tuples. Avoid
        # deepcopy of every ID and score, especially on broad inventories.
        if type(self) is not Recommendation or type(self.graph) is not GraphProfile:
            return asdict(self)
        if type(self.candidates) is not tuple or any(
            type(c) is not Candidate
            or type(c.devices) is not tuple
            or type(c.work_share) is not tuple
            for c in self.candidates
        ):
            return asdict(self)
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        data["graph"] = {
            f.name: getattr(self.graph, f.name) for f in fields(self.graph)
        }
        names = tuple(f.name for f in fields(Candidate))
        data["candidates"] = tuple(
            {key: getattr(c, key) for key in names} for c in self.candidates
        )
        return data


def _sample_distance(adj, start, budget):
    # Every discovered distance is a shortest path, including when the
    # expansion budget expires in the middle of a row.
    seen = {start}
    queue = deque([(start, 0)])
    farthest, longest, inspected = start, 0, 0
    while queue and inspected < budget:
        node, level = queue.popleft()
        for other in adj(node) if callable(adj) else adj[node]:
            if inspected >= budget:
                break
            inspected += 1
            if other not in seen:
                seen.add(other)
                farthest, longest = other, level + 1
                queue.append((other, longest))
    return farthest, longest, inspected


def _compact_distances(graph, start, budget):
    # Do not import an extension just to inspect a small graph.
    if budget <= 16384 and "cpp_easygraph" in sys.modules:
        from ._prepared_graph import _native

        probe = getattr(_native(), "_graph_probe_distances", None)
        if probe is not None:
            result = probe(graph._row, graph._col, start, budget)
            if result is not None:
                return result
    row, col = memoryview(graph._row), memoryview(graph._col)

    def neighbors(v):
        return col[row[v] : row[v + 1]]

    return _two_sweeps(neighbors, start, budget)


def _two_sweeps(adj, start, budget):
    far, diameter, inspected = _sample_distance(adj, start, (budget + 1) // 2)
    _, other, used = _sample_distance(adj, far, budget - inspected)
    return max(diameter, other), inspected + used


def _ordinary(G):
    from easygraph.classes.directed_graph import DiGraph
    from easygraph.classes.graph import Graph

    return type(G) is Graph or type(G) is DiGraph


def _native_graph(G):
    """Only built-in mutable native classes have the exact native row order."""
    if not getattr(G, "cflag", False):
        return None
    from easygraph.classes._native_graphs import DiGraphC
    from easygraph.classes._native_graphs import GraphC
    from easygraph.classes._native_graphs import _cpp

    if type(G) in (GraphC, DiGraphC, GraphC.__base__, DiGraphC.__base__) and callable(
        getattr(G, "_gpu_csr", None)
    ):
        return _cpp


def _sample_rows(G, budget, mean, prepared):
    """Estimate cross-cut sources, empty rows and the lower degree tail together."""
    n = len(G)
    if n < 2 or not budget:
        return None, None, None
    half = n // 2
    if getattr(G, "_compact_csr", False):
        if budget <= 16384 and "cpp_easygraph" in sys.modules:
            from ._prepared_graph import _native

            probe = getattr(_native(), "_graph_probe_rows", None)
            if probe is not None:
                result = probe(G._row, G._col, budget, mean)
                if result is not None:
                    return result
        # Endpoints of a sorted CSR row determine whether it crosses the cut.
        # Include isolates in the denominator. They never send a rank.
        vertices = np.linspace(0, n - 1, min(n, budget), dtype=np.int32)
        row = G._row
        degrees = row[vertices + 1] - row[vertices]
        nonempty = vertices[degrees != 0]
        low = G._col[row[nonempty]]
        high = G._col[row[nonempty + 1] - 1]
        return (
            float(np.count_nonzero(np.where(nonempty < half, high >= half, low < half)))
            / len(vertices),
            (len(vertices) - len(nonempty)) / len(vertices),
            float(np.count_nonzero(degrees < mean / 3)) / len(vertices),
        )
    # Dictionary neighbours are unsorted. Select whole rows while bounding
    # both the number of probes and the memory used for label lookup.
    adjacency = G.adj
    target = min(n, 512, max(1, int(budget / max(1.0, mean))))
    stride = (n + target - 1) // target
    if prepared is None:
        rows = [
            (i * stride, adjacency[u]) for i, u in enumerate(islice(G, 0, n, stride))
        ]
    else:
        rows = [(i, adjacency[prepared.labels[i]]) for i in range(0, n, stride)]
    while sum(len(row) for _, row in rows) > budget:
        if len(rows) == 1:
            return None, None, None
        rows = rows[1::2]
    if prepared is not None:
        positions = prepared.index
    else:
        # A standalone recommend() has no prepared graph. Keep only the
        # endpoints needed by this bounded sample, even on million-node inputs.
        needed = {v for _, row in rows for v in row}
        if not needed:
            return 0.0, 1.0, float(mean > 0)
        positions = None
        if n >= 2048 and _ordinary(G) and type(G._node) is dict:
            from ._prepared_graph import _native

            locate = getattr(_native(), "_graph_sample_positions", None)
            if locate is not None:
                positions = locate(G._node, needed)
        if positions is None:
            positions = {v: i for i, v in enumerate(G) if v in needed}
    return (
        sum(any((i < half) != (positions[v] < half) for v in row) for i, row in rows)
        / len(rows),
        sum(not row for _, row in rows) / len(rows),
        sum(len(row) < mean / 3 for _, row in rows) / len(rows),
    )


def _degree_summary(adj, n, directed):
    from ._prepared_graph import _native

    if n >= 2048 and type(adj) is dict:
        summary = getattr(_native(), "_graph_degree_summary", None)
        if summary is not None:
            result = summary(adj, directed)
            if result is not None:
                return result
    degrees = np.fromiter((len(r) for r in adj.values()), np.int64, count=n)
    arcs = int(degrees.sum())
    if not directed:
        degrees += np.fromiter((u in row for u, row in adj.items()), bool, count=n)
    total = int(degrees.sum()) if not directed else arcs
    peak = int(degrees.max()) if n else 0
    squares = (
        int(degrees @ degrees)
        if total * peak < 1 << 63
        else sum(int(k) ** 2 for k in degrees)
    )
    return arcs, total, peak, squares


def _row_summary(row):
    """Max, sum of squares, and the first vertex with a nonempty adjacency."""
    from ._prepared_graph import _native

    summary = (
        getattr(_native(), "_graph_row_summary", None)
        if len(row) >= 1 << 18 or "cpp_easygraph" in sys.modules
        else None
    )
    if summary is not None:
        result = summary(row)
        if result is not None:
            return result
    maximum = squares = 0
    first = -1
    chunk = 1 << 18
    for lo in range(0, len(row) - 1, chunk):
        degree = np.diff(row[lo : lo + chunk + 1]).astype(np.int64)
        peak = int(degree.max())
        if peak and first < 0:
            first = lo + int(np.argmax(degree > 0))
        maximum = max(maximum, peak)
        squares += int(degree @ degree)
    return maximum, squares, first


def graph_profile(G, *, sample_edges=4096):
    """Return exact size and out-degree statistics plus a bounded BFS estimate.

    Degree centrality is maximum (out-)degree divided by n-1. An undirected
    loop contributes two to degree. The distance bound is over reachable
    pairs; it is not an exact diameter or a connectivity test.
    """
    return _profile(G, sample_edges)


def _profile(G, sample_edges=4096, prepared=None, *, sizing_only=False):
    G = workflow_graph(G)
    budget = index(sample_edges)
    if budget < 0:
        raise ValueError("sample_edges must be nonnegative")
    if G.is_multigraph():
        raise TypeError("GPU profiles require a simple Graph or DiGraph")
    generation = getattr(G, "_mutation_generation", None)
    directed, n = G.is_directed(), len(G)
    compact = getattr(G, "_compact_csr", False)
    cache = None
    diameter = inspected = 0
    native = None
    if not compact:
        probe = getattr(_native_graph(G), "_graph_native_profile", None)
        if probe is not None:
            if prepared is not None and prepared.generation != generation:
                raise RuntimeError("Graph changed while profiling")
            # Two full sweeps over a graph with signed 32-bit node IDs fit.
            native = probe(G, 0 if sizing_only else min(budget, (1 << 63) - 1))
    if compact:
        if budget == 4096 and G._profile is not None:
            return G._profile
        adj = G._neighbors
        edges, arcs = G.number_of_edges(), len(G._col)
        peak, squares, first = getattr(G, "_summary", None) or _row_summary(G._row)
        total = arcs if directed else 2 * edges
    elif native is not None:
        arcs, total, peak, squares, diameter, inspected, sample = native
        edges = arcs if directed else total // 2
    else:
        if budget == 4096 and generation is not None and _ordinary(G):
            # Topology writes replace this dictionary. A completed traversal
            # may raise the known distance bound without a graph mutation.
            cache = G.cache
            value = cache.get("__eggpu_graph_profile")
            if value is not None and value[0] == generation:
                profile = value[1]
                observed = cache.get("__eggpu_observed_hops", 0)
                if observed > profile.diameter_lower_bound:
                    profile = replace(profile, diameter_lower_bound=observed)
                    cache["__eggpu_graph_profile"] = generation, profile
                return profile
        adj = G.adj
        arcs, total, peak, squares = _degree_summary(adj, n, directed)
        edges = arcs if directed else total // 2
    avg = total / n if n else 0.0
    cv = sqrt(max(0, squares * n - total * total)) / total if total else 0.0
    if sizing_only:
        # A fixed placement can reuse a full profile but must never cache
        # a size-only estimate as a sampled profile for a later choice.
        budget = 0
        cache = None
    if native is None and budget and arcs:
        if compact:
            diameter, inspected = _compact_distances(G, first, budget)
        else:
            source = next(u for u, row in adj.items() if row)
            diameter, inspected = _two_sweeps(adj, source, budget)
    if budget:
        observed = (
            getattr(G, "_observed_hops", 0)
            if compact
            else getattr(G, "cache", {}).get("__eggpu_observed_hops", 0)
        )
        diameter = max(diameter, observed)
    if native is None:
        remote, sinks, light = _sample_rows(G, budget, avg, prepared)
    else:
        remote, sinks, light = sample or (None, None, None)
    if generation != getattr(G, "_mutation_generation", None):
        raise RuntimeError("Graph changed while profiling")
    profile = GraphProfile(
        n,
        edges,
        arcs,
        directed,
        avg,
        peak,
        cv,
        peak / max(1, n - 1),
        diameter,
        inspected,
        G._weight_bytes if compact else 8,
        remote,
        sinks,
        compact and G._weight is not None and not G._nonunit,
        light,
        compact,
    )
    if compact and budget == 4096:
        # CSR topology is immutable. A weight representation change invalidates
        # this descriptor, even though a same-width update need not.
        G._profile = profile
    elif cache is not None and cache is G.cache:
        cache["__eggpu_graph_profile"] = generation, profile
    return profile


def _selections(graph, op, params, *, profile, dense):
    """Freeze reusable inputs before looking up a workflow's measured timings."""
    if op == "ego_metrics":
        params["metrics"] = ego_names(params.get("metrics"))
    paths = op in ("sssp", "bellman_ford")
    if paths and "source" in params and "sources" not in params:
        params["sources"] = (params.pop("source"),)
    if op in ("bfs", "dijkstra"):
        if "source" not in params:
            return
        labels = (params["source"],)
    elif paths or op in ROW_METRICS:
        key = "sources" if paths or op in ("bc", "closeness") else "nodes"
        labels = params.get(key)
        if labels is None or (key == "nodes" and dense):
            # validate_output already froze and checked dense ego columns.
            return
        if op == "lcc":
            if not profile and labels in graph:
                return
            if isinstance(labels, (str, bytes)) or not isinstance(labels, Iterable):
                if not profile:
                    raise ValueError(f"Node {labels!r} for {op} is not in the graph")
                params[key] = (labels,)
                return
            # As in the workflow compiler, a batch must not become a tuple vertex.
            if not isinstance(labels, (tuple, list, range)):
                labels = list(labels)
        elif not isinstance(labels, range):
            labels = tuple(dict.fromkeys(labels)) if paths else tuple(labels)
        params[key] = labels
    else:
        return
    # A portable profile describes sizes, not the caller's label domain.
    if not profile:
        for label in labels:
            if label not in graph:
                kind = "Source node" if paths or op in ("bfs", "dijkstra") else "Node"
                raise ValueError(f"{kind} {label!r} for {op} is not in the graph")


def _ordinary_reason(graph, op, params, profile=None):
    """Inputs the cooperative dispatcher leaves to the ordinary backend."""
    if params.get("n_workers") is not None:
        return "n_workers uses the ordinary backend"
    if not isinstance(params.get("weight"), (str, type(None))):
        return "Custom weights use the ordinary backend"
    if getattr(graph, "cflag", False) and (
        _native_graph(graph) is None
        or getattr(graph, "_mutation_generation", None) is None
    ):
        return "Native graph input uses the ordinary backend"
    if (op == "scc" and not graph.is_directed()) or (
        op == "mst" and graph.is_directed()
    ):
        return "Graph direction requires the ordinary backend"
    if (
        (op == "ego_metrics" or op in EGO_NAMES)
        and getattr(graph, "_compact_csr", False)
        and not graph.is_directed()
    ):
        # Undirected CSR stores each loop once and every other edge twice.
        loops = (
            2 * profile.edges - profile.arcs
            if profile is not None
            else getattr(graph, "_loops", None)
        )
        if loops:
            nodes = params.get("nodes")
            n = profile.nodes if profile is not None else len(graph)
            # A local selection can avoid building the full mutual projection.
            if nodes is None or (
                len(nodes) >= n and _cardinality(profile, op, params) == n
            ):
                return "Self-loop structural-hole queries use the ordinary backend"
    return None


def _sizing_params(graph, op, params):
    """Size the effective request without changing the caller's arguments."""
    if op == "lcc" and params.get("nodes") is not None and params["nodes"] in graph:
        return dict(params, nodes=(params["nodes"],))
    if getattr(graph, "_eggpu_bulk_csr", False):
        from ._prepared_graph import _bulk_adjacency
        from ._prepared_graph import _bulk_path_params

        return _bulk_path_params(_bulk_adjacency(graph), op, params)
    return params


def _cardinality(p, op, params, dense=False):
    if op in ("bfs", "dijkstra"):
        return 1
    key = "sources" if op in ("bc", "closeness", "sssp", "bellman_ford") else "nodes"
    items = params.get(key)
    if items is None:
        return 1 if op in ("sssp", "bellman_ford") else p.nodes
    if (
        not dense
        and (op == "ego_metrics" or op in EGO_NAMES)
        and not isinstance(items, range)
    ):
        # Python ego scores are keyed by label. Dense columns are already unique.
        return len(set(items))
    try:
        return len(items)
    except TypeError:
        return 1


def _work(p, op, count, weighted):
    """Approximate independent work in units of a million adjacency visits."""
    arcs = (p.nodes + p.arcs) / 1e6
    # A few dominant hubs increase variance even at the same mean degree.
    concentration = min(1.0, p.max_degree_centrality)
    skew = min(5.0, p.degree_cv) * (1.0 + concentration)
    distance = max(1, p.diameter_lower_bound)
    if op in ("bc", "closeness"):
        return 0.0  # Requires the actual device count and batch layout.
    if op in ("sssp", "bellman_ford", "bfs", "dijkstra"):
        # One traversal has a fixed latency and a grid barrier per level.
        # Multiple sources use the batched estimator below.
        levels = min(128, max(0, distance - 4))
        return count * (0.90 + 0.15 * levels + arcs * (2 if weighted else 1))
    if op in (
        "effective_size",
        "efficiency",
        "constraint",
        "hierarchy",
        "ego_metrics",
        "lcc",
    ):
        if (
            op == "ego_metrics"
            and p.compact
            and not p.directed
            and not weighted
            and count == p.nodes
            and p.nodes <= 1 << 18
            and p.arcs <= 1 << 21
        ):
            # The compiled kernel splits a center's neighbors across a warp.
            # Estimate all two-hop visits from the degree moments already in
            # the profile. Keep the existing cap for extremely skewed inputs.
            pairs = p.arcs * p.mean_degree * (1 + p.degree_cv**2)
            serial = arcs * (1 + skew * skew) * max(1, p.mean_degree / 10)
            return min(serial, arcs + pairs / 32e6)
        return (
            arcs
            * count
            / max(1, p.nodes)
            * (1 + skew * skew)
            * max(1, p.mean_degree / 10)
        )
    if op == "pr":
        return arcs * (1 + skew / 2)
    return arcs


def _weighted(p, op, params):
    if p.unit_weights and op in (
        "bc",
        "closeness",
        "sssp",
        "dijkstra",
        "bellman_ford",
        "pr",
    ):
        return False
    return p.weight_bytes > 0 and (
        params.get(
            "weight",
            "weight" if op in ("dijkstra", "sssp", "bellman_ford", "mst") else None,
        )
        is not None
    )


def _neighborhood_bytes(p, op, weighted, items):
    """Upper bound for the checked local CSR path, independent of graph size."""
    if (
        op
        not in (
            "effective_size",
            "efficiency",
            "constraint",
            "hierarchy",
            "ego_metrics",
        )
        or not p.compact
        or p.nodes < 1 << 15
        or max(p.nodes, p.arcs) >= 1 << 31
        or not 0 < items <= min(4096, p.nodes // 64)
        or (weighted and p.weight_bytes != 1)
    ):
        return None
    # Same ceilings as graph_neighborhood.h, after mutual projection.
    n = min(1 << 19, p.nodes // 8)
    entries = (2 if p.directed else 1) * min(p.arcs, 1 << 22)
    # A local projection has 32-bit indices and at most 16-bit ties.
    # Charge all partials and four result rows to a single device.
    groups = (entries + 31 * items) // 32
    view = 4 * (n + 1) + 16 * n + (6 if weighted else 5) * entries
    work = 28 * groups + 4 * (items + 1) + 40 * items
    return int(1.2 * ((192 << 20) + view + work))


def _owner_bytes(p, op, items, dense, width):
    # A single row can own its traversal buffer. A complete matrix must
    # fit on the first device, including when a host solver uploads it.
    if dense != "cupy" or items <= 1:
        return 0
    if op in ("sssp", "bellman_ford"):
        return 8 * p.nodes * items
    if op == "closeness" and width > 1:
        return 8 * items
    return 0


def _memory(p, op, width, weighted, items=1, *, device_rows=False):
    # Include both CSR directions, working vectors and allocator headroom.
    # Replicated layouts must fit individually, not just in aggregate.
    n, m = p.nodes, p.arcs
    overhead = 192 << 20
    if (
        op in ("constraint", "hierarchy", "ego_metrics")
        and not weighted
        and not p.directed
        and 128 < p.max_degree
        and n <= 1 << 18
        and m <= 1 << 21
    ):
        # Inverse degrees, row locations and at most one bitmap per 256 arcs.
        # All shards use the same mutual projection, even for a small output.
        index = 4 * ((n + 31) // 32) * (m // 256)
        overhead += 12 * n + 4 + min(8 << 20, index)
    if op == "wcc":
        shard = min(m, ceil(m / width) + p.max_degree)
        # Parent, seed, sparse return packet, temporary row spans and
        # incoming merge buffer. Local and remote packed pairs together
        # cover at most n rows on each card. Allow all n even on a
        # skewed partition. The multi-card allowance already includes it.
        packed = 8 if n >= 1 << 18 and m >= 6 * n else 0
        base = overhead + 4 * shard + n * (14 + packed if width == 1 else 36)
        return int(base * 1.2)
    if op in ("bfs", "sssp", "dijkstra", "bellman_ford"):
        depth = source_batch(n, m, items, width, weighted)
        queued = frontier_workspace(n, m, items, width, weighted)
        if device_rows and op != "bfs" and (items == 1 or items >= width):
            # Each producer can widen a live stripe of FP32 distances to
            # FP64 before copying it to the owner. Ungrouped launches share
            # one queue and may stage up to 16 MiB of FP32 rows.
            # Weighted FP32 requires an integer cost above 255 with n*cost < 2**24.
            if (not weighted and n < 1 << 24) or (
                weighted and p.weight_bytes > 1 and n < 1 << 16
            ):
                rows = (items + width - 1) // width
                staged = max(1, min(16, rows, (4 << 20) // max(1, n)))
                queue = 4 * queue_words(n, m)
                queued = max(queued, depth * (queue + 12 * n), queue + staged * 12 * n)
        elif weighted and dense_path_matrix(n, items, width):
            # The producer can reuse its queue while a previous result
            # buffer (up to 16 MiB) is in flight on the copy stream.
            queued += min(16 << 20, depth * 8 * n)
        base = (
            overhead
            + 4 * (n + 1)
            + (4 + (p.weight_bytes if weighted else 0)) * m
            + queued
        )
        return int(base * 1.2)
    if op in ("kcore", "scc") and max(n, m) < 1 << 31 and (op == "kcore" or width <= 2):
        # Forward and incoming int32 endpoints plus 128-edge tail tasks.
        # The workspace is reused across all waves. Reserve an additional
        # column for the merge, CSR offsets and temporary transpose cursors.
        # SCC additionally keeps two bounded queues of at most n / 3 IDs.
        vectors = 48 if op == "kcore" else 76
        base = overhead + (9 if p.directed else 4) * m + n * vectors
        return int(base * 1.2)
    if op == "pr":
        # During a directed transpose both endpoint arrays are live.
        arc_bytes = 12 if weighted or width > 1 else 8 if p.directed else 4
        # A projected walk may group sources at transpose time. Allow
        # four bytes for the inverse and eight for a reordered vector.
        grouping = (
            12 if p.directed and not weighted and n >= 1 << 20 and m >= 12 * n else 0
        )
        base = overhead + arc_bytes * m + n * (40 + grouping)
        return int(base * 1.2)
    if p.compact and op in (
        "constraint",
        "hierarchy",
        "ego_metrics",
        "efficiency",
        "effective_size",
    ):
        # Every card holds the full mutual projection. Opposite arcs can
        # double the entry count. Integer ties keep int32 neighbor IDs.
        # A floating-point projection uses the same width for both indices.
        # Bound one partial per 32 alters rounded up in each nonempty row,
        # and allow a single shard to receive all of the tiled work.
        entries = 2 * m if p.directed else m
        groups = min(entries, (entries + 31 * n) // 32)
        wide = entries >= (1 << 31) - int(weighted) or n >= (1 << 31) - 1
        index_bytes = 8 if wide else 4
        offsets = index_bytes * (n + 1)
        if weighted:
            # Byte inputs use uint16 for exact reciprocal sums. FP64 input
            # and live widened columns retain the general representation.
            size = 6 if p.weight_bytes == 1 else index_bytes + 8
            view = offsets + size * entries + 16 * n
        else:
            view = offsets + 4 * entries
            if p.directed:
                view += entries + 16 * n
        planes = (
            3 if op in ("ego_metrics", "hierarchy") else 2 if op == "constraint" else 1
        )
        tiles = 4 * (n + 1) + (4 + 8 * planes) * groups
        output = 8 * min(items, n) * (4 if op == "ego_metrics" else 1)
        base = overhead + view + tiles + 8 * min(items, n) + output
        return int(base * 1.2)
    base = overhead + (m * (28 if weighted else 20)) + n * 64
    if op in ("bc", "closeness"):
        # The block path, bitset path and striped traversal run in
        # separate phases. Do not sum mutually exclusive workspaces.
        block = max(centrality_workspace(p), n * (48 if weighted else 16))
        scratch = max(128 << 20, block)
        if weighted or (op == "closeness" and share_source(op, n, m, items, width, p)):
            scratch = max(
                scratch,
                frontier_workspace(
                    n, m, items, width, weighted, dependencies=op == "bc"
                ),
            )
        if not weighted and op == "bc":
            scratch = max(scratch, 20 * n + 24)
        if op == "bc":
            rows = max(1, min(16, ceil(items / width)))
            if brandes_chunk(m, 1, p.max_degree):
                # A smaller actual batch can use a finer split. Include
                # the full cap when it is smaller than the unsplit bound.
                scratch += min(64 << 20, 8 * (1 + (m // 64) * (1 + rows)))
            scratch += 8 * items
        # Closeness outputs depend on the actual source split.
        base += scratch
    if op in (
        "lcc",
        "constraint",
        "hierarchy",
        "ego_metrics",
        "efficiency",
        "effective_size",
    ):
        base += (64 if p.directed else 32) * m + 32 * n
    if op == "mst":
        base += ceil(m * 32 / width) + 64 * n
    return int(base * 1.2)


def _speed(d, op=None):
    # Reported memory clock and bus width distinguish HBM from GDDR cards.
    # Avoid inferring a fast interconnect from a product name or CC.
    bandwidth = d.memory_bandwidth_gbs
    compute = (d.sm_count or 1) * (d.clock_mhz or 1500) / 300000
    if (
        d.cores
        and d.clock_mhz
        and d.fp32_per_fp64
        and op
        in {
            "pr",
            "bc",
            "closeness",
            "lcc",
            "effective_size",
            "efficiency",
            "ego_metrics",
            "constraint",
            "hierarchy",
        }
    ):
        # Peak scalar FP64 relative to ~1.29 TFLOP/s. Use a weak exponent:
        # random gathers and queueing often dominate even a double-precision job.
        double = 2 * d.cores * d.clock_mhz / (1.29e6 * d.fp32_per_fp64)
        compute = sqrt(compute * double)
    traffic = max(0.05, bandwidth / 1000 if bandwidth else compute)
    return max(0.05, traffic**0.7 * compute**0.3)


def _rates(devices, op, speeds=None):
    """Avoid skewing the split for noise or small differences in nominal clocks."""
    if len(devices) < 2 or not all(d.sm_count for d in devices):
        return None
    rates = (
        tuple(_speed(d, op) for d in devices)
        if speeds is None
        else tuple(speeds[d.id] for d in devices)
    )
    return rates if max(rates) >= 1.10 * min(rates) else None


def _device_memory(p, op, params, dense, ids, cards, peak=None):
    """Recover the selected group's per-card needs for preview and calibration."""
    width = len(ids)
    items = _cardinality(p, op, params)
    owner = _owner_bytes(p, op, items, dense, width)
    if peak is None or op == "closeness":
        weighted = _weighted(p, op, params)
        workspace = _memory(p, op, width, weighted, items, device_rows=dense == "cupy")
        if op == "closeness":
            rates = _rates([cards[k] for k in ids], op) if items > width else None
            return _closeness_peaks(p, items, weighted, dense, width, workspace, rates)
    else:
        # Preserve conditional neighborhood estimates from the ranking.
        workspace = peak - owner
    return (workspace + owner,) + (workspace,) * (width - 1)


def _closeness_peaks(p, items, weighted, dense, width, workspace, rates=None):
    """Each worker owns its local vector through the final gather."""
    from ._cooperative_cuda import split_rows

    peaks = [workspace] * width
    for i, lo, hi in split_rows(items, range(width), rates):
        peaks[i] += 8 * (hi - lo)
    peaks[0] += _owner_bytes(p, "closeness", items, dense, width)
    # A named column on an ordinary graph can prove unit at execution.
    # Fixed devices can try bitsets before a diameter sample is attached.
    if (not weighted or not p.compact) and bit_parallel_closeness(
        p.nodes, p.arcs, items
    ):
        # Bitsets keep int32 IDs and a trailing depth scalar. Even a single
        # shard is a view, so rows() copies it before checking the result.
        # A depth-limit retry can instead use the ordinary split above.
        for i, lo, hi in split_rows(items, range(width), rates, tile=32):
            need = workspace + 12 * (hi - lo) + 8
            if i == 0 and dense == "cupy":
                need += 9 * items  # FP64 copy and the result >= 0 mask
            peaks[i] = max(peaks[i], need)
    return tuple(peaks)


def _host_costs(p, op, devices, items, weighted):
    """A bounded tie-breaker for measured host paths on large graphs.

    Compare a cold forward upload plus the result. Actual layout expansion
    and reuse vary by operation, so use a quarter of the relative gap and
    cap the penalty below the 10% cache-affinity window. Measurements of
    whole graph requests still supersede this prior.
    """
    if (
        p.nodes + p.arcs < (1 << 19)
        or len(devices) < 2
        or not all(d.upload_gbs and d.download_gbs for d in devices.values())
    ):
        return {}
    upload = 4 * (p.nodes + p.arcs + 1) + (p.weight_bytes * p.arcs if weighted else 0)
    results = p.nodes * (4 if op in ("bfs", "wcc", "scc", "kcore") else 8)
    if op in ("sssp", "bellman_ford"):
        results *= max(1, items)
    costs = {
        d.id: upload / d.upload_gbs + results / d.download_gbs for d in devices.values()
    }
    fastest = min(costs.values())
    return {d: min(0.08, 0.25 * (cost / fastest - 1)) for d, cost in costs.items()}


@lru_cache(maxsize=64)
def _slot_scale(width, generation):
    scale = (width or 16) / 16 * 2 ** ((generation or 4) - 4)
    return max(0.01, min(1.5, scale))


def _slot(d):
    """Relative PCIe capacity. Use a Gen4 x16 prior for missing attributes."""
    return _slot_scale(d.pcie_width, d.pcie_gen)


def _pair(a, b, link):
    """One directional throughput prior, overridden by a completed link probe."""
    return _link_rate(min(_slot(a), _slot(b)), link)


def _link_rate(slot, link):
    if not link or not link.peer:
        path, prior = "host staging", 9.0 * slot
    elif link.path.startswith("NV"):
        # Prefer the observed number of active links to a model-wide
        # aggregate. A switch path does not always expose the link count.
        lanes = link.nvlinks or link.switch_ports
        if not lanes and link.path[2:].isdigit():
            lanes = int(link.path[2:])
        switch = link.switch_ports or link.path == "NVSwitch"
        path = "NVSwitch" if switch else "NVLink"
        prior = min(240.0, 160.0 * lanes / 12) if lanes else 40.0
    elif link.path in ("PIX", "PXB"):
        path, prior = "PCIe peer", 24.0 * slot
    else:
        path, prior = "cross-bridge peer", 15.0 * slot
    measured = link and link.transfer_gbs
    return path, measured or prior, bool(measured)


def _fabric(devices, routes):
    if len(devices) == 1:
        return "local", None, False
    if len(devices) == 2:
        a, b = devices
        return routes[(a, b) if a < b else (b, a)]
    pairs = [routes[pair] for pair in combinations(sorted(devices), 2)]
    path, rate, _ = min(pairs, key=lambda p: p[1])
    # A partially measured fabric still uses every observed rate. Label
    # the overall bottleneck as measured only after testing every pair.
    return path, rate, all(sampled for _, _, sampled in pairs)


def _subsets(ordered, width, routes, wide=None):
    n = len(ordered)
    if width == 1 or n <= 8 or (width == 2 and n <= 32):
        return combinations(ordered, width)
    return _neighborhoods(ordered, width, routes, wide)


def _neighborhoods(ordered, width, routes, wide):
    # Keep the strongest compute group even when its links are slower.
    # Also consider a group maximizing the weakest of *all* its links.
    seen = set()
    prefix = tuple(ordered[:width])
    seen.add(prefix)
    yield prefix
    if width == len(ordered):
        return
    if len(ordered) <= 64:
        from ._link_groups import LinkGroups

        key = tuple(ordered)
        if wide is None:
            wide = {}
        if key not in wide:
            wide[key] = LinkGroups(ordered, routes)
        groups = wide[key]
        if len(ordered) <= 32 or width <= 4:
            best = groups.best(width)
            if best not in seen:
                seen.add(best)
                yield best
        for subset in groups.stars(width):
            if subset not in seen:
                seen.add(subset)
                yield subset
        return
    # One star per anchor is particularly useful for WCC. Keep the same
    # speed order as a direct evaluation of these devices in isolation.
    for leader in ordered:
        nearest = sorted(
            (d for d in ordered if d != leader),
            key=lambda d: -routes[min(leader, d), max(leader, d)][1],
        )
        group = {leader, *nearest[: width - 1]}
        subset = tuple(d for d in ordered if d in group)
        if subset not in seen:
            seen.add(subset)
            yield subset


def _with_history(candidates, measured, feasible, width):
    # Measurements made with other devices busy may not appear in the
    # current shortlist. Retain the original ordered IDs only if all fit.
    valid = set(feasible)
    seen = set()
    for group in candidates:
        seen.add(group)
        yield group
    for group in measured:
        if (
            len(group) == width
            and group not in seen
            and len(set(group)) == width
            and valid.issuperset(group)
        ):
            yield group


def _staged_bytes(p):
    sinks = 0.2 if p.sink_fraction is None else p.sink_fraction
    shared = p.nodes >= 1 << 18 and p.arcs >= 6 * p.nodes
    changed = sinks * (0.35 if (p.remote_source_fraction or 0.0) < 0.25 else 0.60)
    return min(4, 8 * changed) if shared else (4.0 if p.nodes < 1 << 18 else 1.0)


def _component_fabric(p, subset, routes, fixed=False):
    """Choose the root of the actual WCC merge, not an all-to-all clique.

    Each local forest is merged serially into the first GPU. Peers read a
    full parent array. A staged merge can instead send changed roots or
    masks. Compare total traffic along these spokes. Keep the existing
    device order on ties, including the faster device first for two GPUs.
    """
    staged_bytes = _staged_bytes(p)

    if len(subset) == 2:
        # A two-device forest always keeps the first root.
        path, rate, measured = _fabric(subset, routes)
        cost = (staged_bytes if path == "host staging" else 4.0) / rate
        return subset, path, rate, measured, cost

    def incoming(root):
        return [
            routes[(root, k) if root < k else (k, root)] for k in subset if k != root
        ]

    def transfer(links):
        # Equal spokes can arrive in different orders. A last-bit difference
        # must not change the WCC root across Python versions.
        return fsum(
            (staged_bytes if path == "host staging" else 4.0) / rate
            for path, rate, _ in links
        )

    def score(links):
        return transfer(links), -min(r[1] for r in links)

    root, spokes = min(
        ((d, incoming(d)) for d in (subset[:1] if fixed else subset)),
        key=lambda pair: score(pair[1]),
    )
    order = (root,) + tuple(k for k in subset if k != root)
    path, rate, _ = min(spokes, key=lambda r: r[1])
    return order, path, rate, all(r[2] for r in spokes), transfer(spokes)


def _component_cost(p, devices, available, traffic):
    """Work shared by all participants plus the partitionable adjacency scan."""
    width = len(devices)
    nodes = p.nodes / 1.0e6
    arcs = p.arcs / 1.0e6
    scale = min(map(available, devices))
    shared = p.nodes >= 1 << 18 and p.arcs >= 6 * p.nodes
    sinks = p.sink_fraction if p.sink_fraction is not None else 0.2
    # All participants process the sampled forest. With few sinks, two
    # arcs per source can already certify a complete connected component.
    common = (0.14 + 0.14 * min(1.0, sinks * 5)) * nodes
    if shared and sinks == 0:
        scan = 0.04 * nodes
    else:
        # Uncovered sinks force additional irregular joins. If most rows
        # stay local, ordered endpoints are a better seed and are cheaper.
        rate = 0.016 + 0.022 * min(0.75, sinks)
        # Multiple outstanding writes to a very sparse source set can
        # outgrow the read cache even when a contiguous scan is cheap.
        caches = [d.l2_bytes for d in devices if d.l2_bytes]
        if caches and sinks > 0.50:
            spill = 4 * p.nodes / min(caches)
            rate *= 1 + min(2.0, max(0.0, 8 * (spill - 0.75)))
        scan = rate * arcs
    compute = (common + scan / (1 + 0.85 * (width - 1))) / scale
    if width == 1:
        return compute, 0.0, 0.0
    launch = 0.19 * (width - 1)
    merge = nodes * (0.020 * (width - 1) / scale + traffic)
    return compute, launch, merge


def _core_cost(p, devices, available, rate, calls):
    """Model a degree interval on each device, with one merge at the end.

    All workers read the graph and prune up to their lower bound. Variable
    degree levels and small cascading waves can overlap. Nearly regular
    graphs and sources that are mostly sinks have little work to split.
    """
    width = len(devices)
    nodes, arcs = p.nodes / 1e6, p.arcs / 1e6
    common = 1.15 * nodes + 0.42 * arcs
    variation = min(4.0, p.degree_cv)
    if (p.sink_fraction or 0.0) > 0.75:
        variation = min(variation, 1.0)
    # A few hubs alone can inflate variance on a nearly uniform core.
    # Discount that spread if even one third of the mean degree is rare.
    tail = 1.0 if p.low_degree_fraction is None else min(1.0, 4 * p.low_degree_fraction)
    spread = p.mean_degree * variation * (0.1 + 0.9 * tail)
    # Longer paths can entail more peel waves, capped because high
    # diameter alone says little about how many core levels exist.
    cascades = 1.0 + 0.5 * min(2, max(0, p.diameter_lower_bound - 3))
    levels = 0.08 * sqrt(arcs) * spread * cascades
    scale = min(map(available, devices))
    compute = (common + levels / (1 + 0.62 * (width - 1))) / scale
    if width == 1:
        return compute, 0.0, 0.0
    launch = 0.21 * (width - 1)
    if calls:
        launch += (
            1.5
            * 4
            * (nodes + arcs)
            * (width - 1)
            / (10 * min(map(_slot, devices)) * calls)
        )
    return compute, launch, 4 * nodes * (width - 1) / rate


def _strong_cost(p, devices, available, rate, calls):
    """Separate the first forward/reverse sweeps from serial refinement.

    Two cards can split only the initial pair. Later regions and the final
    materialization stay with the owner. Sparse sinks, a long sampled path
    or a cut with few crossing rows favor more overlap. These are bounded
    hints, never evidence for symmetry (the execution path checks all arcs).
    """
    nodes, arcs = p.nodes / 1e6, p.arcs / 1e6
    sinks = p.sink_fraction
    locality = max(
        0.0,
        1
        - 2.5
        * (p.remote_source_fraction if p.remote_source_fraction is not None else 0.5),
    )
    depth = max(0.0, min(1.0, (p.diameter_lower_bound - 3) / 2))
    # Wide, uneven rows also increase the initial dual sweep cost. Even
    # a small distance sample may miss the two independent hub tails.
    skew = 0.65 * min(1.0, p.degree_cv / 2) * min(1.0, p.mean_degree / 12)
    # With very few sinks, the two sweeps often finish together on a
    # single GPU. Avoid a discontinuity between zero sinks and just one
    # in the sample. Saturate the correction near one sink in 128 rows.
    support = sqrt(min(1.0, 128 * sinks)) if sinks else 0.0
    overlap = max(locality, depth, skew) * support * (1 - (sinks or 0.0)) ** 1.5
    paired = (1.1 * nodes + 0.08 * arcs) * (1 + 4 * overlap)
    tail = 0.8 * nodes + 0.04 * arcs
    owner = available(devices[0])
    if len(devices) == 1:
        return (paired + tail) / owner, 0.0, 0.0
    # The fused single-device loop already shares row loads and barriers.
    gain = 0.07 + 0.24 * overlap
    compute = paired * (1 - gain) / min(map(available, devices)) + tail / owner
    launch = 0.25
    if calls:
        # A new peer also needs the forward layout and a full transpose.
        launch += 1.5 * 4 * (nodes + arcs) / (10 * min(map(_slot, devices)) * calls)
    return compute, launch, 4 * nodes / rate


def _shared_rank_input(p, devices, sweeps, preload_weights):
    # Preserve the full charge for a standalone walk or an unknown cache.
    # A later byte-cost traversal also reused the upload for vectors that
    # spilled L2. Keep the gather penalty in the compute term and bound the
    # cold discount to the tested range of the two-device pipeline.
    return (
        preload_weights
        and sweeps >= 40
        and len(devices) == 2
        and p.compact
        and p.weight_bytes == 1
        and p.arcs >= 32 << 20
        and all(d.l2_bytes and 8 * p.nodes <= 5 * d.l2_bytes for d in devices)
    )


def _rank_pressure(p, d):
    if not d.l2_bytes:
        return 1.0
    footprint = 8 * p.nodes / d.l2_bytes
    return 1 + min(3.0, max(0.0, (footprint - 0.8) * 8))


def _rank_sweep_cost(
    p, devices, available, rate, cold_sweeps=0, staged=False, preload_weights=False
):
    """Relative work for one FP64 sweep, independent of graph names.

    The 4090 measurements fit the crossover between few large rows and
    many short rows. The input vector is gathered by source ID. A working
    set that spills out of L2 can expose much more random access latency.
    The smooth, capped penalty is a prior, not a hardware hit-rate counter.
    """
    width = len(devices)
    nodes = p.nodes / 1.0e6
    arcs = p.arcs / 1.0e6
    skew = min(0.25, p.degree_cv / 16 + p.max_degree_centrality)
    local = 0.075 * nodes + 0.018 * arcs * (1 + skew)

    def cost(d):
        return local * _rank_pressure(p, d) / available(d)

    compute = max(map(cost, devices)) / (1 + 0.8 * (width - 1))
    if width == 1:
        return compute, 0.0, 0.0
    launch = 0.13 * (width - 1)
    fraction = p.remote_source_fraction
    if fraction >= 0.60:  # The exchange switches to a contiguous DMA span.
        fraction = 1.0
    # Half of an FP64 vector in each direction on two devices. Penalize
    # additional peers conservatively when only a two-way sample exists.
    exchange = 4 * nodes * fraction * (width - 1) / rate
    if cold_sweeps:
        # The host broadcasts the CSR once. Each extra card still needs a
        # DMA, its own transpose and a communication schedule. Convert the
        # one-time prior into the same cache-scaled units as an FP64 sweep.
        size_mb = 4 * (p.nodes + p.arcs + 1) / 1.0e6
        bandwidth = min(d.upload_gbs or (10 * _slot(d)) for d in devices)
        if staged:
            # A host-mediated run also schedules and synchronizes both
            # directions. Limit speculative scaling to 25% additional
            # throughput per peer until measured or already resident.
            floor = min(map(cost, devices)) / (1 + 0.25 * (width - 1))
            launch += max(0.0, floor - compute - launch - exchange)
        initial = 0.9 * size_mb * max(_rank_pressure(p, d) for d in devices) / bandwidth
        if _shared_rank_input(p, devices, cold_sweeps, preload_weights):
            # Charge only the empirically exposed part of parallel CSR
            # staging when the next traversal shares the uploaded column.
            initial *= 0.15
        launch += (width - 1) * initial / cold_sweeps
    return compute, launch, exchange


def _split_paths(n, count, width, weighted, dense):
    # Device rows go straight to the owner. Only pinned host returns
    # require weighted paths and a matrix inside the staging limits.
    return count > width and (
        dense == "cupy" or (dense and weighted and dense_path_matrix(n, count, width))
    )


def _path_model(p, width, count, weighted, dense, sms):
    depth = source_batch(p.nodes, p.arcs, count, width, weighted)
    pinned = dense is True and weighted and dense_path_matrix(p.nodes, count, width)
    if pinned:
        depth = path_depth(p.nodes, count, width, depth)
    n, m = p.nodes / 1.0e6, p.arcs / 1.0e6
    levels = min(128, max(0, p.diameter_lower_bound - 3))
    # A small graph leaves room for concurrent sources in the same grid.
    # Blend a sublinear fit for concurrent queue work with the linear scan
    # cost. One resident pass uses two 128-thread blocks per SM.
    occupancy = min(1.0, sms * 256 / max(1, p.nodes))

    def predict(batch, speed, rate):
        steps = ceil(batch / depth)
        barriers = steps * (0.055 + 0.008 * levels)
        parallel = (0.7 * n + 0.20 * m + 0.55 * n * min(levels, 12)) * sqrt(
            batch * steps
        )
        linear = batch * (1.05 * n + 0.013 * m)
        work = linear + occupancy * (parallel - linear)
        compute = (barriers + work) / speed
        transfer = batch * 8 * n / (10.0 * rate)
        if pinned and steps > 1 and p.nodes * depth <= 2 << 20:
            # The first launch and last copy cannot overlap. Account for
            # the remaining full waves conservatively on shared PCIe roots.
            transfer -= 0.80 * (1 - 1 / steps) * min(transfer, compute)
        return compute, transfer

    return predict, depth


def _source_cost(p, group, available, count, weighted=True, dense=False, rates=None):
    """Batched paths with a dense result, in relative cost units.

    Synchronization across a stripe is paid once per wave, not once per
    source. Each row still needs its own visits and result delivery.
    """
    width = len(group)
    rows = ceil(count / width)
    predict, depth = _path_model(
        p, width, count, weighted, dense, min(d.sm_count or 0 for d in group)
    )
    waves = ceil(rows / depth)
    shares = ()
    if rates:
        jobs = row_counts(count, rates)
        shares = tuple(k / count for k in jobs)
        waves = ceil(max(jobs) / depth)
        compute, transfer = max(
            (predict(k, available(d), _slot(d)) for k, d in zip(jobs, group)), key=sum
        )
    else:
        compute, transfer = predict(
            rows, min(map(available, group)), min(map(_slot, group))
        )
    launch = 0.10 + (0.09 + 0.01 * waves) * (width - 1)
    return compute, launch, transfer, shares


def _centrality_model(
    p, op, width, available, count, weighted, bits, *, workers=None, tile=1
):
    """Prepare constants once per width, including for optional native filtering."""
    bc = op == "bc"
    hops = p.diameter_lower_bound
    n, m = p.nodes / 1.0e6, p.arcs / 1.0e6
    skew = min(4.0, p.degree_cv)
    narrow = min(32, max(0, hops - 8))
    if bits:
        # One pass advances 32 searches. Every additional bitset
        # iteration still scans all vertices.
        base = 0.020 * (m + 20 * n)
        correction = 1 + skew / 10
        distance = 1.0 + min(3.0, max(0, hops - 12) / 16)
        if workers is not None:
            return (0, tile, base, correction, distance)

        def bitset(d, rows):
            return base * rows * correction * distance / available(d)

        return bitset
    if weighted or share_source(op, p.nodes, p.arcs, count, width, p):
        depth = source_batch(p.nodes, p.arcs, count, width, weighted)
        if bc and not weighted:
            depth = min(16, max(1, (128 << 20) // (20 * p.nodes + 24)))
        if weighted:
            barrier = 0.166 if bc else 0.079
            # Approximate extra synchronizations on deep, sparse graphs.
            barrier += 0.026 * narrow * min(1.0, p.mean_degree / 4) ** 2
            visits = (2.25 * n + 0.11 * m) if bc else (1.25 * n + 0.04 * m)
            fringe = (1.10 * n + 0.30 * m) if bc else (0.52 * n + 0.032 * m)
            # A deep undirected frontier can have several relaxations
            # in flight per hop. Count synchronization once per wave.
            if narrow:
                fringe += (
                    0.020
                    * narrow
                    * max(0, min(1.0, p.mean_degree - 3))
                    * min(1.0, 0.03 / max(0.001, n))
                )
        else:
            barrier = 0.065 if bc else 0.04
            visits = (0.80 * n + 0.05 * m) if bc else (0.53 * n + 0.04 * m)
            fringe = (1.65 * n + 0.035 * m) if bc else (0.5 * n + 0.008 * m)
        # Fewer useful rows are typically reachable in sparse directed graphs.
        reach = max(0.60, 1.0 - (p.sink_fraction or 0.0))
        if not weighted and bc:
            reach *= max(0.5, min(1.0, (p.mean_degree / 2) ** 2))
        if workers is not None:
            return (1, depth, barrier, reach, visits, fringe)

        def grid(d, rows):
            waves = ceil(rows / depth)
            work = waves * barrier + reach * (
                rows * visits + sqrt(rows * waves) * fringe
            )
            return work / available(d)

        return grid

    # Independent blocks plateau at the row storage or execution limit.
    bytes_per_row = max(1, p.nodes * (16 if bc else 4))
    resident = max(1, min(512, centrality_workspace(p) // bytes_per_row))
    if bc:
        latency = (0.080 + 36 * n + 0.86 * m + 0.024 * narrow) * (
            1.0 + 0.1 * max(0, skew - 1.5)
        )
    else:
        latency = 0.042 + 7 * n + 0.12 * m + 0.007 * narrow
    # Brandes' block size can switch between 512 and 1024 threads with
    # batch size. Both use one slot. The 256-thread case depends on the
    # graph alone. Closeness always has the same multiplier.
    threads = centrality_threads(p.nodes, p.arcs, count, bc)
    factor = 3.0 if not bc else min(1.8, 560 / threads) if threads <= 256 else 1.0

    def capacity(d):
        slots = (d.sm_count or 64) * factor
        if bc and not narrow and skew <= 1 and p.mean_degree >= 4:
            cache = (d.l2_bytes or (64 << 20)) / bytes_per_row
            slots = min(slots, max(1.0, 0.38 * cache))
        return slots

    if workers is not None:
        return (2, resident, latency, *map(capacity, workers))

    def blocks(d, rows):
        slots = capacity(d)
        rounds = max(1.0, ceil(rows / resident), rows / slots)
        work = latency * (0.72 * rounds + 0.28 * max(1.0, rows / (slots * 0.5)))
        return work / available(d)

    return blocks


def _centrality_cost(
    p, op, group, available, count, weighted, rates=None, *, work_by_rows=None
):
    """Score the actual traversal layout, including integer wave boundaries.

    The scale is relative to an idle Ada-class card. Each device consumes
    its own source rows. Closeness only returns one scalar per source while
    Brandes returns an entire partial vector from each participating GPU.
    """
    width = len(group)
    bc = op == "bc"
    hops = p.diameter_lower_bound
    bits = (
        not weighted and not bc and bit_parallel_closeness(p.nodes, p.arcs, count, hops)
    )
    n = p.nodes / 1.0e6
    sizes, tile = source_shards(count, width, rates, 32 if bits else 1)
    shares = ()
    if rates:
        jobs = (count + tile - 1) // tile
        shares = tuple(k / jobs for k in sizes)
    if bits and tile == 1:
        # Explicitly more GPUs than words. Each nonempty local shard
        # still launches its own word, including a possible partial word.
        sizes = tuple((rows + 31) // 32 for rows in sizes)
    if work_by_rows is None:
        estimate = _centrality_model(p, op, width, available, count, weighted, bits)
        compute = max((estimate(d, k) for d, k in zip(group, sizes)), default=0.0)
    else:
        if not work_by_rows:
            work_by_rows[None] = _centrality_model(
                p, op, width, available, count, weighted, bits
            )
        estimate = work_by_rows[None]
        compute = 0.0
        for d, rows in zip(group, sizes):
            key = d.id, rows
            if key not in work_by_rows:
                work_by_rows[key] = estimate(d, rows)
            if work_by_rows[key] > compute:
                compute = work_by_rows[key]
    launch = 0.12 + (0.19 if bc else 0.158) * (width - 1)
    exchange = n * 2.9 * (width - 1) if bc else 0.0
    if bc:
        exchange += fsum(0.8 * n / _slot(d) for d in group)
    else:
        exchange += 0.8 * count / 1.0e6 / min(map(_slot, group))
    return compute, launch, exchange, shares


class _NoPlacement(RuntimeError):
    """A requested width has no feasible device set in this snapshot."""


class _Capacity(NamedTuple):
    """Exactly the inputs to the price model for a currently eligible GPU."""

    id: int
    name: str
    available_bytes: int
    fraction: float
    sm_count: int
    clock_mhz: Optional[int]
    cores: Optional[int]
    fp32_per_fp64: Optional[int]
    memory_bandwidth_gbs: Optional[float]
    l2_bytes: Optional[int]
    pcie_gen: Optional[int]
    pcie_width: Optional[int]
    upload_gbs: Optional[float]
    download_gbs: Optional[float]


# Reuse the scalar description across steps. Eligibility is always live.
_capacity = lru_cache(maxsize=256)(_Capacity)


@lru_cache(maxsize=128)
def _admission(p, op, items, weighted, width, dense=False):
    # Index workspace by group size. Keep only safe cuts for rounding
    # live capacity in the score cache.
    matrix = _owner_bytes(p, op, items, dense, 1)
    device_rows = dense == "cupy"
    full = _memory(p, op, 1, weighted, items, device_rows=device_rows)
    limited = _neighborhood_bytes(p, op, weighted, items)
    simple = limited is None and not matrix and op != "closeness"
    if width == 1 and simple:
        return (0, full), None, (full,)
    if width == 2 and simple:
        pair = _memory(p, op, 2, weighted, items, device_rows=device_rows)
        cuts = (full,) if pair == full else tuple(sorted((full, pair)))
        return (0, full, pair), None, cuts
    sizes = [0, full]
    for k in range(2, width + 1):
        sizes.append(_memory(p, op, k, weighted, items, device_rows=device_rows))
    if op == "closeness":
        # Even the largest shard fits if a whole local vector plus a
        # gather fits. Below this bound the cut depends on the team.
        (local,) = _closeness_peaks(p, items, weighted, dense, 1, max(sizes))
        return tuple(sizes), None, (local + _owner_bytes(p, op, items, dense, width),)
    cuts = set(sizes[1:])
    if matrix:
        cuts.update(size + matrix for size in sizes[1:])
    if limited is not None:
        cuts.add(limited)
    return tuple(sizes), limited, tuple(sorted(cuts))


def _supported(inventory, device):
    capability = getattr(device, "capability", None)
    return (
        device.supported
        and getattr(device, "verified", None) is not False
        and (capability is None or capability[0] >= 6)
        and getattr(inventory, "cupy", None) is not False
    )


def _eligible(inventory, allowed=None, active=()):
    """Read one fixed inventory once per dry run, never across admissions."""
    rows = []
    for d in inventory.devices:
        if not _supported(inventory, d) or (
            allowed is not None and d.id not in allowed
        ):
            continue
        # Our own context is not evidence of a competing job. Still check
        # available memory on every snapshot, down to the byte.
        own = (d.id in active or d.context_active) and (d.compute_processes or 0) <= 1
        idle = d.idle
        if idle is False and not own:
            continue
        load = 0 if own else (d.utilization or 0)
        fraction = max(0.05, 1 - load / 100) if load else 1.0
        if idle is None:
            fraction *= 0.85
        free = d.free_bytes if d.free_bytes is not None else d.total_bytes
        rows.append((d, fraction, free, d.memory_bandwidth_gbs))
    return inventory, rows


def _capacities(rows, cuts):
    for d, fraction, free, bandwidth in rows:
        if cuts:
            # Replace only the arithmetic key, never the live device record.
            level = bisect_right(cuts, free)
            free = cuts[level - 1] if level else 0
        yield _capacity(
            d.id,
            d.name,
            free,
            fraction,
            d.sm_count,
            d.clock_mhz,
            d.cores,
            d.fp32_per_fp64,
            bandwidth,
            d.l2_bytes,
            d.pcie_gen,
            d.pcie_width,
            d.upload_gbs,
            d.download_gbs,
        )


def _snapshot_launch(p, op, group, calls, sweeps, staged):
    """Extra startup of a multi-device request relative to a private CSR.

    A fresh process can execute one snapshot without a general GPU session.
    Use rounded two-4090 observations for *relative* costs only. The PR fit
    used a sparse road graph and a much denser directed graph. WCC had no
    stable positive edge slope, so only its output size enters this prior.
    No graph names, device IDs or timings from the current job are cached.
    """
    nodes, arcs = p.nodes / 1.0e6, p.arcs / 1.0e6
    unit = group[:1]
    if op == "pr":
        reference = _rank_sweep_cost(p, unit, lambda d: 1.0, None)[0]
        service = (3 * nodes + 0.4 * arcs) * (sweeps / (20 * calls))
    else:
        reference = _component_cost(p, unit, lambda d: 1.0, 0.0)[0]
        service = 1.25 * nodes
    # Cold context/dispatcher overhead, separate from the CSR upload that
    # the ordinary model already charges. A peer path can avoid staging.
    # A persistent session, measured placement or fixed count never uses it.
    extra = 650.0 if staged else 325.0
    return reference * extra * (len(group) - 1) / (max(0.1, service) * calls)


def _rank(
    p,
    op,
    params,
    inventory,
    *,
    count=None,
    allowed=None,
    active=(),
    measured=None,
    dense=False,
    layout_calls=0,
    preload_weights=False,
    common_limit=None,
    eligible=None,
    transient_csr=False,
    max_slowdown=None,
    order=None,
):
    count = _count(count)
    if max_slowdown is None:
        max_slowdown = _width_policy.current.get()
    links = tuple(inventory.links)
    items = _cardinality(p, op, params, dense)
    weighted = _weighted(p, op, params)
    width = len(inventory.devices)
    cache = not measured and 0 < width <= 8 and len(links) <= 28
    wide_cache = not measured and 8 < width <= 32 and len(links) <= 496
    if cache or wide_cache:
        sizes, limited, cuts = _admission(p, op, items, weighted, width, dense)
    else:
        sizes, limited, cuts = (), None, ()
    if eligible is None:
        _, rows = _eligible(inventory, allowed, active)
    else:
        source, rows = eligible
        if source is not inventory or allowed is not None or active:
            raise ValueError("Expected the same inventory and device filters")
    # Eligibility is live. Do not cache a busy or missing-device reason
    # under an empty tuple shared by unrelated inventories.
    if len(rows) < (count or 1):
        from ._placement_reasons import unavailable

        why = unavailable(inventory, allowed, len(rows))
        if count is not None:
            raise _NoPlacement(
                f"Cannot fit the request on {count} compatible visible GPU(s). {why}"
            )
        return Recommendation(op, (), why, p, (), max_slowdown=max_slowdown)
    if op == "closeness" and cuts and any(row[2] < cuts[0] for row in rows):
        cuts = ()
    cards = tuple(_capacities(rows, cuts))
    first_upload = op == "pr" and layout_calls and not weighted and p.arcs >= (8 << 20)
    sweeps = (
        layout_calls * max(1, min(20, params.get("max_iter") or 20))
        if first_upload
        else 0
    )
    # Cache pure arithmetic only. No graphs, node labels or live handles enter
    # the score cache. Use fewer slots for a larger candidate set.
    score = _cached_score if cache else _wide_score if wide_cache else _score
    return score(
        p,
        op,
        items,
        weighted,
        cards,
        links,
        count,
        dense,
        layout_calls,
        sweeps,
        measured or None,
        bool(preload_weights and first_upload),
        common_limit,
        sizes,
        limited,
        bool(
            transient_csr
            and not count
            and not measured
            and p.compact
            and layout_calls
            and (op == "wcc" or (sweeps and p.remote_source_fraction is not None))
        ),
        max_slowdown,
        order,
    )


def _row_table(ids, width, p, op, count, weighted, dense, devices, available):
    selected = tuple(devices[k] for k in ids)
    if op in ("bc", "closeness"):
        bits = (
            not weighted
            and op != "bc"
            and bit_parallel_closeness(p.nodes, p.arcs, count, p.diameter_lower_bound)
        )
        words = (count + 31) // 32
        clipped = bits and words < width
        model = _centrality_model(
            p,
            op,
            width,
            available,
            count,
            weighted,
            bits,
            workers=selected,
            tile=32 if clipped else 1,
        )
        return words if bits and not clipped else count, model
    if not _split_paths(p.nodes, count, width, weighted, dense):
        return count, None
    models = {}

    def project(index, rows, sms):
        if sms not in models:
            models[sms] = _path_model(p, width, count, weighted, dense, sms)[0]
        card = selected[index]
        return models[sms](rows, available(card), _slot(card))

    return count, project


def _score(
    p,
    op,
    items,
    weighted,
    cards,
    fabric,
    count,
    dense,
    layout_calls,
    sweeps,
    measured,
    preload_weights=False,
    common_limit=None,
    sizes=(),
    limited=None,
    transient_csr=False,
    max_slowdown=_width_policy.DEFAULT,
    order=None,
    *,
    widths_seen=None,
):
    measured = measured or {}
    links = {
        ((x.source, x.target) if x.source < x.target else (x.target, x.source)): x
        for x in fabric
    }
    devices = {d.id: d for d in cards}
    # Compare every scalar in _Capacity except its first field (logical ID).
    # Even equal model names may have different load, memory fits or PCIe rates.
    # Keep templates local to one call and one width. IDs and measured times
    # are always assigned to individual proposals, before the usual ranking.
    uniform = len(cards) > 1 and all(d[1:] == cards[0][1:] for d in cards[1:])
    ids = list(devices)
    if uniform:
        speeds = dict.fromkeys(ids, _speed(cards[0], op))
        if order is None:
            ids.sort()
    else:
        speeds = {k: _speed(d, op) for k, d in devices.items()}
        if order is None and len(ids) > 1:
            ids.sort(key=lambda k: (-speeds[k], k))
    if order is not None:
        positions = {d: i for i, d in enumerate(order)}
        ids = [k for k in order if k in devices]
        if measured:
            measured = {
                group: ms
                for group, ms in measured.items()
                if all(k in positions for k in group)
                and tuple(sorted(group, key=positions.__getitem__)) == group
            }

    def available(d):
        return speeds[d.id] * d.fraction

    host_costs = _host_costs(p, op, devices, items, weighted)
    batch_paths = op in ("sssp", "bellman_ford") and items > 1
    even = op == "closeness" and not _rates(
        [d for d in cards if d.sm_count], op, speeds
    )
    independent = op in ROW_METRICS or batch_paths
    if widths_seen is not None and count in widths_seen:
        options, bounded = widths_seen[count]
        return _describe(
            p,
            op,
            options[0],
            options,
            devices,
            uniform,
            independent,
            host_costs,
            bounded,
            f"user requested {count} GPU(s)",
            max_slowdown,
        )
    work = _work(p, op, items, weighted)
    limit = len(ids)
    if independent:
        limit = min(limit, max(1, items))
    if (
        op == "closeness"
        and not weighted
        and bit_parallel_closeness(p.nodes, p.arcs, items, p.diameter_lower_bound)
    ):
        limit = min(limit, ceil(items / 32))
    if op in ("bfs", "dijkstra", "sssp", "bellman_ford") and items == 1:
        # One frontier that fits locally gains nothing from a per-hop barrier.
        limit = min(limit, 1)
    if op == "scc" and max(p.arcs, p.nodes) < 1 << 31:
        # The fast path has precisely two independent initial directions.
        # Wider row sharding remains available by explicit count or tune().
        limit = min(2, limit)
    if measured:
        limit = max(limit, max(map(len, measured)))
    if common_limit is not None:
        # A native workflow keeps one group across operators. Even a BFS
        # must consider wider groups if other steps benefit from them.
        limit = min(len(ids), common_limit)
    widths = [count] if count else range(1, limit + 1)
    routes = {}
    if widths and widths[-1] > 1:
        # Compute the local PCIe limit once per GPU instead of twice per edge.
        if len(cards) == 2:
            a, b = sorted(ids)
            routes[a, b] = _pair(devices[a], devices[b], links.get((a, b)))
        else:
            slots = {d.id: _slot(d) for d in cards}
            routes = {
                (a, b): _link_rate(min(slots[a], slots[b]), links.get((a, b)))
                for a, b in combinations(sorted(ids), 2)
            }
    # Never choose a conditional fit over a card that can hold the full
    # projection. If no such group fits, admission is checked on the host
    # before the first device allocation for this neighborhood.
    if not sizes:
        limited = _neighborhood_bytes(p, op, weighted, items)
    if limited is not None:
        full = sizes[1] if sizes else _memory(p, op, 1, weighted, items)
        if sum(d.available_bytes >= full for d in cards) >= (count or 1):
            limited = None
    bounded = limited is not None

    def price(subset, path, rate, traffic):
        width = len(subset)
        group = (devices[subset[0]],) if width == 1 else [devices[k] for k in subset]
        shares = ()
        if op in ("bc", "closeness"):
            rates = _rates(group, op, speeds) if items > width else None
            compute, launch, exchange, shares = _centrality_cost(
                p,
                op,
                group,
                available,
                items,
                weighted,
                rates,
                work_by_rows=work_by_rows,
            )
        elif batch_paths:
            rates = None
            if _split_paths(p.nodes, items, width, weighted, dense):
                rates = _rates(group, op, speeds)
            compute, launch, exchange, shares = _source_cost(
                p, group, available, items, weighted, dense, rates
            )
            if not dense:
                # A labeled result owns one Python mapping per source.
                # Its projection is serial and common to all GPU counts.
                compute += 28.0 * items * p.nodes / 1.0e6
        elif op == "pr" and p.remote_source_fraction is not None:
            compute, launch, exchange = _rank_sweep_cost(
                p,
                group,
                available,
                rate,
                sweeps,
                path == "host staging",
                preload_weights,
            )
        elif op == "kcore" and max(p.arcs, p.nodes) < 1 << 31:
            compute, launch, exchange = _core_cost(
                p, group, available, rate, layout_calls
            )
        elif op == "scc" and width <= 2 and max(p.arcs, p.nodes) < 1 << 31:
            compute, launch, exchange = _strong_cost(
                p, group, available, rate, layout_calls
            )
        elif op == "wcc":
            compute, launch, exchange = _component_cost(p, group, available, traffic)
            if (
                layout_calls
                and width > 1
                and p.nodes >= 1 << 18
                and p.arcs >= 6 * p.nodes
            ):
                # _foreign_sample exchanges two int32 endpoints per
                # remote row once, then reuses them for every cycle.
                exchange += 8 * p.nodes * (width - 1) / (1e6 * rate * layout_calls)
        else:
            rates = (
                _rates(group, op, speeds)
                if op in ROW_METRICS and items > width
                else None
            )
            if rates:
                shares = tuple(k / items for k in row_counts(items, rates))
                compute = work * max(
                    share / available(d) for d, share in zip(group, shares)
                )
            else:
                slowest = (
                    available(group[0]) if width == 1 else min(map(available, group))
                )
                parallelism = (
                    items / ceil(items / width) if independent and items else width
                )
                compute = work / max(0.01, slowest * parallelism)
            launch = (width - 1) * 3.0
            communication = 56.0 / rate if rate else 0.0
            if independent:
                exchange = 0.04 * communication * (width - 1)
            else:
                exchange = communication * p.nodes / 1e5 * (width - 1)
                if op in ("pr", "scc", "kcore"):
                    exchange *= max(2.0, min(32, p.diameter_lower_bound))
        if transient_csr and width > 1:
            launch += _snapshot_launch(
                p, op, group, layout_calls, sweeps, path == "host staging"
            )
        if host_costs and not uniform:
            exchange += compute * max(host_costs[k] for k in subset)
        return compute, launch, exchange, shares

    same_routes = uniform and len(set(routes.values())) <= 1
    proposals = []
    wide = {} if len(ids) > 8 else None
    details = None
    # Reuse arithmetic within one width only. Assignment, measurements,
    # fit checks and link descriptions stay specific to the logical GPU IDs.
    labels = None
    independent_price = op in ("bc", "closeness") or batch_paths
    if not uniform and len(ids) >= 4:
        kinds = {}
        classes = {d.id: kinds.setdefault(d[1:], len(kinds)) for d in cards}
        if 2 * len(kinds) <= len(ids):
            labels = classes
    table = None
    if 8 < len(ids) <= 64 and len(widths) > 2 and not same_routes:
        from ._link_groups import RouteTable

        table = RouteTable(ids, routes, _staged_bytes(p) if op == "wcc" else None)
    for width in widths:
        if width > len(ids):
            continue
        need = limited or (
            sizes[width]
            if sizes
            else _memory(p, op, width, weighted, items, device_rows=dense == "cupy")
        )
        owner = _owner_bytes(p, op, items, dense, width)
        # When all groups have the same split, include the local vectors
        # before the bounded search, just like a complete path matrix.
        shared_peaks = None
        if op == "closeness" and (even or width == 1 or items <= width):
            shared_peaks = _closeness_peaks(p, items, weighted, dense, width, need)
        minimum = min(shared_peaks) if shared_peaks else need
        first = shared_peaks[0] if shared_peaks else need + owner
        peak = max(shared_peaks) if shared_peaks else first
        feasible = [k for k in ids if devices[k].available_bytes >= minimum]
        if first > minimum:
            # In a fixed order only workers after a possible owner can help.
            def worker_only(k):
                return devices[k].available_bytes < first

            if order is None:
                feasible.sort(key=worker_only)
            else:
                feasible = list(dropwhile(worker_only, feasible))
        if len(feasible) < width or devices[feasible[0]].available_bytes < first:
            continue
        template = None
        same_price = uniform and (width == 1 or same_routes)
        variants = {} if labels or (uniform and not same_price) else None
        # A row shard has the same cost on a given card across competing
        # teams of one width. Width affects occupancy. Discard the table
        # before evaluating the next width or another live inventory.
        work_by_rows = (
            {} if op in ("bc", "closeness") and 1 < width < len(feasible) >= 4 else None
        )
        choices = _subsets(feasible, width, routes, wide)
        if (
            wide is not None
            and not same_price
            and 8 < len(feasible) <= 16
            and 2 < width < len(feasible)
        ):
            from ._link_groups import TeamWork
            from ._link_groups import expand

            if details is None:
                mode = "rows" if independent_price else op
                if mode != "rows" and op in ROW_METRICS:
                    mode = "metric"
                # The batch estimates use speed, SM count, L2 and PCIe slot.
                # The available memory test has already excluded cards that
                # cannot fit this width. Host penalties are compared separately.
                caps = {
                    d.id: (
                        speeds[d.id],
                        d.fraction,
                        d.sm_count,
                        d.l2_bytes,
                        slots[d.id],
                    )
                    for d in cards
                }
                scaled = mode == "pr" and p.remote_source_fraction is not None
                speeds_by_work = {
                    d.id: (
                        available(d) / _rank_pressure(p, d) if scaled else available(d)
                    )
                    for d in cards
                }

                def startup(k):
                    d = devices[k]
                    initial = (
                        _snapshot_launch(p, op, (d, d), layout_calls, sweeps, False)
                        if transient_csr
                        else 0.0
                    )
                    return _rank_pressure(p, d), d.upload_gbs or 10 * slots[k], initial

                details = (
                    mode,
                    _staged_bytes(p),
                    caps,
                    speeds_by_work,
                    slots,
                    {d.id: d.l2_bytes or float("inf") for d in cards},
                    host_costs,
                    count,
                    TeamWork(
                        items,
                        (p.sink_fraction or 0.0) > 0.50,
                        (sweeps if scaled else 0) if op == "pr" else layout_calls,
                        op,
                        lambda ids, width: _row_table(
                            ids,
                            width,
                            p,
                            op,
                            items,
                            weighted,
                            dense,
                            devices,
                            available,
                        ),
                        p.nodes / 1.0e6,
                        limit,
                        startup,
                    ),
                )
            choices = expand(choices, width, feasible, wide, routes, details)
        if measured:
            choices = _with_history(choices, measured, feasible, width)
        for subset in choices:
            if first > minimum and devices[subset[0]].available_bytes < first:
                continue
            if shared_peaks:
                if peak > minimum and any(
                    devices[k].available_bytes < n for k, n in zip(subset, shared_peaks)
                ):
                    continue
            elif op == "closeness":
                # A fast card may fit the gather alone but not its larger
                # shard as well. Retry other owners only for automatic IDs.
                for i in range(width if owner and order is None else 1):
                    if devices[subset[i]].available_bytes < first:
                        continue
                    team = (subset[i],) + subset[:i] + subset[i + 1 :] if i else subset
                    group = [devices[k] for k in team]
                    rates = _rates(group, op, speeds)
                    required = _closeness_peaks(
                        p, items, weighted, dense, width, need, rates
                    )
                    if all(d.available_bytes >= n for d, n in zip(group, required)):
                        subset = team
                        peak = max(required)
                        break
                else:
                    continue
            # On equal links WCC keeps the first card on every tie. Otherwise
            # determine the actual merge root before matching the link costs.
            if same_price and template is not None:
                path, rate, all_measured, estimate = template
            else:
                traffic = 0.0
                if width == 1:
                    path, rate, all_measured = "local", None, False
                elif op == "wcc":
                    fixed = order is not None or (bool(measured) and subset in measured)
                    if table is not None and width > 2:
                        link = table.component(subset, fixed)
                    else:
                        link = _component_fabric(p, subset, routes, fixed)
                    subset, path, rate, all_measured, traffic = link
                elif table is not None and width > 2:
                    path, rate, all_measured = table.fabric(subset)
                else:
                    path, rate, all_measured = _fabric(subset, routes)
                if variants is not None:
                    key = () if independent_price else (path, rate, traffic)
                    if labels:
                        key += tuple(map(labels.__getitem__, subset))
                    if key not in variants:
                        variants[key] = price(subset, path, rate, traffic)
                    estimate = variants[key]
                else:
                    estimate = price(subset, path, rate, traffic)
                    if same_price:
                        template = path, rate, all_measured, estimate
            compute, launch, exchange, shares = estimate
            proposals.append(
                Candidate(
                    subset,
                    compute + launch + exchange,
                    path,
                    peak,
                    measured.get(subset),
                    rate if all_measured else None,
                    compute,
                    launch,
                    exchange,
                    None if all_measured else rate,
                    shares,
                )
            )
    if measured and op in ("wcc", "closeness"):
        # A reordered root may also be present in an imported timing table.
        proposals = list({c.devices: c for c in proposals}.values())

    def priority(candidate):
        if order is None:
            return candidate.devices
        return tuple(positions[k] for k in candidate.devices)

    if len(proposals) > 1:
        proposals.sort(key=lambda c: (c.score, len(c.devices), priority(c)))
    if not proposals:
        from ._placement_reasons import unfit

        why = unfit(bool(widths) and widths[0] <= len(ids))
        if count is not None:
            raise _NoPlacement(
                f"Cannot fit the request on {count} compatible visible GPU(s). {why}"
            )
        return Recommendation(op, (), why, p, (), max_slowdown=max_slowdown)
    timed = measured and sorted(
        (c for c in proposals if c.measured_ms is not None),
        key=lambda c: (c.measured_ms, len(c.devices), priority(c)),
    )
    if timed:
        condition = _fit_detail(bounded)
        best = min(
            (
                x
                for x in timed
                if x.measured_ms <= (1 + max_slowdown) * timed[0].measured_ms
            ),
            key=lambda x: (len(x.devices), x.measured_ms, priority(x)),
        )
        return Recommendation(
            op,
            best.devices,
            f"measured median {best.measured_ms:.3f} ms, {best.path}{condition}",
            p,
            tuple(proposals),
            requires_neighborhood=limited is not None,
            max_slowdown=max_slowdown,
        )
    if widths_seen is not None and count is None:
        # Only remember widths actually considered and legal in this fit.
        # Explicit widths beyond the automatic limit must still run the model.
        grouped = {}
        for choice in proposals:
            grouped.setdefault(len(choice.devices), []).append(choice)
        widths_seen.update(
            (size, (tuple(rows), bounded)) for size, rows in grouped.items()
        )
    best = proposals[0]
    if count is None and len(best.devices) > 1:
        # Already sorted by score and IDs. The first proposal for a given
        # width wins. Always compare to the original minimum, never to
        # a slower group that has already passed the threshold.
        ceiling = (1 + max_slowdown) * best.score
        for option in proposals:
            if option.score > ceiling:
                break
            if len(option.devices) < len(best.devices):
                best = option
                if len(best.devices) == 1:
                    break
    reason = (
        f"{items} independent rows or sources"
        if independent
        else "synchronized graph iterations"
    )
    if batch_paths:
        depth = source_batch(p.nodes, p.arcs, items, len(best.devices), weighted)
        reason = (
            f"{items} independent sources, up to {depth} simultaneous per GPU,"
            f" {p.diameter_lower_bound} sampled hops,"
            f" {8 * items * p.nodes / (1 << 20):.1f} MiB of FP64 results"
        )
        if not dense:
            reason += ", serial host mapping"
    if op in ("bc", "closeness"):
        width = len(best.devices)
        if (
            op == "closeness"
            and not weighted
            and bit_parallel_closeness(p.nodes, p.arcs, items, p.diameter_lower_bound)
        ):
            mode = "32-source reachability bitsets"
        elif weighted:
            depth = source_batch(p.nodes, p.arcs, items, width, True)
            mode = f"weighted traversal with up to {depth} concurrent rows per GPU"
        elif share_source(op, p.nodes, p.arcs, items, width, p):
            mode = "several blocks per source"
        else:
            mode = "one block per source"
        merge = "one partial vector per GPU" if op == "bc" else "one scalar per source"
        reason = f"{items} sources, {mode}, {merge}"
    if op == "pr" and p.remote_source_fraction is not None:
        reason = f"{p.remote_source_fraction:.1%} sampled sources cross the two-way cut"
        if sweeps:
            reason += f", first upload shared over {layout_calls} PageRank call(s)"
            if _shared_rank_input(
                p, [devices[k] for k in best.devices], sweeps, preload_weights
            ):
                reason += ", byte weights can overlap with rank sweeps"
    if op in ("bfs", "sssp", "dijkstra", "bellman_ford") and items == 1:
        reason = "one source, avoid repeating the traversal on each GPU"
    if op == "kcore" and max(p.arcs, p.nodes) < 1 << 31:
        reason = "local degree peeling"
        if len(best.devices) > 1:
            reason = "parallel core-number intervals and a single vector reduction"
        if layout_calls:
            reason += f", initial layout cost shared over {layout_calls} core call(s)"
    if op == "scc" and len(best.devices) <= 2 and max(p.arcs, p.nodes) < 1 << 31:
        reason = "local reachability and refinement"
        if len(best.devices) == 2:
            reason = (
                "parallel forward and reverse reachability, one label vector to the"
                " owner"
            )
        if layout_calls:
            reason += f", initial layout cost shared over {layout_calls} SCC call(s)"
    if op == "wcc" and p.sink_fraction is not None:
        reason = (
            f"{p.sink_fraction:.1%} sampled rows have no outgoing arcs, component scan"
            " and merge"
        )
    if op == "wcc" and layout_calls and p.nodes >= 1 << 18 and p.arcs >= 6 * p.nodes:
        reason += f", endpoint exchange shared over {layout_calls} component call(s)"
    if transient_csr and len(ids) > 1:
        reason += ", includes extra startup for multiple GPUs on a fresh CSR"
    if count is not None:
        reason = f"user requested {count} GPU(s)"
    return _describe(
        p,
        op,
        best,
        tuple(proposals),
        devices,
        uniform,
        independent,
        host_costs,
        bounded,
        reason,
        max_slowdown,
    )


def _fit_detail(bounded):
    return ", requires a bounded neighborhood, checked before upload" if bounded else ""


def _describe(
    p,
    op,
    best,
    proposals,
    devices,
    uniform,
    independent,
    host_costs,
    bounded,
    reason,
    max_slowdown,
):
    if op == "wcc" and len(best.devices) > 1:
        reason += f", merge on GPU {best.devices[0]}"
    if uniform or len(best.devices) == 1:
        models = devices[best.devices[0]].name
    else:
        models = ", ".join(dict.fromkeys(devices[i].name for i in best.devices))
    reason = (
        f"{reason}, {models}, {best.path}, estimated peak"
        f" {ceil(best.memory_per_device / (1 << 20))} MiB per GPU"
    )
    if host_costs:
        reason += ", host transfers calibrated"
    if best.transfer_gbs is not None:
        reason += f", slowest measured link {best.transfer_gbs:.2f} GB/s"
    elif best.estimated_link_gbs is not None and not independent:
        reason += f", estimated link {best.estimated_link_gbs:.2f} GB/s"
    return Recommendation(
        op,
        best.devices,
        reason + _fit_detail(bounded),
        p,
        proposals,
        requires_neighborhood=bounded,
        max_slowdown=max_slowdown,
    )


_cached_score = lru_cache(maxsize=128)(_score)


@lru_cache(maxsize=8)
def _per_width(*snapshot):
    # Only an automatic run populates these tuples. The bare membership
    # test in _score is safe across calls: entries are never removed or
    # modified, including when this bounded cache evicts a whole snapshot.
    return {}


@lru_cache(maxsize=8)
def _wide_score(p, op, items, weighted, cards, fabric, count, *settings):
    # Reuse an automatic estimate when a user next specifies the number
    # of cards. Recheck live eligibility in _rank. Every input except
    # count (including conditional fit and transient startup) must match.
    # Measured placements bypass both caches.
    snapshot = p, op, items, weighted, cards, fabric
    known = _per_width(*snapshot, *settings) if 8 < len(cards) <= 16 else None
    return _score(*snapshot, count, *settings, widths_seen=known)


def _placement_set(scope, inventory):
    """Narrow live planning and tuning to the current device scope."""
    from ._cooperative import _reservation

    reservation = _reservation.get()
    selected = scope.requested if scope is not None else None
    excluded = scope.rejected if scope is not None else ()
    if reservation is None and not excluded:
        return selected
    pool = None if reservation is None else {d.id for d in reservation[0].devices}
    ids = selected if selected is not None else (d.id for d in inventory.devices)
    return tuple(d for d in ids if (pool is None or d in pool) and d not in excluded)


def _planning_inventory(config, read):
    """Fresh discovery honors the CUDA mask. Recheck it before reusing live IDs."""
    from ._cooperative import _reservation
    from ._cooperative import cuda_devices_hidden

    scope = _reservation.get()
    if scope is not None:
        return scope[0]
    if config is not None and config.inventory is not None:
        if cuda_devices_hidden():
            return _subset(config.inventory, ())
        if not config.inventory_due():
            return config.inventory
    return read()


def recommend(
    G,
    name="pagerank",
    *,
    count=None,
    output=None,
    snapshot=None,
    cycles=None,
    max_slowdown=_width_policy.DEFAULT,
    **params,
):
    """Rank compatible subsets by graph, operation, device load and peer links.

    This runs no graph kernels. count fixes the width. Inside use(devices=...),
    recommendations can use a subset in the supplied order. run() and its
    dry run use all explicitly selected IDs in order. Scores are relative costs.

    With automatic width, prefer the fewest GPUs within max_slowdown of
    the minimum measured median, or of the best score without measurements.
    The default 0.05 allows 5%. Zero asks for the minimum. This preference
    does not guarantee elapsed time or override fixed counts.

    For a fresh single-operation run, cycles gives the planned repetitions.
    Compact layouts can amortize setup across these calls. Omit it to ask
    about reuse in an open session. This never executes or repeats the job.

    Pass an eg.gpu.info() Inventory, a mapping or a JSON path as snapshot
    to simulate placement on that machine. Only known idle devices qualify.
    No local CUDA state or tuning records are used in this mode.

    G may also be a saved GraphProfile for a planning-only estimate. The
    profile has no graph identity, so it cannot use graph-specific timings.
    """

    max_slowdown = _width_policy.validate(max_slowdown)
    op = operation(name)
    profile = None
    if isinstance(G, GraphProfile):
        from ._profile_input import _ProfileView
        from ._profile_input import read_profile

        profile = read_profile(G)
        G = _ProfileView(profile)
    if output is None:
        output = "array" if getattr(G, "_compact_csr", False) else "python"
    validate_output(G, op, params, output)
    dense = array_mode(output)
    _selections(G, op, params, profile=profile is not None, dense=dense)
    calls = 0
    if cycles is not None:
        if isinstance(cycles, (bool, np.bool_)) or index(cycles) < 1:
            raise ValueError("cycles must be a positive integer")
        if _reusable_layout(G, op, params):
            calls = index(cycles)
    offline = snapshot is not None
    config = None
    if offline:
        from ._offline import read_snapshot
        from ._placement_reasons import OFFLINE

        inventory = read_snapshot(snapshot)
    else:
        from ._cooperative import current

        config = current()
        if config is not None and count is None:
            count = config.count
    reason = _ordinary_reason(G, op, params, profile)
    if reason:
        if offline:
            reason = OFFLINE + reason
        if _count(count) is not None:
            raise _NoPlacement(f"Cannot fit the request on {count} GPU(s). {reason}")
        return Recommendation(
            op,
            (),
            reason,
            profile if profile is not None else graph_profile(G),
            (),
            offline=offline,
            max_slowdown=max_slowdown,
        )
    if getattr(G, "_eggpu_bulk_csr", False) and params.get("target") is None:
        # Match dispatch before resolving missing columns for placement and tune().
        G = workflow_graph(G, params.get("weight"))
    sizing = params if profile is not None else _sizing_params(G, op, params)
    allowed = measured = None
    if not offline:
        from ._tuning import _lookup

        inventory = _planning_inventory(config, mygpu)
        allowed = _placement_set(config, inventory)
        if profile is None:
            # A tuple vertex is one row, but its original label keys calibration.
            measured = _lookup(
                G, op, params if op == "lcc" else sizing, dense, inventory
            )
    try:
        plan = _rank(
            profile if profile is not None else graph_profile(G),
            op,
            sizing,
            inventory,
            count=count,
            allowed=allowed,
            active=config.verified if config is not None else (),
            order=config.requested if config is not None else None,
            measured=measured,
            dense=dense,
            layout_calls=calls,
            max_slowdown=max_slowdown,
        )
    except _NoPlacement as exc:
        if offline:
            raise _NoPlacement(f"{OFFLINE}{exc}") from exc
        raise
    return (
        replace(plan, reason=OFFLINE + plan.reason, offline=True) if offline else plan
    )
