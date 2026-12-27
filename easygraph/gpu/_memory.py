"""Prepare immutable range partitions directly from a local EasyGraph graph."""

import math
import operator

from dataclasses import dataclass
from dataclasses import field
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from ._manifest_signatures import sign


def _make_document(g):
    """Describe actual private C++ storage without creating Python edge lists."""
    parts = []
    for d in range(g.partition_count):
        p = g.partition(d)
        files = {}

        def record(key, dtype, count, *, p=p, files=files):
            files[key] = {
                "path": None,
                "storage": "native_memory",
                "dtype": dtype,
                "count": count,
                "byte_size": count * np.dtype(dtype).itemsize,
                "sha256": getattr(p, key + "_sha256"),
            }

        record("offsets", "int32", p.owned_vertex_count + 1)
        record("indices", "int32", p.adjacency_count)
        record("local_to_global", "uint64", p.local_vertex_count)
        record("owners", "int32", p.local_vertex_count)
        if g.weighted:
            record("weights", "float64", p.adjacency_count)
        parts.append(
            {
                "partition_id": p.partition_id,
                "device_id": p.device_id,
                "owned_vertex_count": p.owned_vertex_count,
                "halo_vertex_count": p.halo_vertex_count,
                "adjacency_count": p.adjacency_count,
                "cut_edge_count": p.cut_edge_count,
                "ownership": {
                    "encoding": "range",
                    "vertex_begin": p.vertex_begin,
                    "vertex_end": p.vertex_end,
                },
                "files": files,
            }
        )
    graph = {
        "id": g.graph_id,
        "generation": g.generation,
        "vertex_count": g.vertex_count,
        "edge_count": g.edge_count,
        "adjacency_count": g.adjacency_count,
        "directed": g.directed,
        "weighted": g.weighted,
    }
    view = {"orientation": g.view_orientation, "weight_key": g.weight_key or None}
    doc = {
        "format": "egmgpu-partitioned-csr",
        "version": 1,
        "snapshot_storage": "native_memory",
        "graph": graph,
        "partitions": parts,
        "view": view,
        "partitioning": {"ownership_encoding": "range"},
        "indexing": {
            "endianness": "little",
            "global_vertex_dtype": "uint64",
            "index_dtype": "int32",
            "offset_dtype": "int32",
        },
    }
    topology, weight, signature = sign(doc)
    graph["topology_sha256"] = topology
    if g.weighted:
        graph["weight_sha256"] = weight
    view["signature"] = signature
    return doc


def _id(value):
    if value is None:
        return str(uuid4())
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError("Expected a nonempty graph_id string without NUL")
    return value


def _partition_array(graph, partition, column, start, stop):
    if not isinstance(column, str):
        raise TypeError("Expected a column name")
    if any(isinstance(x, (bool, np.bool_)) for x in (partition, start, stop)):
        raise TypeError("Partition and bounds must be integers")
    rank = operator.index(partition)
    if not 0 <= rank < graph.partition_count:
        raise IndexError("Partition outside this graph")
    export = getattr(graph.partition(rank), "_column", None)
    if export is None:
        raise NotImplementedError(
            "Rebuild the native extension to export NumPy columns"
        )
    return export(column, slice(start, stop))


@dataclass(frozen=True, eq=False)
class PreparedInput:
    """A host snapshot for Session.native or Session.native_static.

    Native arrays are immutable. The graph can change or go out of scope after
    preparation. Positions and results use this snapshot's original node order.
    No CUDA context or temporary files are needed to create a snapshot.
    """

    _native: object = field(repr=False)
    nodes: object = field(repr=False)
    _index: object = field(repr=False)
    _summary: object = field(default=None, repr=False)
    _partition: str = field(default="vertices", repr=False)
    _column: object = field(default=None, repr=False)
    _eggpu_prepared = True

    @property
    def graph_id(self):
        return self._native.graph_id

    @property
    def devices(self):
        g = self._native
        return tuple(g.partition(d).device_id for d in range(g.partition_count))

    @property
    def document(self):
        """New metadata dictionary each time. Edits cannot change this snapshot."""
        import cpp_easygraph as cpp

        g = self._native
        if (
            not isinstance(g, cpp._EGMGPUMultiPartitionGraph)
            or g.snapshot_origin != "memory_csr"
        ):
            raise TypeError("Expected the result of eg.gpu.prepare")
        doc = _make_document(g)
        if (
            doc["view"]["signature"] != g.view_signature
            or doc["graph"]["topology_sha256"] != g.topology_signature
            or doc["graph"].get("weight_sha256") != (g.weight_signature or None)
        ):
            raise ValueError("Prepared input signatures disagree with private storage")
        return doc

    def partition_array(self, partition, column, *, start=0, stop=None):
        """Copy a local CSR column or a Python slice into a new NumPy array.

        Partitions are zero-based in devices order. Columns are offsets,
        indices, local_to_global, owners, owned_global_ids or weights.
        A range partition stores ownership by its bounds, so owned_global_ids
        can be empty. Indices are local positions. Mutating the returned
        array never changes a snapshot.
        """
        return _partition_array(self._native, partition, column, start, stop)

    def topology(self, *, graph_id=None):
        """Share the outgoing CSR with an unweighted BFS or PageRank input."""
        return PreparedInput(
            self._native._topology(_id(graph_id)),
            self.nodes,
            self._index,
            self._summary,
            self._partition,
        )

    def run(self, sequence="w1", **options):
        """Run this snapshot with the same options as eg.gpu.run(self, ...).

        A new call starts from the original graph. Pass output="array" to
        collect results in self.nodes order, or dry_run=True to inspect the
        planned steps without opening a GPU session.
        """
        from ._pipeline import run

        return run(self, sequence, **options)

    def index(self, node):
        """Translate an original label to a zero-based native source."""
        if self._index is not None:
            return self._index[node]
        if isinstance(node, (bool, np.bool_)):
            raise KeyError(node)
        try:
            i = operator.index(node)
        except TypeError:
            raise KeyError(node) from None
        if not 0 <= i < len(self.nodes):
            raise KeyError(node)
        return i

    def updates(self, changes):
        """Translate (u, v, absolute_weight) triples into native commit positions.

        Undirected edges update both stored directions. Duplicate assignments and
        topology changes are rejected. Reuse the positions for later versions
        derived from the same topology.
        """
        if not self._native.weighted:
            raise ValueError("Weight updates require a weighted snapshot")
        labels = self._index
        if labels is None and type(changes) in (tuple, list) and len(changes) >= 128:
            translate = getattr(self._native, "_numeric_updates", None)
            if translate is not None:
                batch = translate(changes)
                if batch is not None:
                    return batch
        edges = {}
        n = len(self.nodes)
        directed = self._native.directed
        for u, v, value in changes:
            if labels is not None:
                i, j = labels[u], labels[v]
            elif type(u) is int and type(v) is int and 0 <= u < n and 0 <= v < n:
                # Numeric CSR inputs already use the partitioner's ID space.
                i, j = u, v
            else:
                i, j = self.index(u), self.index(v)
            if (i, j) in edges:
                raise ValueError("Repeated edge in a single commit")
            if isinstance(value, (bool, np.bool_)) or value < 0:
                raise ValueError("Expected finite nonnegative weights")
            absolute = float(value)
            if not math.isfinite(absolute):
                raise ValueError("Expected finite nonnegative weights")
            edges[i, j] = absolute
            if not directed:
                edges[j, i] = absolute
        positions = self._native._positions(list(edges))
        return [(d, pos, w) for (d, pos), w in zip(positions, edges.values())]

    def as_dict(self, values):
        """Map a native result array back to the graph's original node labels."""
        if len(values) != len(self.nodes):
            raise ValueError("Result length differs from the input node count")
        return dict(zip(self.nodes, values))


def prepare(
    G,
    *,
    devices=(0,),
    graph_id=None,
    weight=None,
    projection="stored",
    partition="vertices",
):
    """Freeze a graph in native host memory for a later GPU session.

    On ordinary EasyGraph graphs pass weight="weight" (or another attribute)
    to prepare a weighted input. A CSRGraph keeps its own stored weights.
    Use projection="topology" for unweighted outgoing arcs or projection="weak"
    for the symmetric unweighted graph. This function does not select or use
    GPUs. Supply the same visible device IDs when opening the session.
    The default divides vertices equally. Set partition="work" to balance
    the sum of vertices and arcs, preserving row and vertex order.
    Pass the returned input directly to eg.gpu.run() to reuse this host
    partitioning. Each such run starts from this snapshot, including after
    a previous W2 or Q3 run with private updates.
    """
    base, _ = _prepare_projections(
        G,
        devices=devices,
        graph_id=graph_id,
        weight=weight,
        projection=projection,
        partition=partition,
        summarize=True,
    )
    return base


def _prepare_projections(
    G,
    *,
    devices,
    graph_id,
    weight,
    projection,
    weak_id=None,
    unit_costs=False,
    partition="vertices",
    summarize=False,
):
    """Freeze the outgoing and optional weak layouts from one ordered CSR."""
    import cpp_easygraph as cpp

    from ._prepared_graph import PreparedGraph
    from .io import _devices
    from .io import _partition_cuts

    if projection not in ("stored", "topology", "weak"):
        raise ValueError("Expected projection='stored', 'topology' or 'weak'")
    if projection != "stored" and weight is not None:
        raise ValueError("Unweighted projections do not take a weight attribute")
    if not hasattr(cpp, "cpp_egmgpu_prepare_csr"):
        raise RuntimeError("Rebuild cpp_easygraph with native CSR preparation support")
    devices = tuple(devices)
    if any(isinstance(d, (bool, np.bool_)) for d in devices):
        raise ValueError("Expected integer device IDs")
    devices = _devices(devices, len(G))
    directed = G.is_directed()
    if G.is_multigraph():
        raise ValueError("Native preparation requires a simple graph")
    compact = getattr(G, "_compact_csr", False)
    if compact:
        if weight not in (None, "weight"):
            raise ValueError("CSRGraph stores a single weight column")
        row, col, w = G._row, G._col, None
        labels, index = range(len(G)), None
    else:
        saved = PreparedGraph(G, set())
        row, col, w = saved.freeze_csr(weight)
        labels, index = saved.labels, MappingProxyType(saved.index)
    if len(G) > np.iinfo(np.int32).max:
        raise ValueError("Vertex count must fit positive int32")
    col = np.require(col, dtype=np.int32, requirements=["C", "A"])

    def freeze(offsets, indices, weights, name, oriented):
        if weights is not None and weights.dtype != np.uint8:
            weights = np.require(weights, dtype=np.float64, requirements=["C", "A"])
        options = {}
        if not isinstance(partition, str) or partition != "vertices":
            cuts = _partition_cuts(offsets, len(devices), partition)
            if not getattr(cpp, "_eggpu_csr_range_cuts", False):
                raise RuntimeError("Rebuild cpp_easygraph to use partition='work'")
            options["cuts"] = cuts
        native = cpp.cpp_egmgpu_prepare_csr(
            np.require(offsets, requirements=["C", "A"]),
            indices,
            weights,
            devices,
            _id(name),
            oriented,
            **options,
        )
        stats = None
        if summarize:
            from ._planner import _row_summary

            summary = (
                getattr(G, "_summary", None)
                if offsets is row and getattr(G, "_compact_csr", False)
                else None
            )
            stats = tuple((summary or _row_summary(offsets))[:2])
        return PreparedInput(
            native,
            labels,
            index,
            stats,
            partition,
            weight if weights is not None else None,
        )

    def weak(name):
        if len(col) > np.iinfo(np.int32).max:
            raise ValueError(
                "The directed graph must have fewer than 2^31 arcs for weak projection"
            )
        offsets = np.require(row, dtype=np.int32, requirements=["C", "A"])
        offsets, indices = cpp._graph_weak_csr(offsets, col)
        return freeze(offsets, indices, None, name, False)

    if projection == "weak" and directed:
        return weak(graph_id), None
    if compact and projection == "stored":
        # The writer detaches its column before modifying it. Hold the read
        # lease across dtype conversion and the complete native copy.
        with G._read_costs("prepare", "weight") as snapshot:
            w = snapshot._weight
            if weight is not None and w is None:
                if not unit_costs:
                    raise ValueError("CSRGraph has no stored weights")
                w = np.ones(len(col), dtype=np.uint8)
            base = freeze(row, col, w, graph_id, directed)
    else:
        base = freeze(row, col, w, graph_id, directed)
    return base, weak(weak_id) if weak_id is not None else None
