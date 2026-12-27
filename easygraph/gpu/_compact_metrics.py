"""Small graph metrics that can use the session's precompiled CSR kernels."""

import numpy as np

from ._operations import EGO_NAMES
from ._operations import ego_names


ARGUMENTS = {
    "bc": {"weight", "sources", "n_workers", "normalized", "endpoints"},
    "closeness": {"weight", "sources", "n_workers"},
    "lcc": {"weight", "nodes", "n_workers"},
    "mst": {"weight", "algorithm", "ignore_nan"},
    "scc": set(),
    "ego_metrics": {"weight", "nodes", "metrics"},
    **dict.fromkeys(EGO_NAMES, {"weight", "nodes", "n_workers"}),
}


def options_for(graph, op, kw, index=None):
    """Select supported requests before allocating a device layout."""
    sources = kw.get("sources")
    if op == "closeness" and sources is not None:
        if (
            kw.get("weight") is not None
            or kw.get("n_workers") is not None
            or type(sources) not in (list, tuple)
            or not 0 < len(sources) <= len(graph)
        ):
            return None
        # Public direct calls may still contain unknown labels. Let the
        # normal query handler warn and keep missing positions in its result.
        lookup = graph._index if index is None else index
        try:
            return dict(sources=np.array([lookup[v] for v in sources], dtype=np.int32))
        except (KeyError, TypeError):
            return None
    if len(graph) > 32768 and op not in EGO_NAMES and op != "ego_metrics":
        return None
    if op == "scc":
        return {} if graph.is_directed() else None
    if op == "mst":
        if graph.is_directed() or kw.get("weight") not in (None, "weight"):
            return None
        if kw.get("algorithm", "kruskal") not in (
            "kruskal",
            "prim",
            "boruvka",
            "borůvka",
        ):
            return None
        if type(kw.get("ignore_nan", False)) is not bool:
            return None
        return dict(kw)
    if any(kw.get(k) is not None for k in ("weight", "nodes", "sources", "n_workers")):
        return None
    if op == "bc":
        if any(type(kw[k]) is not bool for k in ("normalized", "endpoints") if k in kw):
            return None
        return dict(
            normalized=kw.get("normalized", True), endpoints=kw.get("endpoints", False)
        )
    if op == "closeness":
        return {}
    if graph.is_directed():
        return None
    if op == "lcc":
        return {}
    fields = ego_names(kw.get("metrics")) if op == "ego_metrics" else (op,)
    slots = sum((i + 1) << (4 * EGO_NAMES.index(key)) for i, key in enumerate(fields))
    return dict(fields=fields, slots=slots)


def forest(
    layout, state, dense, weight="weight", algorithm="kruskal", ignore_nan=False
):
    """Reuse the public edge order, including its exact handling of ties."""
    from ._cooperative_topology import _forest_order
    from ._cooperative_topology import _forest_result
    from ._prepared_graph import RequestGraph
    from ._prepared_graph import _UnsupportedWeight

    graph = RequestGraph(state, weight)
    graph.array_output = dense
    try:
        u, v, w = graph.edges(weight)
    except _UnsupportedWeight:
        return None
    ranked = _forest_order(graph, weight, ignore_nan, u, v, w)

    def build():
        edges = np.empty((len(ranked), 2), dtype=np.int32)
        edges[:, 0], edges[:, 1] = u[ranked], v[ranked]
        return edges

    edges = graph.host_cache(("compiled.forest", ignore_nan), build)
    ordered = algorithm in ("boruvka", "borůvka")
    rows = layout._forest(edges, ordered)
    if rows is None:
        return None
    mask = rows[0] >= 0
    chosen = rows[0, mask]
    if ordered:
        chosen = chosen[np.lexsort((chosen, rows[1, mask]))]
    return _forest_result(graph, algorithm, u, v, ranked, chosen)


def centrality(execution, layout, step, op, kw):
    from ._operations import BIT_DEPTH_LIMIT
    from ._operations import bit_parallel_closeness
    from ._operations import centrality_threads
    from ._prepared_graph import RequestGraph

    graph = RequestGraph(execution.state, None)
    n = graph.n
    arcs = len(
        execution.columns[1] if execution.columns is not None else execution.source._col
    )
    bc = op == "bc"
    endpoints = kw.get("endpoints", False)
    hint = graph.host_cache("closeness.depth-limit", dict, dependency=None)
    selected = kw.get("sources")
    count = n if selected is None else len(selected)
    masks = not bc and not hint and bit_parallel_closeness(n, arcs, count)
    pair = step in execution.paired
    result = layout._centrality(
        bc,
        endpoints,
        graph.directed,
        BIT_DEPTH_LIMIT if masks else 0,
        centrality_threads(n, arcs, count, bc),
        pair,
        sources=selected,
    )
    if result is None:
        return None
    values, tail, hops = result
    if hops:
        graph.record_hops(hops)
        if hops >= BIT_DEPTH_LIMIT:
            hint["queue"] = True
    if bc:
        from ._source_reduction import score_factor

        # A path count can overflow on layered graphs. Return control
        # to the normal dispatcher, which has extended-precision recovery.
        if not np.isfinite(values).all():
            return None
        factor = score_factor(n, kw["normalized"], endpoints, graph.directed)
        if factor != 1.0:
            values *= factor
        if pair:
            execution.companion = (step + 1, tail)
    return values
