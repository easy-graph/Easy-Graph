from operator import index

import easygraph as eg

from easygraph.functions._node_checks import warn_missing as _warn_missing
from easygraph.utils.decorators import *
from easygraph.utils.gpu_runtime import *

from .weakly_connected import _plain_bfs as _weak_bfs


__all__ = [
    "is_connected",
    "number_connected_components",
    "connected_components",
    "connected_components_directed",
    "connected_component_of_node",
]


@not_implemented_for("multigraph")
def is_connected(G):
    """Return whether the graph is connected, ignoring edge direction.

    Parameters
    ----------
    G : easygraph.Graph or easygraph.DiGraph

    Returns
    -------
    is_connected : boolean
        `True` if the graph is connected.

    Examples
    --------

    >>> is_connected(G)

    """
    assert len(G) != 0, "No node in the graph."
    if getattr(G, "_compact_csr", False):
        return number_connected_components(G) == 1
    arbitrary_node = next(iter(G))  # Pick an arbitrary node to run BFS
    traverse = _weak_bfs if G.is_directed() else _plain_bfs
    return len(G) == sum(1 for node in traverse(G, arbitrary_node))


@not_implemented_for("multigraph")
def number_connected_components(G):
    """Count connected components, ignoring edge direction.

    Parameters
    ----------
    G : easygraph.Graph or easygraph.DiGraph

    Returns
    -------
    number_connected_components : int
        The number of connected components.

    Examples
    --------
    >>> number_connected_components(G)

    """
    if getattr(G, "_compact_csr", False):
        from easygraph.gpu._csr_metrics import component_count

        return component_count(G._cpu("wcc", {}, True))
    return sum(1 for component in connected_components(G))


@not_implemented_for("multigraph")
def connected_components(G):
    """Return connected components, ignoring edge direction.

    Parameters
    ----------
    G : easygraph.Graph or easygraph.DiGraph

    Returns
    -------
    connected_components : iterable of sets
        One set of nodes per component.

    Examples
    --------
    >>> connected_components(G)

    """
    if G.is_directed():
        # The native directed binding is Tarjan's SCC algorithm.
        components = eg.weakly_connected_components(G)
        return list(components) if getattr(G, "cflag", False) else components
    return _connected_components_undirected(G)


@hybrid("cpp_connected_components_undirected")
def _connected_components_undirected(G):
    gpu_components = _connected_components_gpu_runtime_dispatch(G)
    if gpu_components is not None:
        return gpu_components
    return _connected_components_python(G)


def _connected_components_python(G):
    """Generate component sets for the CPU path after backend dispatch."""

    seen = set()
    for v in G:
        if v not in seen:
            c = set(_plain_bfs(G, v))
            seen.update(c)
            yield c


def connected_components_directed(G):
    """Return the weakly connected node sets, as in connected_components."""
    components = connected_components(G)
    # Keep native lists and bulk CSR label views intact.
    if getattr(G, "cflag", False) or getattr(G, "_eggpu_bulk_csr", False):
        return components
    return iter(components)


@not_implemented_for("multigraph")
def connected_component_of_node(G, node):
    """Return the component containing *node*, ignoring edge direction.

    Parameters
    ----------
    G : easygraph.Graph or easygraph.DiGraph

    node : object
        The target node

    Returns
    -------
    connected_component_of_node : set
        The component containing *node*. Missing nodes warn and return an empty set.

    Examples
    --------
    Returns the connected component of one node `Jack`.

    >>> connected_component_of_node(G, node='Jack')

    """
    if node not in G:
        _warn_missing(node)
        return set()
    compact = getattr(G, "_compact_csr", False)
    if compact or getattr(G, "_eggpu_bulk_csr", False):
        node = index(node)
    if G.is_directed():
        return set(_weak_bfs(G, node))
    if compact:
        from easygraph import bfs

        return set(bfs(G, node))
    return set(_plain_bfs(G, node))


@hybrid("cpp_plain_bfs")
def _plain_bfs(G, source):
    """
    A fast BFS node generator
    """
    G_adj = G.adj
    seen = set()
    nextlevel = {source}
    while nextlevel:
        thislevel = nextlevel
        nextlevel = set()
        for v in thislevel:
            if v not in seen:
                yield v
                seen.add(v)
                nextlevel.update(G_adj[v])


def _connected_components_gpu_runtime_dispatch(G):
    if not gpu_runtime_enabled():
        return None

    try:
        from easygraph.utils import gpu_eggpu_backend as eggpu_backend

        if eggpu_backend.eggpu_backend_enabled():
            return eggpu_backend.connected_components(G, directed=False)
    except Exception:
        if gpu_strict_errors() or getattr(G, "_eggpu_bulk_csr", False):
            raise
    return None
