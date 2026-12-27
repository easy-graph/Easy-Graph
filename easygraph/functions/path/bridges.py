import easygraph as eg

from easygraph.utils.decorators import *


__all__ = ["bridges", "has_bridges"]


@not_implemented_for("multigraph")
@only_implemented_for_UnDirected_graph
def bridges(G, root=None):
    """Generate all bridges in a graph.

    A *bridge* in a graph is an edge whose removal causes the number of
    connected components of the graph to increase.  Equivalently, a bridge is an
    edge that does not belong to any cycle.

    Parameters
    ----------
    G : undirected graph

    root : node (optional)
       A node in the graph `G`. If specified, only the bridges in the
       connected component containing this node will be returned.

    Yields
    ------
    e : edge
       An edge in the graph whose removal disconnects the graph (or
       causes the number of connected components to increase).

    Raises
    ------
    NodeNotFound
       If `root` is not in the graph `G`.

    Examples
    --------

    >>> list(eg.bridges(G))
    [(9, 10)]

    Notes
    -----
    An iterative depth-first search marks a tree edge (u, v) as a bridge
    when the subtree at v has no other path to u or any ancestor of u.
    Time is O(n + m), with O(n) extra storage on a simple graph.
    """
    # Keep the orientation and iteration order of G.edges without materializing
    # its complete list of edge attributes. Store only the (at most n-1) cuts.
    cuts = {}
    for kind, edge in _cut_events(G, root):
        if kind == "bridge":
            u, v = edge
            cuts.setdefault(u, set()).add(v)
            cuts.setdefault(v, set()).add(u)
    adj = G.adj
    for u in G:
        if u in cuts:
            for v in adj[u]:
                if v in cuts[u]:
                    cuts[v].remove(u)
                    yield u, v


def _cut_events(G, root=None):
    """Yield bridges, distinct articulation points and component sizes together."""
    if root is not None and root not in G:
        from easygraph.exception import NodeNotFound

        raise NodeNotFound(f"Node {root} is not in the graph.")
    adj = G.adj
    entered = {}
    low = {}
    cuts = set()
    for start in G if root is None else (root,):
        if start in entered:
            continue
        first = len(entered)
        entered[start] = low[start] = first
        stack = [(start, iter(adj[start]))]
        children = 0
        while stack:
            u, neighbors = stack[-1]
            for v in neighbors:
                if v not in entered:
                    if u == start:
                        children += 1
                    entered[v] = low[v] = len(entered)
                    stack.append((v, iter(adj[v])))
                    break
                if len(stack) > 1 and v == stack[-2][0]:
                    continue
                if entered[v] < low[u]:
                    low[u] = entered[v]
            else:
                stack.pop()
                if not stack:
                    break
                parent = stack[-1][0]
                if low[u] < low[parent]:
                    low[parent] = low[u]
                if low[u] > entered[parent]:
                    yield "bridge", (parent, u)
                if (
                    parent != start
                    and low[u] >= entered[parent]
                    and parent not in cuts
                ):
                    cuts.add(parent)
                    yield "cut", parent
        if children > 1:
            yield "cut", start
        yield "size", len(entered) - first


@not_implemented_for("multigraph")
@only_implemented_for_UnDirected_graph
def has_bridges(G, root=None):
    """Decide whether a graph has any bridges.

    A *bridge* in a graph is an edge whose removal causes the number of
    connected components of the graph to increase.

    Parameters
    ----------
    G : undirected graph

    root : node (optional)
       A node in the graph `G`. If specified, only the bridges in the
       connected component containing this node will be considered.

    Returns
    -------
    bool
       Whether the graph (or the connected component containing `root`)
       has any bridges.

    Raises
    ------
    NodeNotFound
       If `root` is not in the graph `G`.

    Examples
    --------

    >>> eg.has_bridges(G)
    True

    Notes
    -----
    This implementation uses the :func:`easygraph.bridges` function, so
    it shares its worst-case time complexity, $O(m + n)$, ignoring
    polylogarithmic factors, where $n$ is the number of nodes in the
    graph and $m$ is the number of edges.

    """
    return any(kind == "bridge" for kind, _ in _cut_events(G, root))


def chain_decomposition(G, root=None):
    def _dfs_cycle_forest(G, root=None):
        H = eg.DiGraph()
        nodes = []
        for u, v, d in dfs_labeled_edges(G, source=root):
            if d == "forward":
                # `dfs_labeled_edges()` yields (root, root, 'forward')
                # if it is beginning the search on a new connected
                # component.
                if u == v:
                    H.add_node(v, parent=None)
                    nodes.append(v)
                else:
                    H.add_node(v, parent=u)
                    H.add_edge(v, u, nontree=False)
                    nodes.append(v)
            # `dfs_labeled_edges` considers nontree edges in both
            # orientations, so we need to not add the edge if it its
            # other orientation has been added.
            elif d == "nontree" and v not in H[u]:
                H.add_edge(v, u, nontree=True)
            else:
                # Do nothing on 'reverse' edges; we only care about
                # forward and nontree edges.
                pass
        return H, nodes

    def _build_chain(G, u, v, visited):
        while v not in visited:
            yield u, v
            visited.add(v)
            u, v = v, G.nodes[v]["parent"]
        yield u, v

    H, nodes = _dfs_cycle_forest(G, root)

    visited = set()
    for u in nodes:
        visited.add(u)
        # For each nontree edge going out of node u...
        for v, data in H[u].items():
            if data["nontree"]:
                yield list(_build_chain(H, u, v, visited))


def dfs_labeled_edges(G, source=None, depth_limit=None):
    if source is not None and source not in G:
        from easygraph.functions._node_checks import warn_missing

        warn_missing(source, "Source node", "Returning no traversal edges.")
        return
    nodes = G if source is None else (source,)
    visited = set()
    if depth_limit is None:
        depth_limit = len(G)
    for start in nodes:
        if start in visited:
            continue
        yield start, start, "forward"
        visited.add(start)
        stack = [(start, depth_limit, iter(G[start]))]
        while stack:
            parent, depth_now, children = stack[-1]
            try:
                child = next(children)
                if child in visited:
                    yield parent, child, "nontree"
                else:
                    yield parent, child, "forward"
                    visited.add(child)
                    if depth_now > 1:
                        stack.append((child, depth_now - 1, iter(G[child])))
            except StopIteration:
                stack.pop()
                if stack:
                    yield stack[-1][0], parent, "reverse"
        yield start, start, "reverse"
