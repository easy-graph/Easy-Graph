from easygraph.functions._node_checks import warn_missing
from easygraph.functions.path.path import _dijkstra_cpu
from easygraph.utils.decorators import not_implemented_for


__all__ = ["ego_graph"]


@not_implemented_for("multigraph")
def ego_graph(G, n, radius=1, center=True, undirected=False, distance=None):
    """Return the subgraph induced by vertices within `radius` of `n`.

    Distances count hops unless `distance` names an edge attribute. Costs
    must be nonnegative. An edge without that attribute costs one.
    A missing center warns and returns an empty graph of the same type.

    A directed graph uses outgoing paths. Set `undirected=True` to traverse
    edges in either direction. If opposite edges have different costs,
    either may be used. The result keeps the original edge directions and
    attributes. Set `center=False` to exclude the center from the result.
    """
    if n not in G:
        warn_missing(n, "Center node")
        return G.nodes_subgraph([])
    if radius < 0:
        return G.nodes_subgraph([])

    if distance is not None:
        reached = _dijkstra_cpu(G, n, distance, cutoff=radius, both=undirected)
    else:
        neighbors = G.all_neighbors if undirected else G.neighbors
        reached = {n: 0}
        frontier = [n]
        depth = 0
        while frontier and depth + 1 <= radius:
            depth += 1
            current, frontier = frontier, []
            for u in current:
                for v in neighbors(u):
                    if v not in reached:
                        reached[v] = depth
                        frontier.append(v)
    if not center:
        del reached[n]
    return G.nodes_subgraph(list(reached))
