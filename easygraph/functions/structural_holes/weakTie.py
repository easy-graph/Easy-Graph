import easygraph as eg

from easygraph.utils import *


__all__ = [
    "weakTie",
    "weakTieLocal",
]


def _computeTieStrength(G, node_u, node_v):
    F_u = set(G.neighbors(node=node_u))
    F_u.add(node_u)
    F_v = set(G.neighbors(node=node_v))
    F_v.add(node_v)
    uni = len(F_u.union(F_v))
    inter = len(F_u.intersection(F_v))
    S_uv = inter / uni
    G[node_u][node_v]["strength"] = S_uv
    return S_uv


def _computeAllTieStrength(G):
    for edge in G.edges:
        node_u = edge[0]
        node_v = edge[1]
        _computeTieStrength(G, node_u, node_v)
    # print(G.edges)


def _strongly_connected_components(G, threshold, nodes=None):
    """Generate nodes in strongly connected components of graph with constraint threshold.

    Parameters
    ----------
    G : easygraph.DiGraph
        A directed graph.

    threshold: float
        the edge whose tie strength is smaller than threshold will be ignored.

    nodes: set, optional
        Restrict the traversal to this neighborhood.

    Returns
    -------
    comp : generator of sets
        A generator of sets of nodes, one for each strongly connected
        component of G.

    Examples
    --------
    # >>> _strongly_connected_components(G, 0.2)

    Notes
    -----
    Uses Tarjan's algorithm[1]_ with Nuutila's modifications[2]_.
    Nonrecursive version of algorithm.

    References
    ----------
    .. [1] Depth-first search and linear graph algorithms, R. Tarjan
       SIAM Journal of Computing 1(2):146-160, (1972).

    .. [2] On finding the strongly connected components in a directed graph.
       E. Nuutila and E. Soisalon-Soinen
       Information Processing Letters 49(1): 9-14, (1994)..

    """

    def strong_neighbors(v):
        for w, attrs in G[v].items():
            if nodes is not None and w not in nodes:
                continue
            strength = attrs.get("strength")
            if strength is None:
                # A native edge view may predate the write to the graph.
                strength = _computeTieStrength(G, v, w)
            if strength >= threshold:
                yield w

    preorder = {}
    lowlink = {}
    scc_found = set()
    scc_queue = []
    i = 0  # Preorder counter
    neighbors = {v: strong_neighbors(v) for v in (G if nodes is None else nodes)}
    for source in neighbors:
        if source not in scc_found:
            queue = [source]
            while queue:
                v = queue[-1]
                if v not in preorder:
                    i = i + 1
                    preorder[v] = i
                done = True
                for w in neighbors[v]:
                    if w not in preorder:
                        queue.append(w)
                        done = False
                        break
                if done:
                    lowlink[v] = preorder[v]
                    for w in strong_neighbors(v):
                        if w not in scc_found:
                            if preorder[w] > preorder[v]:
                                lowlink[v] = min(lowlink[v], lowlink[w])
                            else:
                                lowlink[v] = min(lowlink[v], preorder[w])
                    queue.pop()
                    if lowlink[v] == preorder[v]:
                        scc = {v}
                        while scc_queue and preorder[scc_queue[-1]] > preorder[v]:
                            k = scc_queue.pop()
                            scc.add(k)
                        scc_found.update(scc)
                        yield scc
                    else:
                        scc_queue.append(v)


def _computeCloseness(G, c, u, threshold, length):
    n = 0
    strength_sum_u = 0
    for v in c:
        if u in G[v] and v != u:
            if G[v][u]["strength"] != 0:
                n += 1
                strength_sum_u += G[v][u]["strength"]
    closeness_c_u = (strength_sum_u - n * threshold) / length
    return closeness_c_u


def _computeScore(G, threshold):
    score_dict = {}
    for node in G.nodes:
        score_dict[node] = 0
    for c in _strongly_connected_components(G, threshold):
        length = len(c)
        for u in G.nodes:
            closeness_c_u = _computeCloseness(G, c, u, threshold, length)
            if closeness_c_u < 0:
                score_dict[u] += (-1) * closeness_c_u
    return score_dict


@not_implemented_for("multigraph")
def weakTie(G, threshold, k):
    """Return top-k nodes with highest scores which were computed by WeakTie method.

    Parameters
    ----------
    G: easygraph.DiGraph

    k: int
        top - k nodes with highest scores.

    threshold: float
        tie strength threshold.

    Returns
    -------
    SHS_list : list
        The list of each nodes with highest scores.

    score_dict: dict
        The score of each node, can be used for WeakTie-Local and WeakTie-Bi.

    See Also
    -------
    weakTieLocal

    Examples
    --------
    # >>> SHS_list,score_dict=weakTie(G, 0.2, 3)

    References
    ----------
    .. [1] Mining Brokers in Dynamic Social Networks. Chonggang Song, Wynne Hsu, Mong Li Lee. Proc. of ACM CIKM, 2015.

    """
    _computeAllTieStrength(G)
    score_dict = _computeScore(G, threshold)
    ordered_set = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)
    SHS_list = []
    for i in range(k):
        SHS_list.append((ordered_set[i])[0])
    print("score dict:", score_dict)
    print("top-k nodes:", SHS_list)
    return SHS_list, score_dict


def _updateScore(u, G, threshold):
    # Only incoming edges from other nodes contribute to closeness.
    if not any(v != u for v in G.predecessors(u)):
        return 0
    score_u = 0
    for c in _strongly_connected_components(G, threshold, _get2hop(G, u)):
        length = len(c)
        closeness_c_u = _computeCloseness(G, c, u, threshold, length)
        if closeness_c_u < 0:
            score_u -= closeness_c_u
    return score_u


def _get2hop(G, node):
    first = set(G.all_neighbors(node))
    neighbors = first | {node}
    for v in first:
        if len(neighbors) == len(G):
            break
        neighbors.update(G.all_neighbors(v))
    return neighbors


def _commonUpdate(G, node_u, node_v, threshold, score_dict):
    for node_w in G.neighbors(node=node_u):
        _computeTieStrength(G, node_u, node_w)
    for node_w in G.predecessors(node=node_u):
        _computeTieStrength(G, node_w, node_u)
    # A change in component size also affects contacts two hops away.
    affected = _get2hop(G, node_u)
    if not G.has_edge(node_u, node_v):
        # These contacts were within two hops before the deletion.
        affected.update(G.all_neighbors(node_v))
    for node in dict.fromkeys([node_u, node_v, *affected]):
        score_dict[node] = _updateScore(node, G, threshold)


@not_implemented_for("multigraph")
def weakTieLocal(G, edges_plus, edges_delete, threshold, score_dict, k):
    """Find brokers in evolving social networks, utilize the 2-hop neighborhood of an affected node to identify brokers.

    Parameters
    ----------
    G: easygraph.DiGraph

    edges_plus: list of list
        set of edges to be added

    edges_delete: list of list
        set of edges to be removed

    threshold: float
        tie strength threshold.

    score_dict: dict
        The score of each node computed before.

    k: int
        top - k nodes with highest scores.

    Returns
    -------
    SHS_list : list
        The list of each nodes with highest scores.

    See Also
    -------
    weakTie

    Examples
    --------
    # >>> SHS_list=weakTieLocal(G, [[2, 7]], [[1,3]], 0.2, score_dict, 3)

    References
    ----------
    .. [1] Mining Brokers in Dynamic Social Networks. Chonggang Song, Wynne Hsu, Mong Li Lee. Proc. of ACM CIKM, 2015.

    """
    for edge in edges_plus:
        G.add_edge(edge[0], edge[1])
        _commonUpdate(G, edge[0], edge[1], threshold, score_dict)
    for edge in edges_delete:
        G.remove_edge(edge[0], edge[1])
        _commonUpdate(G, edge[0], edge[1], threshold, score_dict)
    ordered_set = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)
    SHS_list = []
    for i in range(k):
        SHS_list.append((ordered_set[i])[0])
    print("updated score:", score_dict)
    print("top-k nodes:", SHS_list)
    return SHS_list


if __name__ == "__main__":
    G = eg.DiGraph()
    G.add_edge(1, 5)
    G.add_edge(1, 4)
    G.add_edge(2, 1)
    G.add_edge(2, 6)
    G.add_edge(2, 9)
    G.add_edge(3, 4)
    G.add_edge(3, 1)
    G.add_edge(4, 3)
    G.add_edge(4, 1)
    G.add_edge(4, 5)
    G.add_edge(5, 4)
    G.add_edge(5, 8)
    G.add_edge(6, 1)
    G.add_edge(6, 2)
    G.add_edge(7, 2)
    G.add_edge(7, 3)
    G.add_edge(7, 10)
    G.add_edge(8, 4)
    G.add_edge(8, 5)
    G.add_edge(9, 6)
    G.add_edge(9, 10)
    G.add_edge(10, 7)
    G.add_edge(10, 9)
    SHS_list, score_dict = weakTie(G, 0.2, 3)
    SHS_list = weakTieLocal(G, [[2, 7]], [[2, 7]], 0.2, score_dict, 3)
