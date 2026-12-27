import math
import random
import warnings

from collections import defaultdict
from itertools import islice
from operator import index

import easygraph as eg

from easygraph.functions.components.strongly_connected import condensation
from easygraph.utils.decorators import not_implemented_for


__all__ = [
    "maxBlock",
    "maxBlockFast",
]


def _find(v, ancestor, label, semi):
    """Compress the path, retaining the label with least semidominator."""
    path = []
    u = v
    while ancestor[u] != ancestor[ancestor[u]]:
        path.append(u)
        u = ancestor[u]
    for u in reversed(path):
        parent = ancestor[u]
        if semi[label[parent]] < semi[label[u]]:
            label[u] = label[parent]
        ancestor[u] = ancestor[parent]
    return label[v]


def _get_idom(G, node_s, weights=None):
    """Sum proper descendants in the dominator tree rooted at node_s."""
    # DFS indices keep all Lengauer-Tarjan work local to reachable edges.
    order = [node_s]
    index = {node_s: 0}
    parent = [0]
    pred = [[]]
    stack = [(0, iter(G[node_s]))]
    while stack:
        u, neighbors = stack[-1]
        try:
            v = next(neighbors)
        except StopIteration:
            stack.pop()
            continue
        if v not in index:
            index[v] = len(order)
            order.append(v)
            parent.append(u)
            pred.append([])
            stack.append((index[v], iter(G[v])))
        pred[index[v]].append(u)

    n = len(order)
    semi = list(range(n))
    ancestor = semi.copy()
    label = semi.copy()
    bucket = [[] for _ in order]
    idom = [0] * n
    for v in range(n - 1, 0, -1):
        for u in pred[v]:
            candidate = u if u < v else semi[_find(u, ancestor, label, semi)]
            semi[v] = min(semi[v], candidate)
        bucket[semi[v]].append(v)
        ancestor[v] = parent[v]
        for w in bucket[v - 1]:
            u = _find(w, ancestor, label, semi)
            idom[w] = u if semi[u] < semi[w] else semi[w]
    for v in range(1, n):
        if idom[v] != semi[v]:
            idom[v] = idom[idom[v]]

    # Every immediate dominator precedes its children in DFS order. Fold
    # children into parents in reverse order, excluding each node's own weight.
    blocked = dict.fromkeys(order, 0)
    for v in range(n - 1, 0, -1):
        node = order[v]
        weight = 1 if weights is None else weights[node]
        blocked[order[idom[v]]] += weight + blocked[node]
    return blocked


def _can_block(G, rates):
    # Every blockable path starts with three distinct vertices. Only the
    # source needs a nonzero sharing rate, even on a longer path.
    return any(
        u != s and any(v != s and v != u for v in G[u])
        for s in G
        if rates is None or rates[s]
        for u in G[s]
    )


def _simulation_inputs(G, k, f_set, flag_weight):
    n = G.number_of_nodes()
    if k > n:
        raise IndexError("k cannot exceed the number of nodes in the graph.")
    if k < 0:
        raise ValueError("k must be nonnegative.")
    if isinstance(f_set, dict) and any(v not in f_set for v in G.nodes):
        warnings.warn("Missing node sharing rates default to zero.", stacklevel=4)
        f_set = {v: f_set.get(v, 0) for v in G.nodes}
    if not k or n < 3 or not _can_block(G, f_set):
        return None

    if f_set is None:
        f_set = {node: random.random() for node in G.nodes}
    else:
        # Convert NumPy scalars before any accumulation or budget arithmetic.
        rates = {}
        for node in G.nodes:
            rate = f_set[node]
            rates[node] = rate.item() if hasattr(rate, "item") else rate
        f_set = rates
    # Draw once per edge for all trials, without writing through G's attributes.
    edges = [
        (u, v, data["weight"] if flag_weight else random.random())
        for u, v, data in G.edges
    ]
    # Fixed thresholds can rule out every path, even on a connected graph.
    possible = G
    if any(w <= 0.1 for _, _, w in edges):
        possible = {u: [] for u in G.nodes}
        for u, v, w in edges:
            if w > 0.1:
                possible[u].append(v)
    if not _can_block(possible, f_set):
        return None
    return f_set, edges


def _live_edges(edges):
    """Draw in the original edge order, once per edge per sampled graph."""
    for u, v, threshold in edges:
        if random.random() + 0.1 < threshold:
            yield u, v


def _live_adjacency(edges):
    # Single-source trials don't need attributes or a full predecessor index.
    live = defaultdict(list)
    for u, v in _live_edges(edges):
        live[u].append(v)
    return live


def _find_topk_shs_under_l(G, f_set, k, L, edges):
    """Find the top-k structural hole spanners under L simulations.

    Parameters
    ----------
    G: easygraph.DiGraph

    f_set: dict
        user vi shares his/her information on network G at a rate fi.

    k: int
        top - k structural hole spanners.

    L: int
        the number of simulations.

    edges: list
        Edge endpoints and activation thresholds.

    Returns
    -------
    S_list : list
        A set S of k nodes that block the maximum number of information propagations within L simulations.

    ave_H_Lt_S: float
        the average number of blocked information propagations by the nodes in set S with L t simulations.

    """
    if L <= 0:
        raise ValueError("L must be positive.")
    nodes = list(G.nodes)
    n = len(nodes)
    h_set = dict.fromkeys(nodes, 0)
    for l in range(L):
        if l % 100000 == 0:
            print("[", l, "/", L, "] find topk shs under L")
        # Choose a node s from the n nodes in G randomly
        node_s = random.choice(nodes)
        if not f_set[node_s] or not G[node_s]:
            continue
        live = _live_adjacency(edges)
        if not live[node_s]:
            continue
        for node_u, count in _get_idom(live, node_s).items():
            if node_u != node_s:
                h_set[node_u] += count * f_set[node_s]
    top = sorted(h_set, key=h_set.get, reverse=True)[:k]
    return top, sum(h_set[node] * n / L for node in top)


def _get_estimated_opt(G, f_set, k, c, delta, edges):
    """Estimation of the optimal value OPT.

    Parameters
    ----------
    G: easygraph.DiGraph

    f_set: dict
        user vi shares his/her information on network G at a rate fi.

    k: int
        top - k structural hole spanners.

    c: int
        Success probability 1-n^-c of maxBlock.

    delta: float
        a small value delta > 0.

    edges: list
        Edge endpoints and activation thresholds.

    Returns
    -------
    res_opt : float
        An approximate value OPT.

    """
    print("Estimating the optimal value OPT...")
    n = G.number_of_nodes()
    opt_ub = sum(f_set[node] for node in G.nodes) * k * (n - 1)
    if opt_ub <= delta / 2:
        return 0
    T = math.ceil(math.log2(opt_ub / (delta / 2)))
    lamda = 4 * (c * math.log(n, 2) + math.log(k * T, 2)) * (2 * k + 1) * k * n * n
    for t in range(T):
        opt_g = opt_ub / math.pow(2, t + 1)
        L_t = math.ceil(lamda / opt_g)
        print("[", t, "/", T, "] Estimating OPT: L=", L_t)
        S_list, ave_H_Lt_S = _find_topk_shs_under_l(G, f_set, k, L_t, edges)
        if ave_H_Lt_S >= opt_g:
            res_opt = opt_g / 2
            return res_opt
    return 0


def _find_separation_nodes(G):
    """Yield singleton SCCs separating all incoming from outgoing paths."""
    dag = condensation(G)
    candidates = {
        v
        for v in dag
        if dag[v] and dag.pred[v] and len(dag.nodes[v]["member"]) == 1
    }
    if not candidates:
        return

    # Two neighbors can still meet after deleting v exactly when their
    # incident edges share a biconnected component. Check all cuts at once.
    undirected = eg.Graph()
    undirected.add_edges_from((u, v) for u in dag for v in dag[u])
    for block in eg.generator_biconnected_components_edges(undirected):
        incoming, outgoing = set(), set()
        for u, v in block:
            if v not in dag[u]:
                u, v = v, u
            incoming.add(v)
            outgoing.add(u)
        candidates.difference_update(incoming & outgoing)

    # Fold downstream cuts first so their weights are available upstream.
    remaining = dag.out_degree(weight=None)
    ready = [v for v in dag if not remaining[v]]
    while ready and candidates:
        v = ready.pop()
        if v in candidates:
            candidates.remove(v)
            yield next(iter(dag.nodes[v]["member"]))
        for u in dag.predecessors(v):
            remaining[u] -= 1
            if not remaining[u]:
                ready.append(u)


def _find_ancestors_of_node(G, node_t):
    seen = {node_t}
    stack = [node_t]
    while stack:
        for u in G.predecessors(stack.pop()):
            if u not in seen:
                seen.add(u)
                stack.append(u)
                yield u


@not_implemented_for("multigraph")
def maxBlock(G, k, f_set=None, delta=1, eps=0.5, c=1, flag_weight=False):
    """Structural hole spanners detection via maxBlock method.

    Parameters
    ----------
    G: easygraph.DiGraph

    k: int
        top - k structural hole spanners.

    f_set: dict, optional
        Sharing rate per node. By default each rate is drawn randomly from
        [0, 1). Missing entries warn and default to zero. Each trial samples
        one source uniformly from all nodes, including zero-rate sources.

    delta: float, optional (default: 1)
        A positive resolution. If no positive OPT estimate is found, delta / 2
        sets the final sampling budget.

    eps: float, optional (default: 0.5)
        an error ratio eps with 0 < eps < 1.

    c: int, optional (default: 1)
        Success probability 1-n^-c of maxBlock.

    flag_weight: bool, optional (default: False)
        Use each edge's weight as its activation threshold w. Otherwise draw
        each w once per call from [0, 1), leaving the graph unchanged.
        An edge is live when a fresh uniform draw U satisfies U + 0.1 < w,
        with probability min(1, max(0, w - 0.1)).

    Returns
    -------
    S_list : list
        The list of each top-k structural hole spanners.

    See Also
    -------
    maxBlockFast

    Examples
    --------
    # >>> maxBlock(G, 100)

    References
    ----------
    .. [1] https://doi.org/10.1016/j.ins.2019.07.072

    """
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be finite and positive.")
    inputs = _simulation_inputs(G, k, f_set, flag_weight)
    if inputs is None:
        return list(islice(G.nodes, k))
    f_set, edges = inputs
    n = G.number_of_nodes()
    approximate_opt = _get_estimated_opt(G, f_set, k, c, delta, edges)
    if approximate_opt <= 0:
        warnings.warn(
            "No positive OPT estimate. Using delta / 2 for the sample budget.",
            stacklevel=3,
        )
        approximate_opt = delta / 2
    L_min = (k + c) * math.log(n, 2) + math.log(4, 2)
    L_min = L_min * k * n * n * math.pow(eps, -2) * (8 * k + 2 * eps)
    L_min = L_min / approximate_opt
    L_min = math.ceil(L_min)
    print("L_min:", L_min)
    S_list, ave_H_Lt_S = _find_topk_shs_under_l(G, f_set, k, L_min, edges)
    return S_list


@not_implemented_for("multigraph")
def maxBlockFast(G, k, f_set=None, L=None, flag_weight=False):
    """Structural hole spanners detection via maxBlockFast method.

    Parameters
    ----------
    G: easygraph.DiGraph

    k: int
        top - k structural hole spanners.

    f_set: dict, optional
        Sharing rate per node. By default each rate is drawn randomly from
        [0, 1). Missing entries warn and default to zero.

    L: int, optional (default: log2n)
        Positive number of trials. Each trial uses the same sampled graph
        for all sources.

    flag_weight: bool, optional (default: False)
        Use each edge's weight as its activation threshold w. Otherwise draw
        each w once per call from [0, 1), leaving the graph unchanged.
        An edge is live when a fresh uniform draw U satisfies U + 0.1 < w,
        with probability min(1, max(0, w - 0.1)).

    See Also
    -------
    maxBlock

    Examples
    --------
    # >>> maxBlockFast(G, 100)

    References
    ----------
    .. [1] https://doi.org/10.1016/j.ins.2019.07.072

    """
    if L is not None:
        if L <= 0:
            raise ValueError("L must be positive.")
        L = index(L)
    inputs = _simulation_inputs(G, k, f_set, flag_weight)
    if inputs is None:
        return list(islice(G.nodes, k))
    f_set, edges = inputs
    if L is None:
        L = math.ceil(math.log(G.number_of_nodes(), 2))
    h_set = dict.fromkeys(G.nodes, 0)
    sources = [v for v in G.nodes if f_set[v] and G[v]]
    for l in range(L):
        if l % 10000 == 0:
            print(l, "/", L, "...")
        if len(sources) == 1:
            live = _live_adjacency(edges)
            weights = None
        else:
            live = eg.DiGraph()
            live.add_edges_from(_live_edges(edges))
            if not live:
                continue
            weights = dict.fromkeys(live.nodes, 1)
            for cut in _find_separation_nodes(live):
                upstream = sum(f_set[v] for v in _find_ancestors_of_node(live, cut))
                blocked = _get_idom(live, cut, weights)
                for u, count in blocked.items():
                    rate = upstream if u == cut else upstream + f_set[cut]
                    h_set[u] += rate * count
                # Upstream blockers also block the separation node itself.
                weights[cut] += blocked[cut]
                for v in list(live[cut]):
                    live.remove_edge(cut, v)

        # All remaining sources can share the graph. A traversal only visits
        # nodes reachable from its source, including previously folded cuts.
        for source in sources:
            if source not in live or not live[source]:
                continue
            for u, count in _get_idom(live, source, weights).items():
                if u != source:
                    h_set[u] += f_set[source] * count
    return sorted(h_set, key=h_set.get, reverse=True)[:k]
