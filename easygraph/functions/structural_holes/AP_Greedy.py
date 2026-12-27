"""Greedy structural-hole scores for simple, undirected graphs.

Both entry points use hop distance and count ordered pairs. Disconnected
pairs cost c * n**3, where n is the number of nodes *after* a deletion.
Degree weights affect the candidate order, not the shortest-path metric.
"""

import math
import operator

from easygraph.utils.decorators import not_implemented_for
from easygraph.utils.decorators import only_implemented_for_UnDirected_graph


__all__ = ["AP_Greedy", "common_greedy"]


@not_implemented_for("multigraph")
@only_implemented_for_UnDirected_graph
def common_greedy(G, k, c=1.0, weight="weight"):
    """Choose k structural-hole spanners by successive distance maximization.

    Each deletion maximizes the sum of distances between all remaining
    ordered pairs, charging c * n**3 for an unreachable pair. Here n is
    the number of remaining nodes. Edges count as one hop. Equal scores
    keep the last node in stable, descending weighted degree order.

    Parameters
    ----------
    G : undirected graph
    k : int
        Number of nodes to select, between zero and the graph order.
    c : float
        Nonnegative factor for unreachable pairs.
    weight : str or None
        Edge attribute used for degree ordering. Use None to count edges.

    Returns
    -------
    list
        Selected labels in removal order. The input graph is unchanged.
    """
    return _greedy(G, k, c, weight, prioritize_cuts=False)


@not_implemented_for("multigraph")
@only_implemented_for_UnDirected_graph
def AP_Greedy(G, k, c=1.0, weight="weight"):
    """Prioritize articulation points using bounds on the greedy objective.

    Parameters, tie breaking and results match :func:`common_greedy`.
    A low-link pass computes the new component sizes after every possible
    deletion. Bounds can eliminate candidates, but a bound alone cannot
    decide between two overlapping intervals. Such ties are resolved by
    evaluating actual distances. This also handles disconnected inputs.
    """
    return _greedy(G, k, c, weight, prioritize_cuts=True)


def sort_nodes_by_degree(G, weight="weight"):
    degree = G.degree(weight=weight)
    return sorted(degree, key=degree.__getitem__, reverse=True)


def _indexed_rows(G, nodes):
    index = {v: i for i, v in enumerate(nodes)}
    adj = G.adj
    return [tuple(index[v] for v in adj[u] if v != u) for u in nodes]


def _pairs(n):
    return n * (n - 1)


def _reachable_after_deletion(rows, *, count_lost=False):
    """Number of reachable ordered pairs after each deletion, in O(n+m).

    A DFS child v with low[v] >= entry[u] detaches as a whole when u
    is removed. The rest of u's component stays together. Count pairs
    in both kinds of pieces and keep all unaffected components.
    For an articulation score, count only newly separated pairs.
    Ignore paths that start or end at the removed vertex.
    """
    n = len(rows)
    entry = [-1] * n
    low = [0] * n
    size = [1] * n
    parent = [-1] * n
    separated = [0] * n
    delta = [0] * n
    total = 0
    clock = 0
    for root in range(n):
        if entry[root] >= 0:
            continue
        component = [root]
        entry[root] = low[root] = clock
        clock += 1
        stack = [(root, iter(rows[root]))]
        while stack:
            u, neighbors = stack[-1]
            for v in neighbors:
                if entry[v] < 0:
                    entry[v] = low[v] = clock
                    clock += 1
                    parent[v] = u
                    component.append(v)
                    stack.append((v, iter(rows[v])))
                    break
                if v != parent[u] and entry[v] < low[u]:
                    low[u] = entry[v]
            else:
                stack.pop()
                p = parent[u]
                if p >= 0:
                    size[p] += size[u]
                    low[p] = min(low[p], low[u])
                    if low[u] >= entry[p]:
                        separated[p] += size[u]
                        delta[p] += _pairs(size[u])
        before = _pairs(len(component))
        total += before
        for u in component:
            rest = len(component) - 1 - separated[u]
            remaining = delta[u] + _pairs(rest)
            delta[u] = (
                _pairs(len(component) - 1) - remaining
                if count_lost
                else remaining - before
            )
    if count_lost:
        return delta
    return [total + change for change in delta]


def _count_bits(x):
    return bin(x).count("1")  # noqa: FURB161 - Python 3.9 fallback


_popcount = getattr(int, "bit_count", _count_bits)


def _forest_distances(rows, blocked, *, per_node=False):
    """Use one subtree pass for a forest. A cycle requires the BFS path."""
    n = len(rows)
    parent = [-1] * n
    size = [1] * n
    total = count = 0
    if per_node:
        reachable = [0] * n
        distances = [0] * n
    for root in range(n):
        if root == blocked or parent[root] >= 0:
            continue
        parent[root] = root
        order = [root]
        for u in order:
            for v in rows[u]:
                if v == blocked or v == parent[u]:
                    continue
                if parent[v] >= 0:
                    return None
                parent[v] = u
                order.append(v)
        count += _pairs(len(order))
        for u in reversed(order):
            if u != root:
                # Each ordered pair separated by this edge uses it once.
                total += 2 * size[u] * (len(order) - size[u])
                size[parent[u]] += size[u]
                if per_node:
                    distances[root] += size[u]
        if per_node:
            # When the root moves across an edge, the subtree is one step
            # nearer and all vertices outside it are one step farther away.
            for u in order:
                reachable[u] = len(order) - 1
                if u != root:
                    distances[u] = distances[parent[u]] + len(order) - 2 * size[u]
    return (reachable, distances) if per_node else (count, total)


def _distances(rows, blocked=None, *, per_node=False, cutoff=None):
    """Return reachable pair count and distance sum, without a distance matrix.

    Each bit represents one BFS source. Advance all active bits one hop
    before updating unseen, so arrivals along several paths count only once.
    Bound memory by processing at most 512 source bits per vertex.
    Undirected distances are symmetric, so arrivals at each destination
    also give its own distance sum out to the requested hop count.
    """
    edges = sum(map(len, rows)) // 2
    if blocked is not None:
        edges -= len(rows[blocked])
    if cutoff is None and edges < len(rows) - int(blocked is not None):
        forest = _forest_distances(rows, blocked, per_node=per_node)
        if forest is not None:
            return forest
    active = [i for i, row in enumerate(rows) if i != blocked and row]
    n = len(rows)
    count = total = 0
    if per_node:
        reachable = [0] * n
        distances = [0] * n
    mask = (1 << min(512, len(active))) - 1
    unseen = [mask] * n
    current = [0] * n
    pending = [0] * n
    if blocked is not None:
        unseen[blocked] = 0
    for start in range(0, len(active), 512):
        frontier = active[start : start + 512]
        touched = frontier.copy()
        for bit, u in enumerate(frontier):
            current[u] = 1 << bit
            unseen[u] ^= current[u]
        distance = 0
        while frontier and (cutoff is None or distance < cutoff):
            distance += 1
            next_frontier = []
            for u in frontier:
                bits = current[u]
                for v in rows[u]:
                    new = bits & unseen[v]
                    if new:
                        if not pending[v]:
                            next_frontier.append(v)
                        pending[v] |= new
                current[u] = 0
            for v in next_frontier:
                if unseen[v] == mask:
                    touched.append(v)
                unseen[v] ^= pending[v]
                arrived = _popcount(pending[v])
                if per_node:
                    reachable[v] += arrived
                    distances[v] += distance * arrived
                else:
                    count += arrived
                    total += distance * arrived
            frontier = next_frontier
            current, pending = pending, current
        # A radius limit can leave the last frontier unexpanded. Clear
        # only visited rows so bounded searches stay local on sparse graphs.
        for u in frontier:
            current[u] = 0
        for u in touched:
            unseen[u] = mask
    return (reachable, distances) if per_node else (count, total)


def _best(rows, factor, prioritize_cuts):
    n = len(rows) - 1
    all_pairs = _pairs(n)
    directed_edges = sum(map(len, rows))
    # Compare integer numerators. Large disconnected terms should not
    # wash out small differences in finite distances for a fractional c.
    numerator, den = factor
    penalty = numerator * n**3
    candidates = []
    for i, reachable in enumerate(_reachable_after_deletion(rows)):
        lost = (all_pairs - reachable) * penalty
        direct = directed_edges - 2 * len(rows[i])
        # Direct edges cost one, all other reachable pairs cost >= 2.
        lower = lost + (2 * reachable - direct) * den
        upper = lost + (direct + (reachable - direct) * (n - 1)) * den
        candidates.append((lower, upper, i))
    if prioritize_cuts:
        candidates.sort(reverse=True)
    # Higher i wins an exact tie. Keep the index in both bounds so pruning
    # never depends on the order in which candidates were visited.
    floor = max((lo, i) for lo, _, i in candidates)
    viable = [item for item in candidates if (item[1], item[2]) >= floor]
    if len(viable) == 1:
        return viable[0][2]
    best = (-1, -1)
    for lower, upper, i in viable:
        if (upper, i) <= best:
            continue
        if lower == upper:
            score = lower
        else:
            count, total = _distances(rows, i)
            score = (all_pairs - count) * penalty + total * den
        best = max(best, (score, i))
    return best[1]


def _greedy(G, k, c, weight, *, prioritize_cuts):
    k = operator.index(k)
    if k < 0 or k > len(G):
        raise ValueError("k must be between zero and the number of nodes")
    c = float(c)
    if not math.isfinite(c) or c < 0:
        raise ValueError("c must be a nonnegative finite number")
    if not k:
        return []
    work = G.copy()
    labels = []
    factor = c.as_integer_ratio()
    for _ in range(k):
        nodes = sort_nodes_by_degree(work, weight)
        i = _best(_indexed_rows(work, nodes), factor, prioritize_cuts)
        labels.append(nodes[i])
        work.remove_node(nodes[i])
    return labels


def procedure1(G, c=1.0):
    """Upper bound on the ordered pair distance sum, including disconnections."""
    n = len(G)
    rows = _indexed_rows(G, list(G.nodes))
    reachable = 0
    seen = set()
    for root in range(n):
        if root in seen:
            continue
        seen.add(root)
        stack = [root]
        size = 0
        while stack:
            size += 1
            for v in rows[stack.pop()]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        reachable += _pairs(size)
    direct = sum(map(len, rows))
    return (
        direct + (reachable - direct) * (n - 1) + (_pairs(n) - reachable) * c * n**3
    )


def procedure2(G, c=1.0):
    """Exact sum of distances with the specified penalty for disconnections."""
    n = len(G)
    count, total = _distances(_indexed_rows(G, list(G.nodes)))
    return total + (_pairs(n) - count) * c * n**3
