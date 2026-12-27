"""Independent-basic flow betweenness on directed, capacitated graphs."""

from math import isfinite
from math import nan
from numbers import Integral
from numbers import Real
from warnings import warn

from easygraph.functions._node_checks import warn_missing
from easygraph.utils.decorators import not_implemented_for


__all__ = ["flowbetweenness_centrality"]


def _network(G, adjacency=None):
    """Build capacity pairs once. Opposite arcs have independent residuals."""
    rows = {u: [] for u in G}
    capacity = []
    for u, neighbors in (G.adj if adjacency is None else adjacency).items():
        for v, data in neighbors.items():
            if u == v:
                continue
            cost = data.get("weight", 1)
            if isinstance(cost, Integral):
                cost = int(cost)  # Avoid overflow in narrow NumPy integers.
            elif isinstance(cost, Real):
                cost = float(cost)
            if cost < 0 or (not isinstance(cost, int) and not isfinite(cost)):
                raise ValueError("Flow capacities must be finite and nonnegative")
            if cost:
                rows[u].append((v, len(capacity)))
                rows[v].append((u, len(capacity) + 1))
                capacity.extend((cost, 0))
    return rows, capacity


def _parents(rows, residual, source, sink):
    """A shortest augmenting path, or all reachable nodes when sink is source."""
    parents = {source: None}
    queue = [source]
    for u in queue:
        for v, edge in rows[u]:
            if residual[edge] > 0 and v not in parents:
                parents[v] = (u, edge)
                if v == sink:
                    return parents
                queue.append(v)
    return parents


def _flow(rows, capacity, residual, source, sink):
    # All pairs reuse this private workspace. Reset only the affected arcs.
    changed = set()
    total = 0
    while True:
        parents = _parents(rows, residual, source, sink)
        if parents.get(sink) is None:
            break
        path = []
        v = sink
        while v != source:
            v, edge = parents[v]
            path.append(edge)
        amount = min(residual[i] for i in path)
        total += amount
        for i in path:
            changed.add(i)
            residual[i] -= amount
            residual[i ^ 1] += amount  # Each reverse arc is next to its mate.
    for i in changed:
        residual[i] = capacity[i]
        residual[i ^ 1] = capacity[i ^ 1]
    if not isinstance(total, int) and not isfinite(total):
        raise OverflowError("Maximum flow exceeds the numeric range")
    return total


def _flows(G):
    rows, capacity = _network(G)
    residual = capacity.copy()
    flows = {}
    for u in rows:
        reachable = _parents(rows, capacity, u, u)
        flows[u] = {
            v: _flow(rows, capacity, residual, u, v) for v in reachable if v != u
        }
    return flows


@not_implemented_for("multigraph")
def flowbetweenness_centrality(G):
    """Compute independent-basic flow betweenness for each vertex.

    For distinct source, vertex and target, let F be the maximum directed
    flow between two vertices. Add min(F(s, v), F(v, t)) / F(s, t) to the
    score of v for every reachable ordered pair (s, t). Edge capacities
    use the nonnegative, finite attribute ``weight``, defaulting to 1.
    Self-loops and pairs without a positive-capacity path contribute zero.
    The two leg flows are computed independently. In a cyclic graph they
    can share vertices, so this score does not count simple paths.
    """
    if not G.is_directed():
        warn("Flow betweenness requires a directed graph.", stacklevel=2)
        return None
    flows = _flows(G)
    scores = dict.fromkeys(flows, 0)
    for source, row in flows.items():
        for vertex, incoming in row.items():
            for target, outgoing in flows[vertex].items():
                if target != source:
                    # Both legs are reachable, so the denominator is positive.
                    scores[vertex] += min(incoming, outgoing) / row[target]
    return scores


def NumberOfFlow(G):
    """Preserve the dense, off-diagonal mapping for direct callers."""
    flows = _flows(G)
    return {u: {v: row.get(v, 0) for v in flows if v != u} for u, row in flows.items()}


def _valid_endpoints(G, source, sink):
    for node, role in ((source, "Source node"), (sink, "Target node")):
        if node not in G:
            warn_missing(node, role)
            return False
    return True


def edmonds_karp(G, source, sink):
    """Return zero if unreachable and NaN for invalid endpoint pairs."""
    if not _valid_endpoints(G, source, sink):
        return nan
    if source == sink:
        warn("Maximum flow needs two distinct nodes. Returning NaN.", stacklevel=2)
        return nan
    rows, capacity = _network(G)
    return _flow(rows, capacity, capacity.copy(), source, sink)


def bfs(G, source, sink, parent, adj):
    """Populate the predecessor mapping for a supplied residual graph."""
    if not _valid_endpoints(G, source, sink):
        return False
    reached = _parents(*_network(G, adj), source, source)
    parent.update((v, step[0]) for v, step in reached.items() if step is not None)
    return sink in reached
