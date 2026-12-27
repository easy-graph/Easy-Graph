from collections import Counter

from easygraph.functions._node_checks import warn_missing
from easygraph.utils.decorators import not_implemented_for


__all__ = ["ego_betweenness"]


@not_implemented_for("multigraph")
def ego_betweenness(G, node):
    """Return the unnormalized two-step betweenness of an ego.

    Each pair of nonadjacent neighbors contributes the fraction of its
    two-step paths through `node` in the induced ego network [1]_. Count
    unordered pairs in undirected graphs. In directed graphs count ordered
    pairs from predecessors to successors, respecting edge direction.
    Loops and edge weights do not affect the score. A missing ego warns
    and returns NaN.

    .. [1] M. Everett and S. P. Borgatti, Ego network betweenness,
       Social Networks 27 (2005), 31–38. doi:10.1016/j.socnet.2004.11.007
    """
    if node not in G:
        warn_missing(node)
        return float("nan")
    directed = G.is_directed()
    targets = set(G.neighbors(node)) - {node}
    sources = set(G.predecessors(node)) - {node} if directed else targets
    if not sources or not targets:
        return 0.0

    # Start each open pair at one path via the ego. Enumerate only
    # alternative paths inside the neighborhood. A star needs linear work.
    alters = sources | targets if directed else targets
    rows = {u: alters.intersection(G.neighbors(u)) - {u} for u in alters}
    score = 0.0
    for u in sources:
        direct = rows[u]
        if not direct:
            score += len(targets) - (u in targets)
            continue
        pairs = len(targets) - (u in targets) - len(direct & targets)
        if not pairs:
            continue
        alternatives = Counter(
            v
            for middle in direct
            for v in rows[middle]
            if v != u and v in targets and v not in direct
        )
        score += pairs - len(alternatives)
        score += sum(1.0 / (1 + k) for k in alternatives.values())
    return score if directed else score / 2
