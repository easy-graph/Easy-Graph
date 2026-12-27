from easygraph.functions._node_checks import warn_missing as _warn_missing


__all__ = [
    "predecessor",
]


def predecessor(G, source, target=None, cutoff=None, return_seen=None):
    """Returns dict of predecessors for the path from source to all nodes in G.

    Parameters
    ----------
    G : EasyGraph graph

    source : node label
       Starting node for path

    target : node label, optional
       Ending node for path. If provided only predecessors between
       source and target are returned

    cutoff : integer, optional
        Maximum number of hops. Zero selects the source only.

    return_seen : bool, optional (default=None)
        Whether to return a dictionary, keyed by node, of the level (number of
        hops) to reach the node (as seen during breadth-first-search).

    Returns
    -------
    pred : dictionary
        All predecessors on shortest paths. A missing source warns and returns
        an empty mapping. With a target the result is a list. An unreachable
        target gives an empty list and a distance of -1 with return_seen=True.
        A missing target also issues a warning.


    (pred, seen): tuple of dictionaries
        If `return_seen` argument is set to `True`, then a tuple of dictionaries
        is returned. The first element is the dictionary, keyed by node, of
        predecessors in the shortest path. The second element is the dictionary,
        keyed by node, of the level (number of hops) to reach the node (as seen
        during breadth-first-search).

    Examples
    --------
    >>> G = eg.path_graph(4)
    >>> list(G)
    [0, 1, 2, 3]
    >>> eg.predecessor(G, 0)
    {0: [], 1: [0], 2: [1], 3: [2]}
    >>> eg.predecessor(G, 0, return_seen=True)
    ({0: [], 1: [0], 2: [1], 3: [2]}, {0: 0, 1: 1, 2: 2, 3: 3})


    """

    if source not in G:
        _warn_missing(source, "Source node")
        if target is None:
            return ({}, {}) if return_seen else {}
        return ([], -1) if return_seen else []
    if target is not None and target not in G:
        _warn_missing(target, "Target node")
        return ([], -1) if return_seen else []

    pred, seen = _predecessors(G, source, target, cutoff)
    if target is None:
        return (pred, seen) if return_seen else pred
    parents = pred.get(target, [])
    return (parents, seen.get(target, -1)) if return_seen else parents


def _predecessors(G, source, target, cutoff=None):
    seen = {source: 0}
    pred = {source: []}
    frontier = [source]
    level = 0
    # Finish the entire parent level before stopping at the target.
    while frontier and target not in seen and (cutoff is None or level < cutoff):
        level += 1
        current, frontier = frontier, []
        for v in current:
            for w in G.neighbors(v):
                if w not in seen:
                    pred[w] = [v]
                    seen[w] = level
                    frontier.append(w)
                elif seen[w] == level:
                    pred[w].append(v)
    return pred, seen
