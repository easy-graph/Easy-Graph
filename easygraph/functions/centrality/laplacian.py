from collections import defaultdict

from easygraph.utils.decorators import not_implemented_for
from easygraph.utils.misc import split
from easygraph.utils.misc import split_len

from ._host import worker_limit


__all__ = ["laplacian"]


@not_implemented_for("multigraph")
def laplacian(G, n_workers=None):
    """Returns the laplacian centrality of each node in the weighted graph

    Parameters
    ----------
    G : graph
        Use outgoing adjacency rows, with missing weights equal to one.
        Each self-loop contributes once to its row.

    Returns
    -------
    CL : dict
        the laplacian centrality of each node in the weighted graph

    Examples
    --------
    Returns the laplacian centrality of each node in the weighted graph G

    >>> laplacian(G)

    Reference
    ---------
    .. [1] Xingqin Qi, Eddie Fuller, Qin Wu, Yezhou Wu, Cun-Quan Zhang.
    "Laplacian centrality: A new centrality measure for weighted networks."
    Information Sciences, Volume 194, Pages 240-253, 2012.

    """
    from math import frexp

    from numpy import generic
    from numpy import ndarray

    n_workers = worker_limit(n_workers)
    adj = G.adj

    def weight(attrs):
        if not attrs:
            return 1
        w = attrs.get("weight", 1)
        if isinstance(w, generic) or (type(w) is ndarray and w.ndim == 0):
            return w.item()
        return w

    # Energy and losses are both quadratic. Use one scale for all chunks
    # before squaring floats, keeping integer-only sums exact.
    scale = 0
    floating = False
    for neighbors in adj.values():
        for attrs in neighbors.values():
            w = weight(attrs)
            floating = floating or isinstance(w, float)
            magnitude = abs(w)
            if magnitude > scale:
                scale = magnitude
    # A power of two shifts the exponent without rounding ordinary weights.
    scale = 2.0 ** (frexp(scale)[1] - 1) if floating and scale else None

    # Dictionary lookup identifies loops even for NaN. Only positions and
    # weights cross process boundaries, so labels retain their identity.
    positions = {node: i for i, node in enumerate(G)}

    def rows(nodes):
        for u in nodes:
            row = []
            for v, attrs in adj[u].items():
                w = weight(attrs)
                row.append((positions[v], w if scale is None else w / scale))
            if row:
                yield positions[u], row

    if n_workers is None or n_workers == 1:
        energy, losses = _energy_losses(rows(positions), len(positions))
    else:
        from multiprocessing import Pool

        nodes = list(positions)
        if len(nodes) > n_workers * 30000:
            chunks = split_len(nodes, step=30000)
        else:
            chunks = split(nodes, n_workers)
        if not chunks:
            return {}
        energy = 0
        losses = [0] * len(nodes)
        batches = (list(rows(chunk)) for chunk in chunks)
        with Pool(min(n_workers, len(chunks))) as pool:
            for subtotal, changes in pool.imap(_energy_losses, batches):
                energy += subtotal
                for node, change in changes.items():
                    losses[node] += change
    if not energy:
        return {}
    return {node: losses[i] / energy for node, i in positions.items()}


def _energy_losses(rows, size=None):
    energy = 0
    # Each worker only needs to return the nodes touched by its rows.
    losses = defaultdict(int) if size is None else [0] * size
    for u, row in rows:
        strength = sum(w for _, w in row)
        value = strength * strength + sum(w * w for _, w in row)
        energy += value
        losses[u] += value
        # Deleting v costs strength**2 - (strength - w)**2 + w**2
        # in row u. A loop was already counted with its entire row.
        for v, w in row:
            if v != u:
                losses[v] += 2 * strength * w
    return energy, losses


def sort(data):
    return dict(sorted(data.items(), key=lambda x: x[0], reverse=True))


def output(data, path):
    import json

    data = sort(data)
    json_str = json.dumps(data, ensure_ascii=False, indent=4)
    with open(path, "w", encoding="utf-8") as json_file:
        json_file.write(json_str)
