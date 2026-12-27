import random

from operator import index

from easygraph.utils import EasyGraphError
from easygraph.utils.decorators import not_implemented_for


__all__ = ["enumerate_subgraph", "random_enumerate_subgraph"]


def _size(k):
    k = index(k)
    if k < 1:
        raise ValueError("k must be positive")
    return k


@not_implemented_for("multigraph")
def enumerate_subgraph(G, k: int):
    """List each weakly connected induced set of k vertices once.

    Labels need only be hashable. A one-vertex set includes an isolate.
    This implements the ESU search of Wernicke, *Efficient detection of
    network motifs* (2006).
    """
    k = _size(k)
    if k > len(G):
        return []
    if getattr(G, "cflag", False):
        from cpp_easygraph import cpp_enumerate_subgraph

        return cpp_enumerate_subgraph(G, k)
    return _enumerate(G, k, None)


@not_implemented_for("multigraph")
def random_enumerate_subgraph(G, k: int, cut_prob: list):
    """Sample connected sets with one retention probability per search depth.

    A list of k ones gives the full enumeration. A zero at any level
    prevents a complete set. Use random.seed before a call for repeatability
    with the same graph order. See Wernicke, *A faster algorithm for detecting
    network motifs* (2005).
    """
    k = _size(k)
    if len(cut_prob) != k:
        raise EasyGraphError("cut_prob must contain one probability per level")
    rates = tuple(float(p) for p in cut_prob)
    if not all(0 <= p <= 1 for p in rates):
        raise ValueError("each probability must be between 0 and 1")
    if k > len(G) or 0 in rates:
        return []
    return _enumerate(G, k, rates)


def _enumerate(G, k, rates):
    if k == 1:
        return [{u} for u in G if rates is None or random.random() < rates[0]]

    # Only the earliest vertex of a set can start its search. One linked
    # list of candidates serves all siblings. When leaving a level, remove
    # just the entries introduced there, in reverse insertion order.
    order = {node: i for i, node in enumerate(G)}
    neighbors = G.all_neighbors
    output, path, stack = [], [], []
    end = object()
    previous = {}

    def push(v, first):
        size = len(previous)
        for u in neighbors(v):
            if order[u] > start and u not in previous:
                previous[u] = first
                first = u
        stack.append((first, size))
        path.append(v)

    for root, start in order.items():
        if start + k > len(order):
            break
        if rates is not None and random.random() >= rates[0]:
            continue
        push(root, end)
        while stack:
            node, size = stack[-1]
            if node is end:
                while len(previous) > size:
                    previous.popitem()
                stack.pop()
                path.pop()
                continue
            first = previous[node]
            stack[-1] = first, size
            if rates is not None and random.random() >= rates[len(path)]:
                continue
            if len(path) + 1 == k:
                output.append({*path, node})
            else:
                push(node, first)
    return output
