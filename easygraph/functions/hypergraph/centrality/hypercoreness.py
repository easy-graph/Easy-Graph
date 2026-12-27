from collections import Counter
from itertools import chain


__all__ = ["size_independent_hypercoreness", "frequency_based_hypercoreness"]


def _hypercoreness(h, *, frequency_based):
    edges = [frozenset(edge) for edge in h.e[0] if len(edge) >= 2]
    if not edges:
        raise IndexError("Hypercoreness requires an edge with at least two vertices")

    # Count sizes before merging identical memberships from different groups.
    sizes = Counter(map(len, edges))
    orders = sorted(sizes) if frequency_based else range(2, max(sizes) + 1)
    scores = dict.fromkeys(range(h.num_v), 0.0)
    for m in orders:
        active = {edge for edge in edges if len(edge) >= m}
        shells = {}
        k_max = 0
        while active:
            degree = Counter(chain.from_iterable(active))
            # This core survives through its minimum degree. A cascade at
            # the next threshold still belongs to the same shell.
            k_max = max(k_max, min(degree.values()))
            shells.update(dict.fromkeys(degree, k_max))
            keep = {v for v, d in degree.items() if d > k_max}
            if len(keep) < m:
                break
            # Shrinking can merge edges or leave a vertex with no edges.
            reduced = (edge & keep for edge in active)
            active = {edge for edge in reduced if len(edge) >= m}

        weight = sizes[m] / len(edges) if frequency_based else 1.0
        # Only vertices with positive degree entered a shell, so k_max >= 1.
        for v, k in shells.items():
            scores[v] += weight * k / k_max
    return scores


def size_independent_hypercoreness(h):
    """The size_independent_hypercoreness of nodes in hypergraph.

    Parameters
    ----------
    h : eg.Hypergraph.


    Returns
    ----------
    dict
        Centrality, where keys are node IDs and values are hypercoreness scores.

    References
    ----------
    Mancastroppa, M., Iacopini, I., Petri, G. et al. Hyper-cores promote localization and efficient seeding in higher-order processes. Nat Commun 14, 6223 (2023). https://doi.org/10.1038/s41467-023-41887-2.

    """
    return _hypercoreness(h, frequency_based=False)


def frequency_based_hypercoreness(h):
    r"""The frequency-based hypercoreness of nodes in hypergraph.

     Parameters
     ----------
     h : easygraph.Hypergraph


    Returns
    -------
    dict : Centrality, where keys are node IDs and values are hypercoreness scores.

    References
    ----------
    Mancastroppa, M., Iacopini, I., Petri, G. et al. Hyper-cores promote localization and efficient seeding in higher-order processes. Nat Commun 14, 6223 (2023). https://doi.org/10.1038/s41467-023-41887-2

    """
    return _hypercoreness(h, frequency_based=True)
