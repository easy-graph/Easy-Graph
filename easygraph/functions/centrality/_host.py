"""Optional immutable host layout for repeated shortest-path centrality."""


def worker_limit(n_workers):
    from operator import index

    if n_workers is None:
        return None
    workers = index(n_workers)
    if workers < 1 or workers > 2**31 - 1:
        raise ValueError("n_workers must be a positive 32-bit integer")
    return workers


def evaluate(graph, view, ids, bc, normalized, endpoints, workers, dense):
    """Use an optional paired host traversal, preserving older extensions."""
    if bc:
        from easygraph._gpu_context import _centrality_pair

        request = _centrality_pair.get()
        if request is not None and request[0] is graph and hasattr(view, "pair"):
            pair = view.pair(ids, normalized, endpoints, workers=workers or 0)
            if pair is None:
                return None
            scores, closeness = pair
            request[1].append(closeness if request[2] else closeness.tolist())
            return scores if request[2] else scores.tolist()
    result = view.scores(ids, bc, normalized, endpoints, workers=workers or 0)
    return result if dense or result is None else result.tolist()


def scores(graph, weight, sources, bc, normalized=False, endpoints=False, workers=None):
    from easygraph.functions._host_paths import _snapshot

    if sources is not None and type(sources) not in (tuple, list, range):
        return None
    # Keep sparse searches on small components if no numeric layout exists yet.
    sparse = (
        workers is None
        and not bc
        and sources is not None
        and len(sources) <= 2
        and len(graph) > 1024
    )
    saved = _snapshot(graph, weight, create=not sparse)
    if saved is None:
        return None
    ids = None if sources is None else [saved.index[v] for v in sources]
    result = evaluate(graph, saved.view, ids, bc, normalized, endpoints, workers, False)
    if saved.generation != graph._mutation_generation:
        raise RuntimeError("Graph changed during centrality execution")
    return result


def reference(graph, weight, sources, normalized, endpoints):
    """Use the ordinary reference for zero or indistinguishable increments."""
    import numpy as np

    from easygraph._gpu_context import call_without_gpu

    from .betweenness import betweenness_centrality

    result = call_without_gpu(
        lambda: betweenness_centrality(
            graph.py(),
            weight=weight,
            sources=sources,
            normalized=normalized,
            endpoints=endpoints,
        )
    )
    return np.asarray(result, dtype=float)
