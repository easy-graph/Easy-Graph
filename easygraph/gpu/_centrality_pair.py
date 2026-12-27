"""Share a traversal between adjacent, equivalent centrality requests.

Only the final vector of closeness scalars crosses the step boundary. A
failed request, graph edit or different source order cannot serve
a result from an earlier traversal. No device buffers survive via this module.
"""

from time import perf_counter

from easygraph._gpu_context import _centrality_pair as _receiver


def opportunities(jobs):
    """Indices of Brandes requests immediately followed by matching closeness."""
    result = set()
    for i in range(len(jobs) - 1):
        left = jobs[i]
        if left is None or left[2] != "bc":
            continue
        right = jobs[i + 1]
        if right is None or right[2] != "closeness" or left[1] is not right[1]:
            continue
        a, b = left[4], right[4]
        if a.get("n_workers") is not None or b.get("n_workers") is not None:
            continue
        weight = a.get("weight")
        if not isinstance(weight, (str, type(None))) or weight != b.get("weight"):
            continue
        u, v = a.get("sources"), b.get("sources")
        if u is not v and (
            u is None or v is None or len(u) != len(v) or tuple(u) != tuple(v)
        ):
            continue
        # A bounded tail on each output vector leaves room for kernel
        # scratch inside the dispatcher's ordinary allocation allowance.
        count = len(left[1]) if u is None else len(u)
        if 0 < count <= 1 << 22:
            result.add(i)
    return result


def receive(graph):
    current = _receiver.get()
    if current is not None and current[0] is graph:
        return current[1]
    return None


def collect(graph, fn, params):
    """A nested or concurrent workflow cannot consume this request's scalars."""
    from . import _cooperative as engine

    generation = getattr(graph, "_mutation_generation", None)
    scalars = []
    token = _receiver.set((graph, scalars, engine._array_output.get()))
    try:
        values = fn(graph, **params)
    finally:
        _receiver.reset(token)
    if len(scalars) != 1 or generation is None:
        return values, None
    info = engine.last_execution() or {}
    if info.get("backend") == "cooperative":
        if info.get("operation") != "bc" or info.get("generation") != generation:
            return values, None
    else:
        info = dict(
            info, operation="bc", backend="default", generation=generation, devices=()
        )
    return values, (generation, scalars[0], info)


def deliver(graph, fn, params, bundle, start):
    from . import _cooperative as engine

    generation, values, previous = bundle
    if generation != graph._mutation_generation:
        return fn(graph, **params)
    info = dict(
        previous,
        operation="closeness",
        shared_with="bc",
        reason="Computed during the preceding betweenness traversal",
        elapsed_ms=(perf_counter() - start) * 1000,
    )
    engine._last.set(info)
    return values
