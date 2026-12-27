"""Check request labels before selecting a Python, C++ or GPU implementation."""

from collections.abc import Iterable
from collections.abc import Mapping
from functools import wraps
from inspect import signature

from easygraph._gpu_operators import call_binder


def warn_missing(node, role="Node", hint="Check its value and type."):
    import sys
    import warnings

    from reprlib import repr as short

    # Point to the caller, past aliases and dispatch wrappers.
    frame = sys._getframe(1)
    level = 2
    while frame and frame.f_globals.get("__name__", "").startswith("easygraph."):
        frame = frame.f_back
        level += 1
    warnings.warn(f"{role} {short(node)} is not in the graph. {hint}", stacklevel=level)


def _present_labels(nodes, labels):
    for label in labels:
        try:
            present = label in nodes
        except TypeError:  # An unhashable value cannot be a node.
            continue
        if present:
            yield label


def node_bunch(nodes, labels):
    """Use the label index alone, including for native and compact graphs."""
    try:
        if labels in nodes:
            return iter((labels,))
    except TypeError:
        pass
    if not isinstance(labels, (str, bytes)):
        try:
            values = iter(labels)
        except TypeError:
            pass
        else:
            return _present_labels(nodes, values)
    warn_missing(labels)
    return iter(())


def selected_nodes(nodes, labels, strict):
    """Keep the first occurrence of each requested node, without consuming a generator twice.
    """
    if not isinstance(strict, bool):
        raise TypeError("strict must be True or False")
    selection = {}
    missing = 0
    for label in labels:
        try:
            present = label in nodes
        except TypeError:
            present = False
        if present:
            selection.setdefault(label, label)
        elif strict:
            from reprlib import repr as short

            from easygraph.exception import NodeNotFound

            raise NodeNotFound(
                f"Node {short(label)} is not in the graph. Check its value and type."
            )
        else:
            if not missing:
                first = label
            missing += 1
    if missing:
        hint = "Skipped it." if missing == 1 else f"Skipped {missing} missing entries."
        warn_missing(first, hint=hint)
    return selection


def _partial(function, graph, params, key, missing):
    """Run valid labels once. Keep positions in dense output, even for duplicates."""
    from math import nan

    labels = params[key]
    valid = params[key] = [s for i, s in enumerate(labels) if i not in missing]
    name = function.__name__
    if name == "betweenness_centrality":
        # Scores are per vertex. Missing sources contribute no paths.
        return function(graph, **params)
    native = getattr(graph, "cflag", False)
    # GraphC efficiency is positional except in the original CUDA binding.
    # An empty selection resolves this without materializing the graph.
    rows = (
        function(graph, **params) if valid or (native and name == "efficiency") else ()
    )
    if native and name == "multi_source_dijkstra":
        import numpy as np

        result = np.full((len(labels), len(graph)), nan)
        if valid:
            result[[i not in missing for i in range(len(labels))]] = rows
        return result
    # GraphC's CPU extension returns dense rows for some metrics. The GPU
    # adapter can return a label mapping for the very same graph.
    if name == "closeness_centrality" or (
        key == "nodes"
        and native
        and name != "hierarchy"
        and not isinstance(rows, Mapping)
    ):
        entries = (
            (rows[node] for node in valid) if isinstance(rows, Mapping) else iter(rows)
        )
        result = [nan if i in missing else next(entries) for i in range(len(labels))]
        if not native:
            return result
        import numpy as np

        return np.asarray(result, dtype=float)
    # A list or array cannot be a dictionary key. Omit just that entry.
    result = {}
    for i, s in enumerate(labels):
        if i in missing:
            try:
                result[s] = nan if key == "nodes" else {}
            except TypeError:
                continue
        else:
            result[s] = rows[s]
    return result


def check_sources(function):
    """Normalize query labels only. Never catch errors from an algorithm."""
    spec = signature(function)
    single = "source" in spec.parameters
    bind = call_binder(spec)
    key = next((k for k in ("nodes", "v", "sources") if k in spec.parameters), None)
    subset = function.__name__ in ("clustering", "eccentricity")

    @wraps(function)
    def checked(*args, **kwargs):
        # The most common positional query has neither a target nor a batch.
        if single and len(args) == 2 and not kwargs and args[1] in args[0]:
            return function(*args)
        if not single and len(args) == 1 and not kwargs:
            return function(*args)
        graph, params = bind(args, kwargs)
        if not hasattr(graph, "__contains__") or graph.is_multigraph():
            return function(*args, **kwargs)
        if "source" in params and params["source"] not in graph:
            warn_missing(params["source"], "Source node")
            return {}
        changed = False
        target = params.get("target")
        if target is not None and target not in graph:
            warn_missing(target, "Target node", "Returning all reachable nodes.")
            params["target"] = None
            changed = True
        labels = params.get(key)
        if labels is not None:
            if subset:
                # Strings and tuples may themselves be node labels.
                if labels in graph:
                    return function(*args, **kwargs)
                if isinstance(labels, (str, bytes)) or not isinstance(labels, Iterable):
                    warn_missing(labels)
                    return float("nan")
            # Freeze the batch before hashing labels. A callback can mutate
            # the supplied list, and a generator can only be consumed once.
            if not isinstance(labels, (tuple, range)):
                # A batch must not turn into an existing tuple-valued vertex.
                as_list = subset or isinstance(labels, list)
                labels = params[key] = list(labels) if as_list else tuple(labels)
                if as_list and not labels and function.__name__ == "efficiency":
                    # Keep explicit empty calls on the ordinary dispatch path.
                    labels = params[key] = ()
                changed = True
            # Track positions, since a bad label may itself be unhashable.
            missing = {i for i, s in enumerate(labels) if s not in graph}
            if missing:
                first = labels[min(missing)]
                if subset:
                    warn_missing(first, hint="Skipping missing nodes.")
                    params[key] = [s for i, s in enumerate(labels) if i not in missing]
                    return function(graph, **params) if params[key] else {}
                if key == "nodes":
                    warn_missing(first, hint="Missing scores are NaN.")
                else:
                    warn_missing(first, "Source node", "Skipping missing sources.")
                return _partial(function, graph, params, key, missing)
        if changed:
            return function(graph, **params)
        return function(*args, **kwargs)

    checked._eg_source_check = check_sources
    return checked
