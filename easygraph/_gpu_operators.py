"""The stable graph algorithm registry. No runtime or CUDA imports."""

from typing import Tuple


# Operation names match the evidence-backed single/native binding registry;
# attribute names are the exact objects exported as ``easygraph.<name>``.
DIRECT_PUBLIC_FUNCTIONS: Tuple[Tuple[str, str], ...] = (
    ("pagerank", "pagerank"),
    ("mst", "minimum_spanning_tree"),
    ("lcc", "clustering"),
    ("wcc", "connected_components"),
    ("scc", "strongly_connected_components"),
    ("bfs", "bfs"),
    ("dijkstra", "single_source_dijkstra"),
    ("bellman_ford", "multi_source_bellman_ford"),
    ("sssp", "multi_source_dijkstra"),
    ("kcore", "k_core"),
    ("bc", "betweenness_centrality"),
    ("closeness", "closeness_centrality"),
    ("effective_size", "effective_size"),
    ("efficiency", "efficiency"),
    ("constraint", "constraint"),
    ("hierarchy", "hierarchy"),
)


def call_binder(signature):
    """Bind common graph calls without rebuilding an inspect.BoundArguments.

    Check each argument layout with Python's signature machinery once. Store
    only parameter names and function defaults, never caller data. Complex
    variadic signatures retain the full Python binder.
    """
    from functools import lru_cache
    from inspect import Parameter

    names = tuple(signature.parameters)
    simple = names[:1] == ("G",) and all(
        p.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
        for p in signature.parameters.values()
    )

    @lru_cache(maxsize=32)
    def validate(size, keys):
        # Binding here rejects unknown or repeated names, extra positional
        # arguments and missing required values before dispatch.
        bound = signature.bind(*([None] * size), **dict.fromkeys(keys))
        bound.apply_defaults()
        return dict(bound.arguments)

    def bind(args, kwargs):
        if not simple:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            params = dict(bound.arguments)
        else:
            params = validate(len(args), tuple(kwargs)).copy()
            if len(args) == 1:
                params["G"] = args[0]
            elif args:
                params.update(zip(names, args))
            if kwargs:
                params.update(kwargs)
        return params.pop("G", None), params

    return bind
