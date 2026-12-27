from .. import _CYCLE_RATIO_EXPORTS
from .betweenness import *
from .degree import *
from .ego_betweenness import *
from .eigenvector import *
from .flowbetweenness import *
from .katz_centrality import *
from .laplacian import *
from .pagerank import *


# When Torch is present, the historical wildcard export binds the public
# name "centrality" to hypergraph.centrality. A saved ordinary module must
# be able to resolve these names even before that export takes place.
_HYPERGRAPH_ALIASES = frozenset(
    (
        "hyepergraph_degree_centrality",
        "size_independent_hypercoreness",
        "frequency_based_hypercoreness",
        "s_betweenness",
        "s_closeness",
        "s_eccentricity",
        "vector_centrality",
        "hypercoreness",
        "s_centrality",
    )
)


def __getattr__(name):
    # Closeness also loads the path and clustering algorithms. Defer those
    # families when an application only asks for PageRank.
    if name in ("closeness", "closeness_centrality", "__all__"):
        from .closeness import closeness_centrality

        globals()["closeness_centrality"] = closeness_centrality
        if name == "__all__":
            return [key for key in globals() if not key.startswith("_")]
        return globals()[name]
    # Cycle algorithms do not need Torch. An unknown name must not trigger
    # an optional import either.
    if name in _CYCLE_RATIO_EXPORTS or name == "cycle_ratio":
        from ..hypergraph import centrality

        return getattr(centrality, name)
    if name in _HYPERGRAPH_ALIASES:
        from ..._optional import HAS_TORCH

        if HAS_TORCH:
            from ..hypergraph import centrality

            return getattr(centrality, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    names = {"closeness", "closeness_centrality", "cycle_ratio", *_CYCLE_RATIO_EXPORTS}
    return sorted(set(globals()) | names)
