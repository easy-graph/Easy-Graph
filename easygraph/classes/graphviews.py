from functools import partial
from types import MethodType
from weakref import ref

from easygraph.classes._state_tracking import notify
from easygraph.classes._state_tracking import subscribe
from easygraph.classes.directed_graph import DiGraph
from easygraph.utils.exception import EasyGraphNotImplemented


__all__ = ["reverse_view"]


class _ReverseDiGraph(DiGraph):
    """Use the shared edge factory even for new edges inserted via a view.

    Exact DiGraph builders bind new edges to self, which may be a temporary
    view. The underlying graph must own the attributes for their lifetime.
    """


def _refresh_reverse(view, graph, generation, edge_data, keys):
    # An attribute notification refines the preceding topology notification.
    if edge_data is None:
        view.cache = {}
        view._mutation_generation = generation
    notify(view, edge_data, keys)


def _reduce_reverse(view_ref, protocol):
    # The graph may still be restoring its own attributes. Serialize the
    # shared mappings by reference instead of reading them back from it.
    view = view_ref()
    state = vars(view).copy()
    del state["cache"], state["__reduce_ex__"]
    return _empty_reverse, (type(view),), state


def _empty_reverse(view_type):
    # Memoize the view before traversing a graph that may refer back to it.
    view = view_type()
    view.__setstate__ = MethodType(_restore_reverse, view)
    return view


def _restore_reverse(view, state):
    # Only the original graph's __setstate__ should bind the edge owners.
    del view.__setstate__
    vars(view).update(state)
    _observe_reverse(view)


def _observe_reverse(view):
    view.__reduce_ex__ = partial(_reduce_reverse, ref(view))
    subscribe(view._graph, MethodType(_refresh_reverse, view))


def reverse_view(G):
    """Return a live view of a Python directed graph with its arcs reversed."""
    if not isinstance(G, DiGraph) or not G.is_directed():
        raise EasyGraphNotImplemented("reverse_view requires a Python directed graph")

    newG = _ReverseDiGraph() if type(G) is DiGraph else G.__class__()
    newG._graph = G
    newG.graph = G.graph
    newG._node = G._node
    newG._ndata = G._ndata
    newG._adj, newG._pred = G._pred, G._adj
    newG.node_attr_dict_factory = G.node_attr_dict_factory
    newG.adjlist_inner_dict_factory = G.adjlist_inner_dict_factory
    if G.is_multigraph():
        newG.edge_key_dict_factory = G.edge_key_dict_factory
    G._copy_edge_attr_factory_to(newG)

    # Share mutations, but keep direction-dependent caches separate. The
    # observer holds the view weakly, even when the original graph lives on.
    newG._new_edge_attr_dict = G._new_edge_attr_dict
    newG._clear_cache = G._clear_cache
    newG._mutation_generation = getattr(G, "_mutation_generation", 0)
    _observe_reverse(newG)
    return newG
