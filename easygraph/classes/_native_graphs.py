"""Materialize both native types only when native graphs are requested."""

from .graph import Graph as _Graph


try:
    import cpp_easygraph as _cpp
except ImportError:
    _cpp = None


class _MissingExtension:
    def __init__(self, **graph_attr):
        raise RuntimeError(
            "Native graph classes require the compiled cpp_easygraph extension."
        )


class GraphC(getattr(_cpp, "Graph", _MissingExtension)):
    __module__ = "easygraph.classes.graph"
    cflag = 1
    run = _Graph.run


class DiGraphC(getattr(_cpp, "DiGraph", _MissingExtension)):
    __module__ = "easygraph.classes.directed_graph"
    cflag = 1
    run = _Graph.run


def _convert(source, target, *, standard):
    """Build an independent native graph and defer link projections until use."""
    from .graph import _CacheAwareEdgeAttrDict

    convert = getattr(_cpp, "_graph_from_python", None)
    if standard and convert is not None and source.edge_attr_dict_factory is dict:
        result = convert(target, source.nodes, source.adj, _CacheAwareEdgeAttrDict)
        if result is not None:
            result.graph.update(source.graph)
            return result

    result = target()
    result.graph.update(source.graph)
    if convert is not None and standard and source.edge_attr_dict_factory is dict:
        nodes = source.nodes
        result.add_nodes(list(nodes), list(nodes.values()))
        result.add_edges_from(source.edges)
    else:
        # Preserve custom mappings, subclass edge order and older extensions.
        for node, attrs in source.nodes.items():
            result.add_node(node, **attrs)
        for u, v, attrs in source.edges:
            result.add_edge(u, v, **attrs)
        if convert is None:
            result.generate_linkgraph()
    return result


class _Topology(dict):
    """Expose native topology for lookup. Structural edits use graph methods."""

    __slots__ = ()

    def _structural_edit(self, *args, **kwargs):
        raise TypeError(
            "Use add_edge, remove_edge, add_node or remove_node to change native"
            " topology"
        )

    def __setitem__(self, key, value):
        # Python writes back the same object after an in-place attribute |=.
        if key not in self or self[key] is not value:
            self._structural_edit()

    __delitem__ = (
        clear
    ) = pop = popitem = update = setdefault = __ior__ = _structural_edit

    def __reduce_ex__(self, protocol):
        return dict, (dict(self),)


class _NativeAttributes(dict):
    """Write through to matching native storage before publishing an edit.

    Old, detached views cannot silently overwrite a newer value. Copies and
    serialized dictionaries are plain snapshots and never retain the graph.
    """

    __slots__ = ("_owner", "_source", "_target")

    def __init__(self, owner, source, target):
        self._owner = owner
        self._source = source
        self._target = target

    def _apply(self, operation, *args, **kwargs):
        updated = dict(self)
        result = operation(updated, *args, **kwargs)
        graph = self._owner()
        if graph is not None:
            updated = graph._replace_attributes(
                self._source, self._target, self, updated
            )
        dict.clear(self)
        dict.update(self, updated)
        return result

    def __setitem__(self, key, value):
        self._apply(dict.__setitem__, key, value)

    def __delitem__(self, key):
        self._apply(dict.__delitem__, key)

    def clear(self):
        self._apply(dict.clear)

    def pop(self, *args):
        return self._apply(dict.pop, *args)

    def popitem(self):
        return self._apply(dict.popitem)

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *args, **kwargs):
        self._apply(dict.update, *args, **kwargs)

    def __ior__(self, other):
        self.update(other)
        return self

    def __reduce_ex__(self, protocol):
        return dict, (dict(self),)
