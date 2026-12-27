"""Import each graph format only when its reader or writer is requested."""

from importlib import import_module as _import_module


# Include the format modules themselves. Older wildcard imports exposed
# both the functions and these submodules, in this order.
_FORMATS = {
    "edgelist": (
        "parse_edgelist",
        "generate_edgelist",
        "write_edgelist",
        "read_edgelist",
        "read_weighted_edgelist",
        "write_weighted_edgelist",
    ),
    "gexf": ("write_gexf", "relabel_gexf_graph", "generate_gexf", "read_gexf"),
    "gml": ("read_gml", "parse_gml", "generate_gml", "write_gml"),
    "graphml": (
        "write_graphml",
        "read_graphml",
        "generate_graphml",
        "write_graphml_xml",
        "write_graphml_lxml",
        "parse_graphml",
        "GraphMLWriter",
        "GraphMLReader",
    ),
    "graphviz": ("write_dot", "read_dot", "from_agraph", "to_agraph"),
    "json_graph": ("node_link", "node_link_graph"),
    "pajek": ("read_pajek", "parse_pajek", "generate_pajek", "write_pajek"),
    "pickle": ("read_pickle", "write_pickle"),
    "ucinet": ("generate_ucinet", "read_ucinet", "parse_ucinet", "write_ucinet"),
}
_OWNERS = {
    name: module
    for module, names in _FORMATS.items()
    for name in (module, *names)
}
__all__ = list(_OWNERS)


def __getattr__(name):
    owner = _OWNERS.get(name)
    if owner is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = _import_module("." + owner, __name__)
    value = module if owner == name else getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
