import easygraph as eg


__all__ = [
    "convert_graph_class",
]


def _split_attributes(attrs, reserved):
    kwargs, rest = {}, {}
    for name, value in attrs.items():
        if isinstance(name, str) and name != "self" and name not in reserved:
            kwargs[name] = value
        else:
            rest[name] = value
    return kwargs, rest


def convert_graph_class(G, graph_class):
    """Copy nodes and edges in their original iteration order."""
    H = graph_class()
    H.graph.update(G.graph)
    if type(H) in (eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph):
        H.add_nodes_from((n, dict(attrs)) for n, attrs in G.nodes.items())
        if G.is_multigraph() and not H.is_multigraph():
            H.add_edges_from((u, v, attrs) for u, v, _, attrs in G.edges)
        else:
            H.add_edges_from(G.edges)
    else:
        # Custom targets may only implement the single-item insertion hooks.
        node_args = ("node", "node_for_adding", "node_attr")
        for node, attrs in G.nodes.items():
            kwargs, rest = _split_attributes(attrs, node_args)
            H.add_node(node, **kwargs)
            if rest:
                H.nodes[node].update(rest)
        multi = hasattr(H, "is_multigraph") and H.is_multigraph()
        reserved = (
            ("u", "v", "u_for_edge", "v_for_edge", "key", "attr")
            if multi
            else ("u", "v", "u_of_edge", "v_of_edge", "edge_attr")
        )
        for edge in G.edges:
            u, v = edge[:2]
            kwargs, rest = _split_attributes(edge[-1], reserved)
            if multi and len(edge) == 4:
                kwargs["key"] = edge[2]
            key = H.add_edge(u, v, **kwargs)
            if rest:
                data = H[u][v]
                (data[key] if multi else data).update(rest)
    return H
