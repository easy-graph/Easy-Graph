import os
from contextvars import ContextVar

_gpu_suspended = ContextVar("easygraph_gpu_suspended", default=False)


def is_gpu_suspended():
    return _gpu_suspended.get()


def call_without_gpu(fn):
    token = _gpu_suspended.set(True)
    try:
        try:
            import cpp_easygraph
        except ImportError:
            return fn()
        native_call = getattr(cpp_easygraph, "_call_without_gpu", None)
        return native_call(fn) if native_call is not None else fn()
    finally:
        _gpu_suspended.reset(token)


_TRUE_VALUES = {"1", "TRUE", "ON", "YES"}


def _env_true(name):
    return os.environ.get(name, "").strip().upper() in _TRUE_VALUES


def gpu_runtime_enabled():
    return not is_gpu_suspended() and _env_true("EASYGRAPH_ENABLE_GPU")


def gpu_strict_errors():
    return _env_true("EASYGRAPH_GPU_STRICT_ERRORS")


def graph_nodes_list(G):
    nodes = G.nodes
    if hasattr(nodes, "keys"):
        return list(nodes.keys())
    return list(nodes)


def build_node_index(G):
    nodes = graph_nodes_list(G)
    return nodes, {node: idx for idx, node in enumerate(nodes)}


def indexed_edges(G, node_to_idx, undirected_projection=False, weight_key=None):
    rows = []
    if undirected_projection:
        seen = set()
        for u, v, data in G.edges:
            iu = node_to_idx[u]
            iv = node_to_idx[v]
            if iu == iv:
                continue
            if iu > iv:
                iu, iv = iv, iu
            key = (iu, iv)
            if key in seen:
                continue
            seen.add(key)
            if weight_key is None:
                rows.append((iu, iv))
            else:
                rows.append((iu, iv, float(data.get(weight_key, 1))))
        return rows

    for u, v, data in G.edges:
        iu = node_to_idx[u]
        iv = node_to_idx[v]
        if weight_key is None:
            rows.append((iu, iv))
        else:
            rows.append((iu, iv, float(data.get(weight_key, 1))))
    return rows
