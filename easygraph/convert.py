import sys
import warnings

from collections.abc import Collection
from collections.abc import Generator
from collections.abc import Iterator
from copy import deepcopy
from typing import TYPE_CHECKING
from typing import Any
from typing import Iterable
from typing import List
from typing import Optional
from typing import Union

import easygraph as eg

from easygraph.utils.exception import EasyGraphError


if TYPE_CHECKING:
    import networkx as nx
    import torch_geometric

    from easygraph import DiGraph
    from easygraph import Graph

__all__ = [
    "from_dict_of_dicts",
    "to_easygraph_graph",
    "from_edgelist",
    "from_dict_of_lists",
    "from_networkx",
    "from_dgl",
    "from_pyg",
    "to_networkx",
    "to_dgl",
    "to_pyg",
    "dict_to_hypergraph",
]


def _conversion_target(create_using):
    if create_using is None:
        return eg.Graph()
    if isinstance(create_using, type) or not hasattr(create_using, "add_nodes_from"):
        return create_using()
    return create_using


def _fresh_graph(G):
    # Graph constructors also pass their freshly initialized instance.
    return isinstance(G, eg.Graph) and not (
        getattr(G, "_mutation_generation", 0) or G._node or G.graph or G._ndata
    )


def _conversion_graph(create_using):
    """Reuse a supplied graph without resetting its mutation generation."""
    G = _conversion_target(create_using)
    if G is not create_using or _fresh_graph(G):
        return G
    if hasattr(G, "clear"):
        G.clear()
        return G

    if isinstance(G, eg.Graph):
        G._prepare_topology_write()
        G._ndata.clear()
        G._node_index.clear()
        G._id = 0
        if not G.is_directed():
            G._raw_selfloop_dict.clear()
            G.extra_selfloop = False
        G.__dict__.pop("_has_extra_selfloop", None)
    # The graph removes both adjacency indices and notifies existing views.
    G.graph.clear()
    G.remove_nodes_from(list(G))
    return G


def _is_sparse_dict(data):
    # SciPy DOK matrices and arrays can inherit from dict.
    if type(data) is dict:
        return False
    issparse = getattr(sys.modules.get("scipy.sparse"), "issparse", None)
    return issparse is not None and issparse(data)


def to_easygraph_graph(data, create_using=None, multigraph_input=False):
    """Make a EasyGraph graph from a known data structure.

    The preferred way to call this is automatically
    from the class constructor

    >>> d = {0: {1: {"weight": 1}}}  # dict-of-dicts single edge (0,1)
    >>> G = eg.Graph(d)

    instead of the equivalent

    >>> G = eg.from_dict_of_dicts(d)

    Parameters
    ----------
    data : object to be converted

        Current known types are:
         any EasyGraph graph
         dict-of-dicts
         dict-of-lists
         container (e.g. set, list, tuple) of edges
         iterator (e.g. itertools.chain) that produces edges
         generator of edges
         Pandas DataFrame (row per edge)
         numpy matrix
         numpy ndarray
         scipy sparse matrix
         pygraphviz agraph

    create_using : EasyGraph graph constructor, optional (default=eg.Graph)
        Graph type to create. If graph instance, then cleared before populated.

    multigraph_input : bool (default False)
        If True and  data is a dict_of_dicts,
        try to create a multigraph assuming dict_of_dict_of_lists.
        If data and create_using are both multigraphs then create
        a multigraph from a multigraph.

    """

    # Concrete arrays and frames imply their packages are already loaded.
    # Column names such as "adj" can also look like graph properties.
    frame = getattr(sys.modules.get("pandas"), "DataFrame", None)
    if frame is not None and isinstance(data, frame):
        from .utils.convert_to_matrix import from_pandas_adjacency
        from .utils.convert_to_matrix import from_pandas_edgelist

        endpoints = "source" in data.columns and "target" in data.columns
        square = data.shape[0] == data.shape[1]
        if square and (not endpoints or data.index.isin(data.columns).all()):
            try:
                return from_pandas_adjacency(data, create_using=create_using)
            except Exception as err:
                msg = "Input is not a correct Pandas DataFrame adjacency matrix."
                raise eg.EasyGraphError(msg) from err
        try:
            attributes = None if endpoints and data.shape[1] == 2 else True
            return from_pandas_edgelist(
                data, edge_attr=attributes, create_using=create_using
            )
        except Exception as err:
            msg = "Input is not a correct Pandas DataFrame adjacency edge-list."
            raise eg.EasyGraphError(msg) from err

    # EasyGraph graph type
    if hasattr(data, "adj"):
        if data is create_using:
            return data
        try:
            compact = getattr(data, "_compact_csr", False) or getattr(
                data, "_eggpu_bulk_csr", False
            )
            if not compact:
                graph, nodes = data.graph, data.nodes
                if isinstance(create_using, eg.Graph) and nodes is create_using.nodes:
                    # A reverse view also shares the node and graph dictionaries.
                    graph, nodes = dict(graph), dict(nodes)
            result = from_dict_of_dicts(
                data.adj,
                create_using=create_using,
                multigraph_input=data.is_multigraph(),
            )
            if compact:
                return result
            result.graph.update(graph)
            if isinstance(result, eg.Graph):
                # A custom node attribute mapping may itself be hashable.
                target_nodes = result.nodes
                for n, dd in nodes.items():
                    target_nodes[n].update(dd)
            else:
                result.add_nodes_from((n, dict(dd)) for n, dd in nodes.items())
            return result
        except Exception as err:
            raise eg.EasyGraphError("Input is not a correct EasyGraph graph.") from err

    # pygraphviz  agraph
    if hasattr(data, "is_strict"):
        try:
            return eg.from_pyGraphviz_agraph(data, create_using=create_using)
        except Exception as err:
            raise eg.EasyGraphError("Input is not a correct pygraphviz graph.") from err

    # dict of dicts/lists
    if isinstance(data, dict) and not _is_sparse_dict(data):
        keep_loops = getattr(create_using, "extra_selfloop", False) and _fresh_graph(
            create_using
        )
        try:
            # Skip the mutating probe for neighbor lists. Mixed rows may still
            # need the fallback below after one or more dictionary rows.
            if multigraph_input or hasattr(next(iter(data.values()), {}), "items"):
                return from_dict_of_dicts(
                    data, create_using=create_using, multigraph_input=multigraph_input
                )
        except Exception as err:
            if multigraph_input is True:
                raise eg.EasyGraphError(
                    f"converting multigraph_input raised:\n{type(err)}: {err}"
                )
            # A rejected attribute mapping must not become an unweighted edge.
            if all(
                hasattr(row, "items")
                and all(hasattr(attrs, "items") for _, attrs in row.items())
                for row in data.values()
            ):
                raise
        try:
            result = from_dict_of_lists(data, create_using=create_using)
        except Exception as err:
            raise TypeError("Input is not known type.") from err
        if keep_loops:
            result.extra_selfloop = True
        return result

    array = getattr(sys.modules.get("numpy"), "ndarray", None)
    if array is not None and isinstance(data, array):
        from .utils.convert_to_matrix import from_numpy_array

        try:
            return from_numpy_array(data, create_using=create_using)
        except Exception as err:
            raise eg.EasyGraphError(
                "Input is not a correct numpy matrix or array."
            ) from err

    # scipy sparse matrix - any format
    try:
        if hasattr(data, "format"):
            from .utils.convert_to_matrix import from_scipy_sparse_matrix

            try:
                return from_scipy_sparse_matrix(data, create_using=create_using)
            except Exception as err:
                raise eg.EasyGraphError(
                    "Input is not a correct scipy sparse matrix type."
                ) from err
    except ImportError:
        warnings.warn("scipy not found, skipping conversion test.", ImportWarning)

    # Note: most general check - should remain last in order of execution
    # Includes containers (e.g. list, set, dict, etc.), generators, and
    # iterators (e.g. itertools.chain) of edges

    if isinstance(data, (Collection, Generator, Iterator)):
        try:
            return from_edgelist(data, create_using=create_using)
        except Exception as err:
            raise eg.EasyGraphError("Input is not a valid edge list") from err

    raise eg.EasyGraphError("Input is not a known data type for conversion.")


def from_dict_of_lists(d, create_using=None):
    # Removing nodes mutates both adjacency indices, including shared row views.
    if isinstance(create_using, eg.Graph) and create_using:
        d = {u: tuple(row) for u, row in d.items()}
    G = _conversion_graph(create_using)
    G.add_nodes_from(d)
    if G.is_multigraph() and not G.is_directed():
        for node, nbrlist in d.items():
            # Only edges from earlier rows can cancel a reverse occurrence.
            reverse = {nbr: len(keys) for nbr, keys in G[node].items()}
            for nbr in nbrlist:
                if reverse.get(nbr):
                    reverse[nbr] -= 1
                else:
                    G.add_edge(node, nbr)
    else:
        G.add_edges_from(
            ((node, nbr) for node, nbrlist in d.items() for nbr in nbrlist)
        )
    return G


def _undirected_multiedges(G, d, u, seen, multigraph_input):
    for v, keyed in d[u].items():
        if not multigraph_input:
            if v not in seen or u not in d[v]:
                yield u, v, 0, keyed
            continue
        reverse = d[v].get(u, ()) if v in d else ()
        for key, attrs in keyed.items():
            # Compare input keys. has_edge(u, v, None) matches every edge.
            if v in seen and key in reverse:
                continue
            if key is None and type(G) is eg.MultiGraph:
                # Don't allocate a number explicitly requested later in either row.
                key = G.new_edge_key(u, v)
                while key in keyed or key in reverse:
                    key += 1
            yield u, v, key, attrs


def from_dict_of_dicts(d, create_using=None, multigraph_input=False):
    # MultiGraph constructors probe dict subclasses here before general dispatch.
    if multigraph_input and _is_sparse_dict(d):
        from .utils.convert_to_matrix import from_scipy_sparse_matrix

        return from_scipy_sparse_matrix(d, create_using=create_using)
    if isinstance(create_using, eg.Graph) and create_using:
        d = {u: dict(row.items()) for u, row in d.items()}
    G = _conversion_graph(create_using)
    G.add_nodes_from(d)
    if G.is_multigraph() and not G.is_directed():
        seen = set()
        for u in d:
            G.add_edges_from(_undirected_multiedges(G, d, u, seen, multigraph_input))
            seen.add(u)
    elif not multigraph_input:
        G.add_edges_from(
            (u, v, data) for u, nbrs in d.items() for v, data in nbrs.items()
        )
    elif G.is_directed():
        multi = G.is_multigraph()
        G.add_edges_from(
            (u, v, key, data) if multi else (u, v, data)
            for u, nbrs in d.items()
            for v, keyed in nbrs.items()
            for key, data in keyed.items()
        )
    else:
        seen = set()
        for u, nbrs in d.items():
            for v, keyed in nbrs.items():
                if (u, v) not in seen:
                    G.add_edges_from((u, v, data) for _, data in keyed.items())
                    seen.add((v, u))
    return G


def from_edgelist(edgelist, create_using=None):
    """Returns a graph from a list of edges.

    Parameters
    ----------
    edgelist : list or iterator
      Edge tuples

    create_using : EasyGraph graph constructor, optional (default=eg.Graph)
        Graph type to create. If graph instance, then cleared before populated.

    Examples
    --------
    >>> edgelist = [(0, 1)]  # single edge (0,1)
    >>> G = eg.from_edgelist(edgelist)

    or

    >>> G = eg.Graph(edgelist)  # use Graph constructor

    """
    G = _conversion_graph(create_using)
    G.add_edges_from(edgelist)
    return G


def _converted_rows(target, rows, pred, to_nx, multi):
    """Copy a shared edge once, keeping both adjacency iteration orders."""
    if (
        not multi
        and len(rows) >= 1024
        and type(rows) is dict
        and (pred is None or type(pred) is dict)
    ):
        from .classes._native_graphs import _cpp
        from .classes.graph import _CacheAwareEdgeAttrDict

        clone = getattr(_cpp, "_graph_clone_edges", None)
        if clone is not None:
            factory = dict
            if not to_nx:
                from weakref import ref

                bound = getattr(_cpp, "_GraphAttributeFactory", None)
                factory = (
                    bound(_CacheAwareEdgeAttrDict, ref(target))
                    if hasattr(bound, "create")
                    else target._new_edge_attr_dict
                )
            expected = _CacheAwareEdgeAttrDict if to_nx else dict
            copied = clone(rows, pred, expected, factory)
            if copied is not None:
                return copied

    attrs = dict if to_nx else target._new_edge_attr_dict
    adj = {}
    for u, neighbors in rows.items():
        row = {}
        for v, data in neighbors.items():
            if pred is None and v in adj:
                row[v] = adj[v][u]
            elif multi:
                row[v] = {key: attrs(values) for key, values in data.items()}
            else:
                row[v] = attrs(data)
        adj[u] = row
    incoming = None
    if pred is not None:
        incoming = {v: {u: adj[u][v] for u in row} for v, row in pred.items()}
    return adj, incoming


def _convert_networkx(source, nx, *, to_nx, metadata=True):
    directed = source.is_directed()
    multi = source.is_multigraph()
    module = nx if to_nx else eg
    if multi:
        target = module.MultiDiGraph() if directed else module.MultiGraph()
    else:
        target = module.DiGraph() if directed else module.Graph()

    # Standard NetworkX storage exposes both ordered indices. Subclasses
    # and filtered views must be read through their public mappings.
    plain = (
        not to_nx
        and type(source) in (nx.Graph, nx.DiGraph)
        and type(getattr(source, "_adj", None)) is dict
        and (not directed or type(getattr(source, "_pred", None)) is dict)
    )
    rows = source._adj if plain else source.adj
    pred = (source._pred if plain else source.pred) if directed else None
    nodes = source._node if plain else source.nodes
    if metadata and not (
        getattr(source, "_compact_csr", False)
        or getattr(source, "_eggpu_bulk_csr", False)
    ):
        target.graph = deepcopy(source.graph)
        target._node.update((u, dict(values)) for u, values in nodes.items())
    else:
        # Workflow operators consume only node IDs and edge attributes.
        target._node.update((u, {}) for u in nodes)
    adj, incoming = _converted_rows(target, rows, pred, to_nx, multi)
    # Populate only the freshly created graph. Updating the original
    # containers also keeps the DiGraph successor alias and cached views.
    target._adj.update(adj)
    if directed:
        target._pred.update(incoming)
    if not to_nx:
        target._node_index = {u: i for i, u in enumerate(target._node)}
        target._id = len(target._node)
        if not directed and not multi:
            loops = {u: row[u] for u, row in adj.items() if u in row}
            target._raw_selfloop_dict = loops
            target.extra_selfloop = bool(loops)
    return target


def to_networkx(g: "Union[Graph, DiGraph]") -> "Union[nx.Graph, nx.DiGraph]":
    """Convert to a NetworkX graph with the same node and neighbor order.

    Preserve isolated nodes, self-loops, parallel edge keys and attributes.
    Node and edge dictionaries are independent shallow copies. Objects stored
    inside them can still be shared. Graph metadata is deep-copied.
    """
    try:
        import networkx as nx
    except ImportError:
        raise ImportError("NetworkX not found. Please install it.")
    return _convert_networkx(g, nx, to_nx=True)


def from_networkx(g: "Union[nx.Graph, nx.DiGraph]") -> "Union[Graph, DiGraph]":
    """Make an EasyGraph snapshot of a NetworkX graph or filtered view.

    Preserve node order, incoming and outgoing neighbor order, isolates,
    self-loops, parallel edge keys and attributes including weights.
    Node and edge dictionaries are independent shallow copies. Objects stored
    inside them can still be shared. Graph metadata is deep-copied.
    """
    import networkx as nx

    return _convert_networkx(g, nx, to_nx=False)


def to_dgl(g: "Union[Graph, DiGraph]"):
    """Convert an EasyGraph graph to a DGL graph.

    Args:
        g (Union[Graph, DiGraph]): An EasyGraph graph

    Raises:
        ImportError: If DGL is not installed.

    Returns:
        DGLGraph: Converted DGL graph
    """
    try:
        import dgl
    except ImportError:
        raise ImportError("DGL not found. Please install it.")
    g_nx = to_networkx(g)
    g_dgl = dgl.from_networkx(g_nx)
    return g_dgl


def from_dgl(g) -> "Union[Graph, DiGraph]":
    """Convert a DGL graph to an EasyGraph graph.

    Args:
        g (DGLGraph): A DGL graph

    Raises:
        ImportError: If DGL is not installed.

    Returns:
        Union[Graph, DiGraph]: Converted EasyGraph graph
    """
    try:
        import dgl
    except ImportError:
        raise ImportError("DGL not found. Please install it.")
    g_nx = dgl.to_networkx(g)
    g_eg = from_networkx(g_nx)
    return g_eg


def to_pyg(
    G: Any,
    group_node_attrs: Optional[Union[List[str], all]] = None,  # type: ignore
    group_edge_attrs: Optional[Union[List[str], all]] = None,  # type: ignore
) -> "torch_geometric.data.Data":  # type: ignore
    r"""Converts a :obj:`easygraph.Graph` or :obj:`easygraph.DiGraph` to a
    :class:`torch_geometric.data.Data` instance.

    Args:
        G (easygraph.Graph or easygraph.DiGraph): A easygraph graph.
        group_node_attrs (List[str] or all, optional): The node attributes to
            be concatenated and added to :obj:`data.x`. (default: :obj:`None`)
        group_edge_attrs (List[str] or all, optional): The edge attributes to
            be concatenated and added to :obj:`data.edge_attr`.
            (default: :obj:`None`)

    .. note::

        All :attr:`group_node_attrs` and :attr:`group_edge_attrs` values must
        be numeric.

    Examples:

        >>> import torch_geometric as pyg

        >>> pyg_to_networkx = pyg.utils.convert.to_networkx  # type: ignore
        >>> networkx_to_pyg = pyg.utils.convert.from_networkx  # type: ignore
        >>> Data = pyg.data.Data  # type: ignore
        >>> edge_index = torch.tensor([
        ...     [0, 1, 1, 2, 2, 3],
        ...     [1, 0, 2, 1, 3, 2],
        ... ])
        >>> data = Data(edge_index=edge_index, num_nodes=4)
        >>> g = pyg_to_networkx(data)
        >>> # A `Data` object is returned
        >>> to_pyg(g)
        Data(edge_index=[2, 6], num_nodes=4)
    """
    try:
        import torch_geometric as pyg

        networkx_to_pyg = pyg.utils.convert.from_networkx  # type: ignore
    except ImportError:
        raise ImportError("pytorch_geometric not found. Please install it.")

    g_nx = to_networkx(G)
    g_pyg = networkx_to_pyg(g_nx, group_node_attrs, group_edge_attrs)
    return g_pyg


def from_pyg(
    data: "torch_geometric.data.Data",  # type: ignore
    node_attrs: Optional[Iterable[str]] = None,
    edge_attrs: Optional[Iterable[str]] = None,
    graph_attrs: Optional[Iterable[str]] = None,
    to_undirected: Optional[Union[bool, str]] = False,
    remove_self_loops: bool = False,
) -> Any:
    r"""Converts a :class:`torch_geometric.data.Data` instance to a
    :obj:`easygraph.Graph` if :attr:`to_undirected` is set to :obj:`True`, or
    a directed :obj:`easygraph.DiGraph` otherwise.

    Args:
        data (torch_geometric.data.Data): The data object.
        node_attrs (iterable of str, optional): The node attributes to be
            copied. (default: :obj:`None`)
        edge_attrs (iterable of str, optional): The edge attributes to be
            copied. (default: :obj:`None`)
        graph_attrs (iterable of str, optional): The graph attributes to be
            copied. (default: :obj:`None`)
        to_undirected (bool or str, optional): If set to :obj:`True` or
            "upper", will return a :obj:`easygraph.Graph` instead of a
            :obj:`easygraph.DiGraph`. The undirected graph will correspond to
            the upper triangle of the corresponding adjacency matrix.
            Similarly, if set to "lower", the undirected graph will correspond
            to the lower triangle of the adjacency matrix. (default:
            :obj:`False`)
        remove_self_loops (bool, optional): If set to :obj:`True`, will not
            include self loops in the resulting graph. (default: :obj:`False`)

    Examples:

        >>> import torch_geometric as pyg

        >>> Data = pyg.data.Data  # type: ignore
        >>> edge_index = torch.tensor([
        ...     [0, 1, 1, 2, 2, 3],
        ...     [1, 0, 2, 1, 3, 2],
        ... ])
        >>> data = Data(edge_index=edge_index, num_nodes=4)
        >>> from_pyg(data)
        <easygraph.classes.digraph.DiGraph at 0x2713fdb40d0>

    """

    try:
        import torch_geometric as pyg

        pyg_to_networkx = pyg.utils.convert.to_networkx  # type: ignore
    except ImportError:
        raise ImportError("pytorch_geometric not found. Please install it.")
    g_nx = pyg_to_networkx(
        data, node_attrs, edge_attrs, graph_attrs, to_undirected, remove_self_loops
    )
    g_eg = from_networkx(g_nx)
    return g_eg


def dict_to_hypergraph(data, max_order=None, is_dynamic=False):
    """
    A function to read a file in a standardized JSON format.

    Parameters
    ----------
    data: dict
        A dictionary in the hypergraph JSON format
    max_order: int, optional
        Maximum order of edges to add to the hypergraph

    Returns
    -------
    A Hypergraph object
        The loaded hypergraph

    Raises
    ------
    EasyGraphError
        If the JSON is not in a format that can be loaded.

    See Also
    --------
    read_json

    """

    timestamp_lst = list()
    node_data = data["node-data"]
    node_num = len(node_data)
    G = eg.Hypergraph(num_v=node_num)
    try:
        # print(len(data["node-data"]))
        for index, dd in data["node-data"].items():
            id = int(index) - 1
            G.v_property[id] = dd
    except KeyError:
        raise EasyGraphError("Failed to import node attributes.")

    # try:
    # import time
    rows = []
    cols = []
    edge_flag_dict = {}
    e_property_dict = data["edge-data"]
    edge_id = 0
    for index, edge in data["edge-dict"].items():
        # print("id:",id)
        if max_order and len(edge) > max_order + 1:
            continue

        try:
            id = int(index)
        except ValueError as e:
            raise TypeError(
                f"Failed to convert the edge with ID {index} to type int."
            ) from e

        try:
            edge = [int(n) - 1 for n in edge]
            if tuple(edge) not in edge_flag_dict:
                edge_flag_dict[tuple(edge)] = 1
                rows.extend(edge)
                cols.extend(len(edge) * [edge_id])
                edge_id += 1

        except ValueError as e:
            raise TypeError("Failed to convert nodes to type int.") from e

        if is_dynamic:
            G.add_hyperedges(
                e_list=edge,
                e_property=e_property_dict[str(id)],
                group_name=e_property_dict[str(id)]["timestamp"],
            )

            timestamp_lst.append(e_property_dict[str(id)]["timestamp"])
        else:
            G.add_hyperedges(e_list=edge, e_property=e_property_dict[str(id)])
    G._rows = rows
    G._cols = cols
    return G, timestamp_lst
