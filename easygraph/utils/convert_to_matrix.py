import itertools
import sys

import easygraph as eg

from easygraph._state_tracking import observed
from easygraph.convert import _conversion_graph
from easygraph.convert import _conversion_target


__all__ = [
    "to_numpy_matrix",
    "from_numpy_array",
    "to_numpy_array",
    "from_pandas_adjacency",
    "from_pandas_edgelist",
    "from_scipy_sparse_matrix",
    "to_scipy_sparse_matrix",
    "to_scipy_sparse_array",
]


def _matrix_index(G, nodelist):
    if nodelist is None:
        return {node: i for i, node in enumerate(G)}
    index = {}
    for i, node in enumerate(nodelist):
        if node not in G:
            raise eg.EasyGraphError(f"Node {node} in nodelist is not in G")
        if node in index:
            raise eg.EasyGraphError("nodelist contains duplicates.")
        index[node] = i
    return index


def _matrix_entries(G, index, weight, multigraph_weight=sum):
    # Adjacency rows already contain both directions and each loop just once.
    rows = G.adj
    multi = G.is_multigraph()
    if multi:
        from easygraph.classes.graph import _degree_weight

    for u, i in index.items():
        for v, data in rows[u].items():
            j = index.get(v)
            if j is None:
                continue
            if multi:
                value = multigraph_weight(
                    [_degree_weight(attrs, weight) for attrs in data.values()]
                )
            else:
                value = 1 if weight is None else data.get(weight, 1)
            yield i, j, value


def to_scipy_sparse_array(G, nodelist=None, dtype=None, weight="weight", format="csr"):
    """Returns the graph adjacency matrix as a SciPy sparse array.

    Parameters
    ----------
    G : graph
        The EasyGraph graph used to construct the sparse matrix.

    nodelist : list, optional
       The rows and columns are ordered according to the nodes in `nodelist`.
       If `nodelist` is None, then the ordering is produced by G.nodes().

    dtype : NumPy data-type, optional
        A valid NumPy dtype used to initialize the array. If None, then the
        NumPy default is used.

    weight : string or None   optional (default='weight')
        The edge attribute that holds the numerical value used for
        the edge weight.  If None then all edge weights are 1.

    format : str in {'bsr', 'csr', 'csc', 'coo', 'lil', 'dia', 'dok'}
        The type of the matrix to be returned (default 'csr').  For
        some algorithms different implementations of sparse matrices
        can perform better.  See [1]_ for details.

    Returns
    -------
    A : SciPy sparse array
       Graph adjacency matrix.

    Notes
    -----
    For directed graphs, matrix entry i,j corresponds to an edge from i to j.

    The matrix entries are populated using the edge attribute held in
    parameter weight. When an edge does not have that attribute, the
    value of the entry is 1.

    For multiple edges the matrix values are the sums of the edge weights.

    When `nodelist` does not contain every node in `G`, the adjacency matrix
    is built from the subgraph of `G` that is induced by the nodes in
    `nodelist`.

    The convention used for self-loop edges in graphs is to assign the
    diagonal matrix entry value to the weight attribute of the edge
    (or the number 1 if the edge has no weight attribute).  If the
    alternate convention of doubling the edge weight is desired the
    resulting Scipy sparse matrix can be modified as follows:

    >>> G = eg.Graph([(1, 1)])
    >>> A = eg.to_scipy_sparse_array(G)
    >>> print(A.todense())
    [[1]]
    >>> A.setdiag(A.diagonal() * 2)
    >>> print(A.toarray())
    [[2]]

    Examples
    --------
    >>> S = eg.to_scipy_sparse_array(G, nodelist=[0, 1, 2])
    >>> print(S.toarray())
    [[0 2 0]
     [1 0 0]
     [0 0 4]]

    References
    ----------
    .. [1] Scipy Dev. References, "Sparse Matrices",
       https://docs.scipy.org/doc/scipy/reference/sparse.html
    """
    import scipy as sp
    import scipy.sparse  # call as sp.sparse

    if len(G) == 0:
        raise eg.EasyGraphError("Graph has no nodes or edges")

    index = _matrix_index(G, nodelist)
    nlen = len(index)
    if not nlen:
        raise eg.EasyGraphError("nodelist has no nodes")
    row, col, data = [], [], []
    for i, j, value in _matrix_entries(G, index, weight):
        row.append(i)
        col.append(j)
        data.append(value)
    A = sp.sparse.coo_array((data, (row, col)), shape=(nlen, nlen), dtype=dtype)
    try:
        return A.asformat(format)
    except ValueError as err:
        raise eg.EasyGraphError(f"Unknown sparse matrix format: {format}") from err


def to_scipy_sparse_matrix(G, nodelist=None, dtype=None, weight="weight", format="csr"):
    """Returns the graph adjacency matrix as a SciPy sparse matrix.

    Parameters
    ----------
    G : graph
        The EasyGraph graph used to construct the sparse matrix.

    nodelist : list, optional
       The rows and columns are ordered according to the nodes in `nodelist`.
       If `nodelist` is None, then the ordering is produced by G.nodes().

    dtype : NumPy data-type, optional
        A valid NumPy dtype used to initialize the array. If None, then the
        NumPy default is used.

    weight : string or None   optional (default='weight')
        The edge attribute that holds the numerical value used for
        the edge weight.  If None then all edge weights are 1.

    format : str in {'bsr', 'csr', 'csc', 'coo', 'lil', 'dia', 'dok'}
        The type of the matrix to be returned (default 'csr').  For
        some algorithms different implementations of sparse matrices
        can perform better.  See [1]_ for details.

    Returns
    -------
    A : SciPy sparse matrix
       Graph adjacency matrix.

    Notes
    -----
    For directed graphs, matrix entry i,j corresponds to an edge from i to j.

    The matrix entries are populated using the edge attribute held in
    parameter weight. When an edge does not have that attribute, the
    value of the entry is 1.

    For multiple edges the matrix values are the sums of the edge weights.

    When `nodelist` does not contain every node in `G`, the adjacency matrix
    is built from the subgraph of `G` that is induced by the nodes in
    `nodelist`.

    The convention used for self-loop edges in graphs is to assign the
    diagonal matrix entry value to the weight attribute of the edge
    (or the number 1 if the edge has no weight attribute).  If the
    alternate convention of doubling the edge weight is desired the
    resulting Scipy sparse matrix can be modified as follows:

    >>> G = eg.Graph([(1, 1)])
    >>> A = eg.to_scipy_sparse_matrix(G)
    >>> print(A.todense())
    [[1]]
    >>> A.setdiag(A.diagonal() * 2)
    >>> print(A.todense())
    [[2]]

    Examples
    --------

    >>> G.add_edge(1, 0)
    0
    >>> G.add_edge(2, 2, weight=3)
    0
    >>> G.add_edge(2, 2)
    1
    >>> S = eg.to_scipy_sparse_matrix(G, nodelist=[0, 1, 2])
    >>> print(S.todense())
    [[0 2 0]
     [1 0 0]
     [0 0 4]]

    References
    ----------
    .. [1] Scipy Dev. References, "Sparse Matrices",
       https://docs.scipy.org/doc/scipy/reference/sparse.html
    """
    import scipy as sp
    import scipy.sparse

    A = to_scipy_sparse_array(
        G, nodelist=nodelist, dtype=dtype, weight=weight, format=format
    )
    return sp.sparse.csr_matrix(A).asformat(format)


def to_numpy_matrix(G, edge_sign=1.0, not_edge_sign=0.0):
    """
    Returns the graph adjacency matrix as a NumPy matrix.

    Parameters
    ----------
    edge_sign : float
        Sign for the position of matrix where there is an edge

    not_edge_sign : float
        Sign for the position of matrix where there is no edge

    """
    import numpy as np

    index_of_node = dict(zip(G.nodes, range(len(G))))
    N = len(G)
    M = np.full((N, N), not_edge_sign)

    for u, udict in G.adj.items():
        for v, data in udict.items():
            M[index_of_node[u], index_of_node[v]] = edge_sign

    M = np.asmatrix(M)
    return M


def from_numpy_array(A, parallel_edges=False, create_using=None, edge_attribute="weight"):
    """Returns a graph from a 2D NumPy array.

    The 2D NumPy array is interpreted as an adjacency matrix for the graph.

    Parameters
    ----------
    A : a 2D numpy.ndarray
        An adjacency matrix representation of a graph

    parallel_edges : Boolean
        If this is True, `create_using` is a multigraph, and `A` is an
        integer array, then entry *(i, j)* in the array is interpreted as the
        number of parallel edges joining vertices *i* and *j* in the graph.
        If it is False, then the entries in the array are interpreted as
        the weight of a single edge joining the vertices.

    create_using : EasyGraph graph constructor, optional (default=eg.Graph)
       Graph type to create. If graph instance, then cleared before populated.

    edge_attribute : string, optional (default='weight')
       Attribute for scalar entries. Compound fields keep their names and
       integer parallel-edge counts produce unit weights.

    Notes
    -----
    For directed graphs, explicitly mention create_using=eg.DiGraph,
    and entry i,j of A corresponds to an edge from i to j.

    If `create_using` is :class:`easygraph.MultiGraph` or
    :class:`easygraph.MultiDiGraph`, `parallel_edges` is True, and the
    entries of `A` are of type :class:`int`, then this function returns a
    multigraph (of the same type as `create_using`) with parallel edges.

    If `create_using` indicates an undirected multigraph, then only the edges
    indicated by the upper triangle of the array `A` will be added to the
    graph.

    If the NumPy array has a single data type for each array entry it
    will be converted to an appropriate Python data type.

    If the NumPy array has a user-specified compound data type the names
    of the data fields will be used as attribute keys in the resulting
    EasyGraph graph.

    See Also
    --------
    to_numpy_array

    Examples
    --------
    Simple integer weights on edges:

    >>> import numpy as np
    >>> A = np.array([[1, 1], [2, 1]])
    >>> G = eg.from_numpy_array(A)
    >>> G.edges(data=True)
    EdgeDataView([(0, 0, {'weight': 1}), (0, 1, {'weight': 2}), (1, 1, {'weight': 1})])

    If `create_using` indicates a multigraph and the array has only integer
    entries and `parallel_edges` is False, then the entries will be treated
    as weights for edges joining the nodes (without creating parallel edges):

    >>> A = np.array([[1, 1], [1, 2]])
    >>> G = eg.from_numpy_array(A, create_using=eg.MultiGraph)
    >>> G[1][1]
    AtlasView({0: {'weight': 2}})

    If `create_using` indicates a multigraph and the array has only integer
    entries and `parallel_edges` is True, then the entries will be treated
    as the number of parallel edges joining those two vertices:

    >>> A = np.array([[1, 1], [1, 2]])
    >>> temp = eg.MultiGraph()
    >>> G = eg.from_numpy_array(A, parallel_edges=True, create_using=temp)
    >>> G[1][1]
    AtlasView({0: {'weight': 1}, 1: {'weight': 1}})

    User defined compound data type on edges:

    >>> dt = [("weight", float), ("cost", int)]
    >>> A = np.array([[(1.0, 2)]], dtype=dt)
    >>> G = eg.from_numpy_array(A)
    >>> G.edges()
    EdgeView([(0, 0)])
    >>> G[0][0]["cost"]
    2
    >>> G[0][0]["weight"]
    1.0

    """
    return _graph_from_array(
        A, parallel_edges, create_using, edge_attribute=edge_attribute
    )


def _graph_from_array(
    A, parallel_edges, create_using, labels=None, edge_attribute="weight"
):
    kind_to_python_type = {
        "f": float,
        "i": int,
        "u": int,
        "b": bool,
        "c": complex,
        "S": str,
        "U": str,
    }
    if A.ndim != 2:
        raise eg.EasyGraphError(f"Input array must be 2D, not {A.ndim}")
    n, m = A.shape
    if n != m:
        raise eg.EasyGraphError(f"Adjacency matrix not square: {A.shape}")
    dt = A.dtype
    python_type = kind_to_python_type.get(dt.kind)
    fields = None
    if dt.kind == "V" and dt.names is not None:
        # Field offsets and the iteration order of a record can differ.
        fields = {}
        for name in sorted(dt.names, key=lambda name: dt.fields[name][1]):
            cast = kind_to_python_type.get(dt[name].kind)
            if cast is None:
                raise TypeError(f"Unsupported numpy field {name!r}: {dt[name]}")
            fields[name] = cast
    elif python_type is None:
        raise TypeError(f"Unknown numpy data type: {dt}")

    # Make sure we get even the isolated nodes of the graph.
    G = _conversion_graph(create_using)
    G.add_nodes_from(range(n) if labels is None else labels)
    edges = ((int(u), int(v)) for u, v in zip(*A.nonzero()))
    # Filter on positions before expanding counts or substituting labels.
    if G.is_multigraph() and not G.is_directed():
        edges = ((u, v) for u, v in edges if u <= v)
    if fields is not None:
        triples = (
            (u, v, {name: cast(A[u, v][name]) for name, cast in fields.items()})
            for u, v in edges
        )
    elif python_type is int and G.is_multigraph() and parallel_edges:
        triples = (
            (u, v, {"weight": 1}) for u, v in edges for _ in range(A[u, v])
        )
    else:
        triples = ((u, v, {edge_attribute: python_type(A[u, v])}) for u, v in edges)
    if labels is not None:
        triples = ((labels[u], labels[v], d) for u, v, d in triples)
    G.add_edges_from(triples)
    return G


def to_numpy_array(
    G,
    nodelist=None,
    dtype=None,
    order=None,
    multigraph_weight=sum,
    weight="weight",
    nonedge=0.0,
):
    """Returns the graph adjacency matrix as a NumPy array.

    Parameters
    ----------
    G : graph
        The EasyGraph graph used to construct the NumPy array.

    nodelist : list, optional
        The rows and columns are ordered according to the nodes in `nodelist`.
        If `nodelist` is None, then the ordering is produced by G.nodes().

    dtype : NumPy data type, optional
        A valid single NumPy data type used to initialize the array.
        This must be a simple type such as int or numpy.float64 and
        not a compound data type (see to_numpy_recarray)
        If None, then the NumPy default is used.

    order : {'C', 'F'}, optional
        Whether to store multidimensional data in C- or Fortran-contiguous
        (row- or column-wise) order in memory. If None, then the NumPy default
        is used.

    multigraph_weight : {sum, min, max}, optional
        An operator that determines how weights in multigraphs are handled.
        The default is to sum the weights of the multiple edges.

    weight : string or None optional (default = 'weight')
        The edge attribute that holds the numerical value used for
        the edge weight. If an edge does not have that attribute, then the
        value 1 is used instead.

    nonedge : float (default = 0.0)
        The array values corresponding to nonedges are typically set to zero.
        However, this could be undesirable if there are array values
        corresponding to actual edges that also have the value zero. If so,
        one might prefer nonedges to have some other value, such as nan.

    Returns
    -------
    A : NumPy ndarray
        Graph adjacency matrix

    See Also
    --------
    from_numpy_array

    Notes
    -----
    For directed graphs, entry i,j corresponds to an edge from i to j.

    Entries in the adjacency matrix are assigned to the weight edge attribute.
    When an edge does not have a weight attribute, the value of the entry is
    set to the number 1.  For multiple (parallel) edges, the values of the
    entries are determined by the `multigraph_weight` parameter. The default is
    to sum the weight attributes for each of the parallel edges.

    When `nodelist` does not contain every node in `G`, the adjacency matrix is
    built from the subgraph of `G` that is induced by the nodes in `nodelist`.

    The convention used for self-loop edges in graphs is to assign the
    diagonal array entry value to the weight attribute of the edge
    (or the number 1 if the edge has no weight attribute). If the
    alternate convention of doubling the edge weight is desired the
    resulting NumPy array can be modified as follows:

    >>> import numpy as np
    >>> G = eg.Graph([(1, 1)])
    >>> A = eg.to_numpy_array(G)
    >>> A
    array([[1.]])
    >>> A[np.diag_indices_from(A)] *= 2
    >>> A
    array([[2.]])

    Examples
    --------
    >>> G = eg.MultiDiGraph()
    >>> G.add_edge(0, 1, weight=2)
    0
    >>> G.add_edge(1, 0)
    0
    >>> G.add_edge(2, 2, weight=3)
    0
    >>> G.add_edge(2, 2)
    1
    >>> eg.to_numpy_array(G, nodelist=[0, 1, 2])
    array([[0., 2., 0.],
           [1., 0., 0.],
           [0., 0., 4.]])

    """
    import numpy as np

    index = _matrix_index(G, nodelist)
    nlen = len(index)
    if G.is_multigraph():

        def sum_weights(weights):
            # Don't narrow the Python integers from _degree_weight back to int64.
            if all(isinstance(w, int) for w in weights):
                return sum(weights)
            return np.nansum(weights)

        operators = {sum: sum_weights, min: np.nanmin, max: np.nanmax}
        try:
            multigraph_weight = operators[multigraph_weight]
        except (KeyError, TypeError) as err:
            raise ValueError("multigraph_weight must be sum, min, or max") from err

    # Reduce parallel edges before writing, so a nonedge needs no sentinel.
    A = np.full(
        (nlen, nlen), nonedge, dtype=float if dtype is None else dtype, order=order
    )
    for i, j, value in _matrix_entries(G, index, weight, multigraph_weight):
        # A NaN weight historically leaves the dense nonedge value in place.
        if value == value:
            A[i, j] = value
    return A


def from_pandas_adjacency(df, create_using=None):
    r"""Returns a graph from Pandas DataFrame.

    The Pandas DataFrame is interpreted as an adjacency matrix for the graph.

    Parameters
    ----------
    df : Pandas DataFrame
      An adjacency matrix representation of a graph

    create_using : EasyGraph graph constructor, optional (default=eg.Graph)
       Graph type to create. If graph instance, then cleared before populated.

    Notes
    -----
    For directed graphs, explicitly mention create_using=eg.DiGraph,
    and entry i,j of df corresponds to an edge from i to j.

    If `df` has a single data type for each entry it will be converted to an
    appropriate Python data type.

    If `df` has a user-specified compound data type the names
    of the data fields will be used as attribute keys in the resulting
    EasyGraph graph.

    See Also
    --------
    to_pandas_adjacency

    Examples
    --------
    Simple integer weights on edges:

    >>> import pandas as pd
    >>> pd.options.display.max_columns = 20
    >>> df = pd.DataFrame([[1, 1], [2, 1]])
    >>> df
       0  1
    0  1  1
    1  2  1
    >>> G = eg.from_pandas_adjacency(df)
    >>> G.name = "Graph from pandas adjacency matrix"
    """

    try:
        df = df[df.index]
    except Exception as err:
        missing = list(set(df.index).difference(set(df.columns)))
        msg = f"{missing} not in columns"
        raise eg.EasyGraphError("Columns must match Indices.", msg) from err

    # Populate the supplied graph directly. Relabeling a second graph
    # leaves the original with temporary integer labels in Graph(frame).
    return _graph_from_array(df.values, False, create_using, tuple(df.columns))


def _edge_batches(records):
    # Let the graph builder publish one edit per block with bounded scratch.
    while True:
        block = tuple(itertools.islice(records, 4096))
        if not block:
            return
        yield block


def _read_table_rows(g, frame, records, weight=()):
    def add(rows):
        if weight:
            g.add_weighted_edges_from(rows, weight=weight[0])
        else:
            g.add_edges_from(rows)

    if (
        type(frame) is not getattr(sys.modules.get("pandas"), "DataFrame", None)
        or observed(g)
    ):
        add(records)
        return
    for block in _edge_batches(records):
        add(block)


def from_pandas_edgelist(
    df,
    source="source",
    target="target",
    edge_attr=None,
    create_using=None,
    edge_key=None,
):
    """Returns a graph from Pandas DataFrame containing an edge list.

    The Pandas DataFrame should contain at least two columns of node names and
    zero or more columns of edge attributes. Each row will be processed as one
    edge instance.

    Note: This function iterates over DataFrame.values, which is not
    guaranteed to retain the data type across columns in the row. This is only
    a problem if your row is entirely numeric and a mix of ints and floats. In
    that case, all values will be returned as floats. See the
    DataFrame.iterrows documentation for an example.

    Parameters
    ----------
    df : Pandas DataFrame
        An edge list representation of a graph

    source : str or int
        A valid column name (string or integer) for the source nodes (for the
        directed case).

    target : str or int
        A valid column name (string or integer) for the target nodes (for the
        directed case).

    edge_attr : str or int, iterable, True, or None
        A valid column name (str or int) or iterable of column names that are
        used to retrieve items and add them to the graph as edge attributes.
        If `True`, all of the remaining columns will be added.
        If `None`, no edge attributes are added to the graph.

    create_using : EasyGraph graph constructor, optional (default=eg.Graph)
        Graph type to create. If graph instance, then cleared before populated.

    edge_key : str or None, optional (default=None)
        A valid column name for the edge keys (for a MultiGraph). The values in
        this column are used for the edge keys when adding edges if create_using
        is a multigraph.

    See Also
    --------
    to_pandas_edgelist

    Examples
    --------
    Simple integer weights on edges:

    >>> import pandas as pd
    >>> pd.options.display.max_columns = 20
    >>> import numpy as np
    >>> rng = np.random.RandomState(seed=5)
    >>> ints = rng.randint(1, 11, size=(3, 2))
    >>> a = ["A", "B", "C"]
    >>> b = ["D", "A", "E"]
    >>> df = pd.DataFrame(ints, columns=["weight", "cost"])
    >>> df[0] = a
    >>> df["b"] = b
    >>> df[["weight", "cost", 0, "b"]]
       weight  cost  0  b
    0       4     7  A  D
    1       7     1  B  A
    2      10     9  C  E
    >>> G = eg.from_pandas_edgelist(df, 0, "b", ["weight", "cost"])
    >>> G["E"]["C"]["weight"]
    10
    >>> G["E"]["C"]["cost"]
    9
    >>> edges = pd.DataFrame(
    ...     {
    ...         "source": [0, 1, 2],
    ...         "target": [2, 2, 3],
    ...         "weight": [3, 4, 5],
    ...         "color": ["red", "blue", "blue"],
    ...     }
    ... )
    >>> G = eg.from_pandas_edgelist(edges, edge_attr=True)
    >>> G[0][2]["color"]
    'red'

    Build multigraph with custom keys:

    >>> edges = pd.DataFrame(
    ...     {
    ...         "source": [0, 1, 2, 0],
    ...         "target": [2, 2, 3, 2],
    ...         "my_edge_key": ["A", "B", "C", "D"],
    ...         "weight": [3, 4, 5, 6],
    ...         "color": ["red", "blue", "blue", "blue"],
    ...     }
    ... )
    >>> G = eg.from_pandas_edgelist(
    ...     edges,
    ...     edge_key="my_edge_key",
    ...     edge_attr=["weight", "color"],
    ...     create_using=eg.MultiGraph(),
    ... )
    >>> G[0][2]
    AtlasView({'A': {'weight': 3, 'color': 'red'}, 'D': {'weight': 6, 'color': 'blue'}})


    """
    # Resolve all columns before clearing a supplied graph.
    sources, targets = df[source], df[target]
    if edge_attr is None:
        attr_col_headings = []
    elif edge_attr is True:
        attr_col_headings = [c for c in df.columns if c not in (source, target)]
    elif isinstance(edge_attr, (list, tuple)):
        attr_col_headings = edge_attr
    else:
        attr_col_headings = [edge_attr]
    if edge_attr is not None and not attr_col_headings:
        raise eg.EasyGraphError(
            "Invalid edge_attr argument: No columns found with name:"
            f" {attr_col_headings}"
        )

    try:
        columns = [df[col] for col in attr_col_headings]
    except (KeyError, TypeError) as err:
        msg = f"Invalid edge_attr argument: {edge_attr}"
        raise eg.EasyGraphError(msg) from err

    g = _conversion_target(create_using)
    if edge_key is not None and g.is_multigraph():
        try:
            keys = df[edge_key]
        except (KeyError, TypeError) as err:
            raise eg.EasyGraphError(f"Invalid edge_key argument: {edge_key}") from err
    if g is create_using:
        _conversion_graph(g)

    plain = type(g) in (eg.Graph, eg.DiGraph) and g.edge_attr_dict_factory is dict
    if edge_attr is None:
        if edge_key is not None and g.is_multigraph():
            for u, v, key in zip(sources, targets, keys):
                g.add_edge(u, v, key=key)
        elif plain:
            _read_table_rows(g, df, zip(sources, targets))
        else:
            g.add_edges_from(zip(sources, targets))
        return g

    if plain:
        # Iterate each Series separately to preserve mixed dtypes. A
        # DataFrame-wide conversion can round large integer node IDs.
        if len(columns) == 1:
            _read_table_rows(
                g, df, zip(sources, targets, columns[0]), (attr_col_headings[0],)
            )
        else:
            fields = itertools.repeat(tuple(attr_col_headings))
            attrs = map(dict, map(zip, fields, zip(*columns)))
            _read_table_rows(g, df, zip(sources, targets, attrs))
        return g

    attribute_data = zip(*columns)
    if g.is_multigraph():
        if edge_key is not None:
            attribute_data = zip(attribute_data, keys)

        for s, t, attrs in zip(sources, targets, attribute_data):
            if edge_key is not None:
                attrs, multigraph_edge_key = attrs
                key = g.add_edge(s, t, key=multigraph_edge_key)
            else:
                key = g.add_edge(s, t)

            g[s][t][key].update(zip(attr_col_headings, attrs))
    else:
        for s, t, attrs in zip(sources, targets, attribute_data):
            g.add_edge(s, t)
            g[s][t].update(zip(attr_col_headings, attrs))

    return g


def from_scipy_sparse_matrix(
    A, parallel_edges=False, create_using=None, edge_attribute="weight"
):
    """Creates a new graph from an adjacency matrix given as a SciPy sparse
    matrix.

    Parameters
    ----------
    A: scipy sparse matrix
      An adjacency matrix representation of a graph

    parallel_edges : Boolean
      If this is True, `create_using` is a multigraph, and `A` is an
      integer matrix, then entry *(i, j)* in the matrix is interpreted as the
      number of parallel edges joining vertices *i* and *j* in the graph.
      If it is False, then the entries in the matrix are interpreted as
      the weight of a single edge joining the vertices.

    create_using : EasyGraph graph constructor, optional (default=eg.Graph)
       Graph type to create. If graph instance, then cleared before populated.

    edge_attribute: string
       Name of edge attribute to store matrix numeric value. The data will
       have the same type as the matrix entry (int, float, (real,imag)).

    Notes
    -----
    For directed graphs, explicitly mention create_using=eg.DiGraph,
    and entry i,j of A corresponds to an edge from i to j.

    If `create_using` is :class:`easygraph.MultiGraph` or
    :class:`easygraph.MultiDiGraph`, `parallel_edges` is True, and the
    entries of `A` are of type :class:`int`, then this function returns a
    multigraph (constructed from `create_using`) with parallel edges.
    In this case, `edge_attribute` will be ignored.

    If `create_using` indicates an undirected multigraph, then only the edges
    indicated by the upper triangle of the matrix `A` will be added to the
    graph.

    Examples
    --------
    >>> import scipy as sp
    >>> import scipy.sparse  # call as sp.sparse
    >>> A = sp.sparse.eye(2, 2, 1)
    >>> G = eg.from_scipy_sparse_matrix(A)

    If `create_using` indicates a multigraph and the matrix has only integer
    entries and `parallel_edges` is Falnxse, then the entries will be treated
    as weights for edges joining the nodes (without creating parallel edges):

    >>> A = sp.sparse.csr_matrix([[1, 1], [1, 2]])
    >>> G = eg.from_scipy_sparse_matrix(A, create_using=eg.MultiGraph)
    >>> G[1][1]
    AtlasView({0: {'weight': 2}})

    If `create_using` indicates a multigraph and the matrix has only integer
    entries and `parallel_edges` is True, then the entries will be treated
    as the number of parallel edges joining those two vertices:

    >>> A = sp.sparse.csr_matrix([[1, 1], [1, 2]])
    >>> G = eg.from_scipy_sparse_matrix(
    ...     A, parallel_edges=True, create_using=eg.MultiGraph
    ... )
    >>> G[1][1]
    AtlasView({0: {'weight': 1}, 1: {'weight': 1}})

    """

    return from_scipy_sparse_array(
        A,
        parallel_edges=parallel_edges,
        create_using=create_using,
        edge_attribute=edge_attribute,
    )


def from_scipy_sparse_array(
    A, parallel_edges=False, create_using=None, edge_attribute="weight"
):
    if len(A.shape) != 2 or A.shape[0] != A.shape[1]:
        raise eg.EasyGraphError(f"Adjacency matrix not square: {A.shape}")
    G = _conversion_graph(create_using)
    # Make sure we get even the isolated nodes of the graph.
    G.add_nodes_from(range(A.shape[0]))
    triples = _generate_weighted_edges(A, sum_duplicates=not G.is_multigraph())
    if G.is_multigraph():
        if not G.is_directed():
            triples = ((u, v, w) for u, v, w in triples if u <= v)
        if parallel_edges and A.dtype.kind in ("i", "u"):
            triples = ((u, v, 1) for u, v, count in triples for _ in range(count))
            edge_attribute = "weight"
    if (
        A.format == "csr"
        and _standard_sparse(A)
        and type(G) in (eg.Graph, eg.DiGraph)
        and G.edge_attr_dict_factory is dict
        and G.node_attr_dict_factory is dict
        and G.adjlist_inner_dict_factory is dict
        and not observed(G)
    ):
        for block in _edge_batches(triples):
            G.add_weighted_edges_from(block, weight=edge_attribute)
    else:
        G.add_edges_from((u, v, {edge_attribute: w}) for u, v, w in triples)
    return G


def _standard_sparse(A):
    """Only SciPy's own storage can be read ahead of graph insertion."""
    sparse = sys.modules.get("scipy.sparse")
    return type(A) in (
        getattr(sparse, f"{A.format}_matrix", None),
        getattr(sparse, f"{A.format}_array", None),
    ) and type(A.data) is getattr(sys.modules.get("numpy"), "ndarray", None)


def _sum_coordinates(triples, format, *, stream):
    """Keep first-seen coordinate order and publish running sums for streams."""
    from operator import itemgetter

    if stream:
        from operator import add
    else:
        from numpy import add

    if format in ("csr", "csc"):
        # Compressed storage only needs a copy of one row or column.
        position = itemgetter(0 if format == "csr" else 1)
        groups = (group for _, group in itertools.groupby(triples, position))
    else:
        groups = (triples,)
    for group in groups:
        values = {}
        for u, v, w in group:
            point = (u, v)
            if point in values:
                w = add(values[point], w)
            values[point] = w
            if stream:
                yield u, v, w
        if not stream:
            for (u, v), w in values.items():
                yield u, v, w


def _generate_weighted_edges(A, *, sum_duplicates=False):
    """Returns an iterable over (u, v, w) triples, where u and v are adjacent
    vertices and w is the weight of the edge joining u and v.

    `A` is a SciPy sparse matrix (in any format).

    """
    if A.format == "csr":
        triples = _csr_gen_triples(A)
    elif A.format == "csc":
        triples = _csc_gen_triples(A)
    elif A.format == "dok":
        return _dok_gen_triples(A)
    else:
        A = A.tocoo()
        triples = _coo_gen_triples(A)
    if sum_duplicates and not getattr(A, "has_canonical_format", True):
        return _sum_coordinates(triples, A.format, stream=not _standard_sparse(A))
    return triples


def _csr_gen_triples(A):
    """Converts a SciPy sparse matrix in **Compressed Sparse Row** format to
    an iterable of weighted edge triples.

    """
    nrows = A.shape[0]
    data, indices, indptr = A.data, A.indices, A.indptr
    for i in range(nrows):
        for j in range(indptr[i], indptr[i + 1]):
            yield i, indices[j], data[j]


def _csc_gen_triples(A):
    """Converts a SciPy sparse matrix in **Compressed Sparse Column** format to
    an iterable of weighted edge triples.

    """
    ncols = A.shape[1]
    data, indices, indptr = A.data, A.indices, A.indptr
    for i in range(ncols):
        for j in range(indptr[i], indptr[i + 1]):
            yield indices[j], i, data[j]


def _coo_gen_triples(A):
    """Converts a SciPy sparse matrix in **Coordinate** format to an iterable
    of weighted edge triples.

    """
    row, col, data = A.row, A.col, A.data
    return zip(row, col, data)


def _dok_gen_triples(A):
    """Converts a SciPy sparse matrix in **Dictionary of Keys** format to an
    iterable of weighted edge triples.

    """
    for (r, c), v in A.items():
        yield r, c, v
