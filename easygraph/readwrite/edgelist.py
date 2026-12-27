import bz2
import gzip
import io

from itertools import islice
from itertools import repeat

import easygraph as eg

from easygraph.convert import _conversion_graph
from easygraph.utils import open_file


__all__ = [
    "parse_edgelist",
    "generate_edgelist",
    "write_edgelist",
    "read_edgelist",
    "read_weighted_edgelist",
    "write_weighted_edgelist",
]


_LABEL_LIMIT = 1 << 16
# Only batch known sources. Arbitrary iterators can change factories in next().
_BATCH_INPUTS = (
    list,
    tuple,
    type(iter([])),
    type(iter(())),
    type(reversed([])),
    repeat,
    io.StringIO,
    io.TextIOWrapper,
)
_BINARY_INPUTS = (
    io.BytesIO,
    io.BufferedReader,
    io.BufferedRandom,
    io.FileIO,
    gzip.GzipFile,
    bz2.BZ2File,
)


class _Labels(dict):
    """Share the first labels within one read, even after reaching capacity."""

    def __missing__(self, label):
        if len(self) < _LABEL_LIMIT:
            self[label] = label
        return label


def _bulk_lines(lines, flush, comments, delimiter, integers, data, field, names):
    # Small inputs need no native import. Never read past a failed conversion.
    # A single iterator wrapper keeps fallback from calling iter(lines) again.
    reader = islice(lines, None)
    for _ in range(1024):
        try:
            item = next(reader)
        except StopIteration:
            return
        yield item
    from easygraph.classes._native_graphs import _cpp

    read = getattr(_cpp, "_graph_read_block", None)
    args = (reader, comments, delimiter, integers, field is not None, data is False)
    legacy = read is None
    if not legacy:
        args += (names, data, field, _LABEL_LIMIT)
    elif type(data) is not list:
        # Older extensions cannot observe changes to a mutable decoder.
        read = getattr(_cpp, "_graph_read_lines", None)
    if read is not None:
        flush()
        while True:
            records, pending = read(*args)
            if records:
                if legacy and not integers:
                    if field:
                        records = [(names[u], names[v], w) for u, v, w in records]
                    else:
                        records = [(names[u], names[v]) for u, v in records]
                flush(records)
            if pending is None:
                return
            if pending:
                yield pending[0]
                break
    yield from reader


def parse_edgelist(
    lines, comments="#", delimiter=None, create_using=None, nodetype=None, data=True
):
    """Parse lines of an edge list representation of a graph.

    Parameters
    ----------
    lines : list or iterator of strings
        Input data in edgelist format
    comments : string, optional
       Marker for comment lines. Default is `'#'`. To specify that no character
       should be treated as a comment, use ``comments=None``.
    delimiter : string, optional
       Separator for node labels. Default is `None`, meaning any whitespace.
    create_using : EasyGraph graph constructor, optional (default=eg.Graph)
       Graph type to create. If graph instance, then cleared before populated.
    nodetype : Python type, optional
       Convert nodes to this type. Default is `None`, meaning no conversion is
       performed.
    data : bool or list of (label,type) tuples
       If `False` generate no edge data or if `True` use a dictionary
       representation of edge data or a list tuples specifying dictionary
       key names and types for edge data.

    Returns
    -------
    G: EasyGraph Graph
        The graph corresponding to lines

    Examples
    --------
    Edgelist with no data:

    >>> lines = ["1 2", "2 3", "3 4"]
    >>> G = eg.parse_edgelist(lines, nodetype=int)
    >>> list(G)
    [1, 2, 3, 4]
    >>> list(G.edges)
    [(1, 2), (2, 3), (3, 4)]

    Edgelist with data in Python dictionary representation:

    >>> lines = ["1 2 {'weight': 3}", "2 3 {'weight': 27}", "3 4 {'weight': 3.0}"]
    >>> G = eg.parse_edgelist(lines, nodetype=int)
    >>> list(G)
    [1, 2, 3, 4]
    >>> list(G.edges)
    [(1, 2, {'weight': 3}), (2, 3, {'weight': 27}), (3, 4, {'weight': 3.0})]

    Edgelist with data in a list:

    >>> lines = ["1 2 3", "2 3 27", "3 4 3.0"]
    >>> G = eg.parse_edgelist(lines, nodetype=int, data=(("weight", float),))
    >>> list(G)
    [1, 2, 3, 4]
    >>> list(G.edges)
    [(1, 2, {'weight': 3.0}), (2, 3, {'weight': 27.0}), (3, 4, {'weight': 3.0})]

    See Also
    --------
    read_weighted_edgelist
    """
    return _parse_edgelist(
        lines,
        comments,
        delimiter,
        create_using,
        nodetype,
        data,
        buffered=type(lines) in _BATCH_INPUTS,
    )


def _parse_edgelist(
    lines, comments, delimiter, create_using, nodetype, data, *, buffered
):
    from ast import literal_eval

    # empty_graph calls add_nodes_from even for zero nodes. Otherwise
    # _conversion_graph treats an empty graph with extra_selfloop as fresh.
    G = eg.empty_graph(0, create_using)
    if G is create_using and (isinstance(G, eg.Graph) or hasattr(G, "clear")):
        G = _conversion_graph(G)
    # A caller-supplied graph, factory or conversion hook may inspect intermediate
    # state. Keep those calls synchronous and batch only fresh simple graphs.
    standard = (
        (create_using is None or create_using is eg.Graph or create_using is eg.DiGraph)
        and type(G) in (eg.Graph, eg.DiGraph)
        and (nodetype is None or nodetype is str or nodetype is int)
        and G.node_dict_factory is dict
        and G.node_attr_dict_factory is dict
        and G.node_index_dict is dict
        and G.adjlist_outer_dict_factory is dict
        and G.adjlist_inner_dict_factory is dict
        and G.edge_attr_dict_factory is dict
        and (type(G) is eg.DiGraph or G.raw_selfloop_dict is dict)
    )
    weights = (
        standard
        and (type(data) is tuple or type(data) is list)
        and len(data) == 1
        and type(data[0]) is tuple
        and len(data[0]) == 2
        and type(data[0][0]) is str
        and data[0][0] == "weight"
        and data[0][1] is float
    )
    # A generator can change a list between yields. Only batch rows while
    # the original immutable pair is still its sole entry.
    field = data[0] if weights else None
    mutable = weights and type(data) is list
    share = standard and nodetype is not int and (weights or type(data) is bool)
    batch = standard and buffered
    names = _Labels()
    remember = names.setdefault
    pending = []

    def flush(records=None):
        if records is None:
            records = pending
        if records:
            if len(records[0]) == 3:
                G.add_weighted_edges_from(records, weight=field[0])
            else:
                G.add_edges_from(records)
            records.clear()

    if (
        batch
        and (weights or type(data) is bool)
        and (comments is None or (type(comments) is str and len(comments) == 1))
        and (delimiter is None or (type(delimiter) is str and delimiter))
    ):
        lines = _bulk_lines(
            lines, flush, comments, delimiter, nodetype is int, data, field, names
        )
    simple_comments = type(comments) is str
    for line in lines:
        plain = type(line) is str
        if not plain:
            flush()  # Custom string methods may run user code.
        if comments is not None and (
            not plain or not simple_comments or comments in line
        ):
            p = line.find(comments)
            if p >= 0:
                line = line[:p]
            if not line:
                continue
        # Whitespace splitting already ignores leading and trailing whitespace.
        s = (
            line.split()
            if plain and delimiter is None
            else line.strip().split(delimiter)
        )
        if len(s) < 2:
            continue
        u, v = s[0], s[1]
        if nodetype is not None:
            try:
                u = nodetype(u)
                v = nodetype(v)
            except Exception as err:
                raise TypeError(
                    f"Failed to convert nodes {u},{v} to type {nodetype}."
                ) from err

        if share and plain:
            if len(names) < _LABEL_LIMIT - 1:
                u, v = remember(u, u), remember(v, v)
            else:
                u, v = names[u], names[v]
        # A missing weight must leave an existing edge's attributes intact.
        if standard and (len(s) == 2 or data is False):
            # Custom splitters may return non-string endpoints. Keep the
            # original validation for pairs and for tuple-specified weights.
            if not plain and (not weights or mutable):
                G.add_edges_from([(u, v)])
                continue
            if not batch or not plain:
                G.add_edge(u, v)
                continue
            if pending and len(pending[0]) == 3:
                flush()
            pending.append((u, v))
            if len(pending) == 1 << 13:
                flush()
            continue
        if (
            weights
            and len(s) == 3
            and (not mutable or (plain and len(data) == 1 and data[0] is field))
        ):
            try:
                value = float(s[2])
            except ValueError as err:
                raise TypeError(
                    f"Failed to convert weight data {s[2]} to type {float}."
                ) from err
            if not plain:
                G.add_weighted_edges_from([(u, v, value)])
                continue
            if not batch:
                G.add_edge(u, v, **{field[0]: value})
                continue
            # Once a pair starts a batch, add_edges_from accepts both shapes.
            if pending and len(pending[0]) == 2:
                value = {field[0]: value}
            pending.append((u, v, value))
            if len(pending) == 1 << 13:
                flush()
            continue

        d = s[2:]
        if not d or data is False:
            edgedata = {}
        elif data is True:
            # no edge types specified
            try:  # try to evaluate as dictionary
                if delimiter == ",":
                    edgedata_str = ",".join(d)
                else:
                    edgedata_str = " ".join(d)
                edgedata = dict(literal_eval(edgedata_str.strip()))
            except Exception as err:
                raise TypeError(
                    f"Failed to convert edge data ({d}) to dictionary."
                ) from err
        else:
            # convert edge data to dictionary with specified keys and type
            if len(d) != len(data):
                raise IndexError(
                    f"Edge data {d} and data_keys {data} are not the same length"
                )
            edgedata = {}
            for (edge_key, edge_type), edge_value in zip(data, d):
                try:
                    edge_value = edge_type(edge_value)
                except Exception as err:
                    raise TypeError(
                        f"Failed to convert {edge_key} data {edge_value} "
                        f"to type {edge_type}."
                    ) from err
                edgedata.update({edge_key: edge_value})
        flush()
        if "key" in edgedata and isinstance(G, eg.MultiGraph):
            # The file stores attributes only. Let the graph assign the edge key.
            G._add_edge_data(u, v, edgedata)
        else:
            G.add_edge(u, v, **edgedata)
    flush()
    return G


def generate_edgelist(G, delimiter=" ", data=True):
    """Generate a single line of the graph G in edge list format.

    Parameters
    ----------
    G : EasyGraph graph

    delimiter : string, optional
       Separator for node labels

    data : bool or list of keys
       If False generate no edge data.  If True use a dictionary
       representation of edge data.  If a list of keys use a list of data
       values corresponding to the keys.

    Returns
    -------
    lines : string
        Lines of data in adjlist format.

    Examples
    --------
    >>> G = eg.lollipop_graph(4, 3)
    >>> G[1][2]["weight"] = 3
    >>> G[3][4]["capacity"] = 12
    >>> for line in eg.generate_edgelist(G, data=False):
    ...     print(line)
    0 1
    0 2
    0 3
    1 2
    1 3
    2 3
    3 4
    4 5
    5 6

    >>> for line in eg.generate_edgelist(G):
    ...     print(line)
    0 1 {}
    0 2 {}
    0 3 {}
    1 2 {'weight': 3}
    1 3 {}
    2 3 {}
    3 4 {'capacity': 12}
    4 5 {}
    5 6 {}

    >>> for line in eg.generate_edgelist(G, data=["weight"]):
    ...     print(line)
    0 1
    0 2
    0 3
    1 2 3
    1 3
    2 3
    3 4
    4 5
    5 6

    See Also
    --------
    write_adjlist, read_adjlist
    """
    edges = G.edges
    if edges and len(edges[0]) > 3:
        # multigraph
        edges = ((u, v, d) for u, v, _, d in edges)
    if data is True:
        for u, v, d in edges:
            e = u, v, dict(d)
            yield delimiter.join(map(str, e))
    elif data is False:
        for u, v, _ in edges:
            e = u, v
            yield delimiter.join(map(str, e))
    else:
        for u, v, d in edges:
            e = [u, v]
            try:
                e.extend(d[k] for k in data)
            except KeyError:
                pass  # missing data for this edge, should warn?
            yield delimiter.join(map(str, e))


@open_file(1, mode="wb")
def write_edgelist(G, path, comments="#", delimiter=" ", data=True, encoding="utf-8"):
    """Write graph as a list of edges.

    Parameters
    ----------
    G : graph
       A EasyGraph graph
    path : file or string
       File or filename to write. If a file is provided, it must be
       opened in 'wb' mode. Filenames ending in .gz or .bz2 will be compressed.
    comments : string, optional
       The character used to indicate the start of a comment
    delimiter : string, optional
       The string used to separate values.  The default is whitespace.
    data : bool or list, optional
       If False write no edge data.
       If True write a string representation of the edge data dictionary..
       If a list (or other iterable) is provided, write the  keys specified
       in the list.
    encoding: string, optional
       Specify which encoding to use when writing file.

    Examples
    --------
    >>> G = eg.path_graph(4)
    >>> eg.write_edgelist(G, "test.edgelist")
    >>> G = eg.path_graph(4)
    >>> fh = open("test.edgelist", "wb")
    >>> eg.write_edgelist(G, fh)
    >>> eg.write_edgelist(G, "test.edgelist.gz")
    >>> eg.write_edgelist(G, "test.edgelist.gz", data=False)

    >>> G = eg.Graph()
    >>> G.add_edge(1, 2, weight=7, color="red")
    >>> eg.write_edgelist(G, "test.edgelist", data=False)
    >>> eg.write_edgelist(G, "test.edgelist", data=["color"])
    >>> eg.write_edgelist(G, "test.edgelist", data=["color", "weight"])

    See Also
    --------
    read_edgelist
    write_weighted_edgelist
    """

    for line in generate_edgelist(G, delimiter, data):
        line += "\n"
        path.write(line.encode(encoding))


@open_file(0, mode="rb")
def read_edgelist(
    path,
    comments="#",
    delimiter=None,
    create_using=None,
    nodetype=None,
    data=True,
    edgetype=None,
    encoding="utf-8",
):
    """Read a graph from a list of edges.

    Parameters
    ----------
    path : file or string
       File or filename to read. If a file is provided, it must be
       opened in 'rb' mode.
       Filenames ending in .gz or .bz2 will be uncompressed.
    comments : string, optional
       The character used to indicate the start of a comment. To specify that
       no character should be treated as a comment, use ``comments=None``.
    delimiter : string, optional
       The string used to separate values.  The default is whitespace.
    create_using : EasyGraph graph constructor, optional (default=eg.Graph)
       Graph type to create. If graph instance, then cleared before populated.
    nodetype : int, float, str, Python type, optional
       Convert node data from strings to specified type
    data : bool or list of (label,type) tuples
       Tuples specifying dictionary key names and types for edge data
    edgetype : int, float, str, Python type, optional OBSOLETE
       Convert edge data from strings to specified type and use as 'weight'
    encoding: string, optional
       Specify which encoding to use when reading file.

    Returns
    -------
    G : graph
       A easygraph Graph or other type specified with create_using

    Examples
    --------
    >>> eg.write_edgelist(eg.path_graph(4), "test.edgelist")
    >>> G = eg.read_edgelist("test.edgelist")

    >>> fh = open("test.edgelist", "rb")
    >>> G = eg.read_edgelist(fh)
    >>> fh.close()

    >>> G = eg.read_edgelist("test.edgelist", nodetype=int)
    >>> G = eg.read_edgelist("test.edgelist", create_using=eg.DiGraph)

    Edgelist with data in a list:

    >>> textline = "1 2 3"
    >>> fh = open("test.edgelist", "w")
    >>> d = fh.write(textline)
    >>> fh.close()
    >>> G = eg.read_edgelist("test.edgelist", nodetype=int, data=(("weight", float),))
    >>> list(G)
    [1, 2]
    >>> list(G.edges)
    [(1, 2, {'weight': 3.0})]

    See parse_edgelist() for more examples of formatting.

    See Also
    --------
    parse_edgelist
    write_edgelist

    Notes
    -----
    Since nodes must be hashable, the function nodetype must return hashable
    types (e.g. int, float, str, frozenset - or tuples of those, etc.)
    """
    # Classify the original source before wrapping it in a decoding generator.
    binary = type(path) in _BINARY_INPUTS
    if binary:
        lines = (line.decode(encoding) for line in path)
    else:
        lines = (
            line if isinstance(line, str) else line.decode(encoding) for line in path
        )
    return _parse_edgelist(
        lines,
        comments=comments,
        delimiter=delimiter,
        create_using=create_using,
        nodetype=nodetype,
        data=data,
        buffered=binary or type(path) in _BATCH_INPUTS,
    )


def write_weighted_edgelist(G, path, comments="#", delimiter=" ", encoding="utf-8"):
    """Write graph G as a list of edges with numeric weights.

    Parameters
    ----------
    G : graph
       A EasyGraph graph
    path : file or string
       File or filename to write. If a file is provided, it must be
       opened in 'wb' mode.
       Filenames ending in .gz or .bz2 will be compressed.
    comments : string, optional
       The character used to indicate the start of a comment
    delimiter : string, optional
       The string used to separate values.  The default is whitespace.
    encoding: string, optional
       Specify which encoding to use when writing file.

    Examples
    --------
    >>> G = eg.Graph()
    >>> G.add_edge(1, 2, weight=7)
    >>> eg.write_weighted_edgelist(G, "test.weighted.edgelist")

    See Also
    --------
    read_edgelist
    write_edgelist
    read_weighted_edgelist
    """
    write_edgelist(
        G,
        path,
        comments=comments,
        delimiter=delimiter,
        data=("weight",),
        encoding=encoding,
    )


def read_weighted_edgelist(
    path,
    comments="#",
    delimiter=None,
    create_using=None,
    nodetype=None,
    encoding="utf-8",
):
    """Read a graph as list of edges with numeric weights.

    Parameters
    ----------
    path : file or string
       File or filename to read. If a file is provided, it must be
       opened in 'rb' mode.
       Filenames ending in .gz or .bz2 will be uncompressed.
    comments : string, optional
       The character used to indicate the start of a comment.
    delimiter : string, optional
       The string used to separate values.  The default is whitespace.
    create_using : EasyGraph graph constructor, optional (default=eg.Graph)
       Graph type to create. If graph instance, then cleared before populated.
    nodetype : int, float, str, Python type, optional
       Convert node data from strings to specified type
    encoding: string, optional
       Specify which encoding to use when reading file.

    Returns
    -------
    G : graph
       A easygraph Graph or other type specified with create_using

    Notes
    -----
    Since nodes must be hashable, the function nodetype must return hashable
    types (e.g. int, float, str, frozenset - or tuples of those, etc.)

    Example edgelist file format.

    With numeric edge data::

     # read with
     # >>> G=eg.read_weighted_edgelist(fh)
     # source target data
     a b 1
     a c 3.14159
     d e 42

    See Also
    --------
    write_weighted_edgelist
    """
    return read_edgelist(
        path,
        comments=comments,
        delimiter=delimiter,
        create_using=create_using,
        nodetype=nodetype,
        data=(("weight", float),),
        encoding=encoding,
    )
