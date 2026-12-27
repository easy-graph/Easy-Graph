"""
*******
GraphML
*******
Read and write graphs in GraphML format.

.. warning::

    This parser uses the standard xml library present in Python, which is
    insecure - see :doc:`library/xml` for additional information.
    Only parse GraphML files you trust.

This implementation does not support mixed graphs (directed and unidirected
edges together), hyperedges, nested graphs, or ports.

"GraphML is a comprehensive and easy-to-use file format for graphs. It
consists of a language core to describe the structural properties of a
graph and a flexible extension mechanism to add application-specific
data. Its main features include support of

    * directed, undirected, and mixed graphs,
    * hypergraphs,
    * hierarchical graphs,
    * graphical representations,
    * references to external data,
    * application-specific attribute data, and
    * light-weight parsers.

Unlike many other file formats for graphs, GraphML does not use a
custom syntax. Instead, it is based on XML and hence ideally suited as
a common denominator for all kinds of services generating, archiving,
or processing graphs."

http://graphml.graphdrawing.org/

Format
------
GraphML is an XML format.  See
http://graphml.graphdrawing.org/specification.html for the specification and
http://graphml.graphdrawing.org/primer/graphml-primer.html
for examples.
"""

import re
import warnings

from collections import Counter
from collections import defaultdict

import easygraph as eg

from easygraph.utils import open_file
from easygraph.utils.exception import EasyGraphError


__all__ = [
    "write_graphml",
    "read_graphml",
    "generate_graphml",
    "write_graphml_xml",
    "write_graphml_lxml",
    "parse_graphml",
    "GraphMLWriter",
    "GraphMLReader",
]


def _edge_key(edge_id, data, key_type):
    if edge_id is None:
        return data.get("key")
    try:
        return key_type(edge_id)
    except ValueError:
        return edge_id


def _parallel_keys(records, key_type=int):
    """Reserve explicit keys before assigning automatic keys in insertion order."""
    keys = [_edge_key(edge_id, data, key_type) for edge_id, data in records]
    counts = Counter(keys)
    next_key = 0
    for index, key in enumerate(keys):
        edge_id = records[index][0]
        if key is None:
            next_key = max(next_key, index)
            while next_key in counts or str(next_key) in counts:
                next_key += 1
            key = next_key
            next_key += 1
        elif counts[key] > 1 and edge_id is not None:
            # Keep distinct XML spellings such as "01" and "1".
            key = edge_id
        yield key


def _check_edge_ids(G, attribute):
    """Find parallel keys that must use their existing typed data instead of id."""
    omit = set()
    if not G.is_multigraph():
        return omit

    for u, neighbors in G.adj.items():
        for v, edges in neighbors.items():
            if len(edges) < 2:
                continue
            ids = {}
            typed = set()
            for key, data in edges.items():
                value = data.get(attribute, key) if attribute is not None else key
                edge_id = str(value)
                if edge_id not in ids:
                    ids[edge_id] = key
                    continue

                # An id-less edge can already carry its key as GraphML data.
                # Never synthesize a user attribute or discard a requested id.
                other = ids[edge_id]
                candidates = (other, key) if isinstance(key, str) else (key, other)
                for candidate in candidates:
                    attrs = edges[candidate]
                    if attribute is not None and attribute in attrs:
                        continue
                    value = attrs.get("key")
                    if type(value) is type(candidate) and value == candidate:
                        typed.add(candidate)
                        if candidate == other:
                            ids[edge_id] = key
                        break
                else:
                    raise EasyGraphError(
                        f"Duplicate GraphML edge id {edge_id!r} for {u!r}, {v!r}. "
                        "Use distinct keys or edge_id_from_attribute."
                    )
            if typed:
                # A second spelling (e.g. "00") can force "0" back to a
                # string, colliding with a string data key. Check as on read.
                records = [(edge_id, None) for edge_id in ids]
                records.extend((None, edges[key]) for key in typed)
                if len(set(_parallel_keys(records))) != len(edges):
                    raise EasyGraphError(
                        f"Ambiguous GraphML edge keys for {u!r}, {v!r}"
                    )
                omit.update((u, v, key) for key in typed)
    return omit


def write_graphml_xml(
    G,
    path,
    encoding="utf-8",
    prettyprint=True,
    infer_numeric_types=False,
    named_key_ids=False,
    edge_id_from_attribute=None,
):
    """Write G in GraphML XML format to path

    Parameters
    ----------
    G : graph
       A easygraph graph
    path : file or string
       File or filename to write.
       Filenames ending in .gz or .bz2 will be compressed.
    encoding : string (optional)
       Encoding for text data.
    prettyprint : bool (optional)
       If True use line breaks and indenting in output XML.
    infer_numeric_types : boolean
       Determine if numeric types should be generalized.
       For example, if edges have both int and float 'weight' attributes,
       we infer in GraphML that both are floats.
    named_key_ids : bool (optional)
       Use attr.name as the key id, adding a suffix for duplicate names.
    edge_id_from_attribute : dict key (optional)
        If provided, the graphml edge id is set by looking up the corresponding
        edge data attribute keyed by this parameter. If `None` or the key does not exist in edge data,
        the edge id is set by the edge key if `G` is a MultiGraph, else the edge id is left unset.

    Examples
    --------
    >>> G = eg.path_graph(4)
    >>> eg.write_graphml(G, "test.graphml")

    Notes
    -----
    This implementation does not support mixed graphs (directed
    and unidirected edges together) hyperedges, nested graphs, or ports.
    """
    writer = GraphMLWriter(
        encoding=encoding,
        prettyprint=prettyprint,
        infer_numeric_types=infer_numeric_types,
        named_key_ids=named_key_ids,
        edge_id_from_attribute=edge_id_from_attribute,
    )
    writer.add_graph_element(G)
    writer.dump(path)


def write_graphml_lxml(
    G,
    path,
    encoding="utf-8",
    prettyprint=True,
    infer_numeric_types=False,
    named_key_ids=False,
    edge_id_from_attribute=None,
):
    """Write G in GraphML XML format to path

    This function uses the LXML framework and should be faster than
    the version using the xml library.

    Parameters
    ----------
    G : graph
       A easygraph graph
    path : file or string
       File or filename to write.
       Filenames ending in .gz or .bz2 will be compressed.
    encoding : string (optional)
       Encoding for text data.
    prettyprint : bool (optional)
       If True use line breaks and indenting in output XML.
    infer_numeric_types : boolean
       Determine if numeric types should be generalized.
       For example, if edges have both int and float 'weight' attributes,
       we infer in GraphML that both are floats.
    named_key_ids : bool (optional)
       Use attr.name as the key id, adding a suffix for duplicate names.
    edge_id_from_attribute : dict key (optional)
        If provided, the graphml edge id is set by looking up the corresponding
        edge data attribute keyed by this parameter. If `None` or the key does not exist in edge data,
        the edge id is set by the edge key if `G` is a MultiGraph, else the edge id is left unset.

    Examples
    --------
    >>> G = eg.path_graph(4)
    >>> eg.write_graphml_lxml(G, "fourpath.graphml")

    Notes
    -----
    This implementation does not support mixed graphs (directed
    and unidirected edges together) hyperedges, nested graphs, or ports.
    """
    try:
        import lxml.etree as lxmletree
    except ImportError:
        return write_graphml_xml(
            G,
            path,
            encoding,
            prettyprint,
            infer_numeric_types,
            named_key_ids,
            edge_id_from_attribute,
        )

    writer = GraphMLWriterLxml(
        path,
        encoding=encoding,
        prettyprint=prettyprint,
        infer_numeric_types=infer_numeric_types,
        named_key_ids=named_key_ids,
        edge_id_from_attribute=edge_id_from_attribute,
    )
    # Validate keys before open_file opens the destination for writing.
    _write_graphml_lxml(path, writer, writer._prepare_graph(G))


@open_file(0, mode="wb")
def _write_graphml_lxml(path, writer, graph):
    writer._start_document(path)
    writer._write_graph(writer._xml, graph)
    writer.dump()


def generate_graphml(
    G,
    encoding="utf-8",
    prettyprint=True,
    named_key_ids=False,
    edge_id_from_attribute=None,
):
    """Generate GraphML lines for G

    Parameters
    ----------
    G : graph
       A easygraph graph
    encoding : string (optional)
       Encoding for text data.
    prettyprint : bool (optional)
       If True use line breaks and indenting in output XML.
    named_key_ids : bool (optional)
       Use attr.name as the key id, adding a suffix for duplicate names.
    edge_id_from_attribute : dict key (optional)
        If provided, the graphml edge id is set by looking up the corresponding
        edge data attribute keyed by this parameter. If `None` or the key does not exist in edge data,
        the edge id is set by the edge key if `G` is a MultiGraph, else the edge id is left unset.

    Examples
    --------
    >>> G = eg.path_graph(4)
    >>> linefeed = chr(10)  # linefeed = \n
    >>> s = linefeed.join(eg.generate_graphml(G))
    >>> for line in eg.generate_graphml(G):  # doctest: +SKIP
    ...     print(line)

    Notes
    -----
    This implementation does not support mixed graphs (directed and unidirected
    edges together) hyperedges, nested graphs, or ports.
    """
    writer = GraphMLWriter(
        encoding=encoding,
        prettyprint=prettyprint,
        named_key_ids=named_key_ids,
        edge_id_from_attribute=edge_id_from_attribute,
    )
    writer.add_graph_element(G)
    yield from str(writer).splitlines()


@open_file(0, mode="rb")
def read_graphml(path, node_type=str, edge_key_type=int, force_multigraph=False):
    """Read graph in GraphML format from path.

    Parameters
    ----------
    path : file or string
       File or filename to write.
       Filenames ending in .gz or .bz2 will be compressed.

    node_type: Python type (default: str)
       Convert node ids to this type

    edge_key_type: Python type (default: int)
       Convert graphml edge ids to this type. Multigraphs use id as edge key.
       Parallel IDs that collide after conversion retain their original strings.
       Non-multigraphs add to edge attribute dict with name "id".

    force_multigraph : bool (default: False)
       If True, return a multigraph with edge keys. If False (the default)
       return a multigraph when multiedges are in the graph.

    Returns
    -------
    graph: EasyGraph graph
        If parallel edges are present or `force_multigraph=True` then
        a MultiGraph or MultiDiGraph is returned. Otherwise a Graph/DiGraph.
        The returned graph is directed if the file indicates it should be.

    Notes
    -----
    The XML graph id is available as ``G.graph["id"]``. When graph data has
    its own "id", that entry keeps the typed data and ``G.graph["graphml"]["id"]``
    holds the XML id (or None if absent).
    Graph data named "node_default" or "edge_default" is kept under
    ``G.graph["graphml"]`` so the default dictionaries remain available.

    Default node and edge attributes are not propagated to each node and edge.
    They can be obtained from `G.graph` and applied to node and edge attributes
    if desired using something like this:

    >>> default_color = G.graph["node_default"]["color"]  # doctest: +SKIP
    >>> for node, data in G.nodes(data=True):  # doctest: +SKIP
    ...     if "color" not in data:
    ...         data["color"] = default_color
    >>> default_color = G.graph["edge_default"]["color"]  # doctest: +SKIP
    >>> for u, v, data in G.edges(data=True):  # doctest: +SKIP
    ...     if "color" not in data:
    ...         data["color"] = default_color

    This implementation does not support mixed graphs (directed and unidirected
    edges together), hypergraphs, nested graphs, or ports.

    For multigraphs the GraphML edge "id" will be used as the edge
    key.  If not specified then they "key" attribute will be used.  If
    there is no "key" attribute a default EasyGraph multigraph edge key
    will be provided.

    Files with the yEd "yfiles" extension can be read. The type of the node's
    shape is preserved in the `shape_type` node attribute.

    yEd compressed files ("file.graphmlz" extension) can be read by renaming
    the file to "file.graphml.gz".

    """
    reader = GraphMLReader(node_type, edge_key_type, force_multigraph)
    # need to check for multiple graphs
    glist = list(reader(path=path))
    if len(glist) == 0:
        # If no graph comes back, try looking for an incomplete header
        header = b'<graphml xmlns="http://graphml.graphdrawing.org/xmlns">'
        path.seek(0)
        old_bytes = path.read()
        new_bytes = old_bytes.replace(b"<graphml>", header)
        glist = list(reader(string=new_bytes))
        if len(glist) == 0:
            raise EasyGraphError("file not successfully read as graphml")
    return glist[0]


def parse_graphml(
    graphml_string, node_type=str, edge_key_type=int, force_multigraph=False
):
    """Read graph in GraphML format from string.

    Parameters
    ----------
    graphml_string : string
       String containing graphml information
       (e.g., contents of a graphml file).

    node_type: Python type (default: str)
       Convert node ids to this type

    edge_key_type: Python type (default: int)
       Convert graphml edge ids to this type. Multigraphs use id as edge key.
       Parallel IDs that collide after conversion retain their original strings.
       Non-multigraphs add to edge attribute dict with name "id".

    force_multigraph : bool (default: False)
       If True, return a multigraph with edge keys. If False (the default)
       return a multigraph when multiedges are in the graph.


    Returns
    -------
    graph: EasyGraph graph
        If no parallel edges are found a Graph or DiGraph is returned.
        Otherwise a MultiGraph or MultiDiGraph is returned.

    Examples
    --------
    >>> G = eg.path_graph(4)
    >>> linefeed = chr(10)  # linefeed = \n
    >>> s = linefeed.join(eg.generate_graphml(G))
    >>> H = eg.parse_graphml(s)

    Notes
    -----
    The XML graph id is available as ``G.graph["id"]``. When graph data has
    its own "id", that entry keeps the typed data and ``G.graph["graphml"]["id"]``
    holds the XML id (or None if absent).
    Graph data named "node_default" or "edge_default" is kept under
    ``G.graph["graphml"]`` so the default dictionaries remain available.

    Default node and edge attributes are not propagated to each node and edge.
    They can be obtained from `G.graph` and applied to node and edge attributes
    if desired using something like this:

    >>> default_color = G.graph["node_default"]["color"]  # doctest: +SKIP
    >>> for node, data in G.nodes(data=True):  # doctest: +SKIP
    ...     if "color" not in data:
    ...         data["color"] = default_color
    >>> default_color = G.graph["edge_default"]["color"]  # doctest: +SKIP
    >>> for u, v, data in G.edges(data=True):  # doctest: +SKIP
    ...     if "color" not in data:
    ...         data["color"] = default_color

    This implementation does not support mixed graphs (directed and unidirected
    edges together), hypergraphs, nested graphs, or ports.

    For multigraphs the GraphML edge "id" will be used as the edge
    key.  If not specified then they "key" attribute will be used.  If
    there is no "key" attribute a default EasyGraph multigraph edge key
    will be provided.

    """
    reader = GraphMLReader(node_type, edge_key_type, force_multigraph)
    # need to check for multiple graphs
    glist = list(reader(string=graphml_string))
    if len(glist) == 0:
        # If no graph comes back, try looking for an incomplete header
        header = '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">'
        new_string = graphml_string.replace("<graphml>", header)
        glist = list(reader(string=new_string))
        if len(glist) == 0:
            raise eg.EasyGraphError("file not successfully read as graphml")
    return glist[0]


class GraphML:
    NS_GRAPHML = "http://graphml.graphdrawing.org/xmlns"
    NS_XSI = "http://www.w3.org/2001/XMLSchema-instance"
    # xmlns:y="http://www.yworks.com/xml/graphml"
    NS_Y = "http://www.yworks.com/xml/graphml"
    SCHEMALOCATION = " ".join(
        [
            "http://graphml.graphdrawing.org/xmlns",
            "http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd",
        ]
    )

    def construct_types(self):
        types = [
            (int, "integer"),  # for Gephi GraphML bug
            (str, "yfiles"),
            (str, "string"),
            (int, "int"),
            (int, "long"),
            (float, "float"),
            (float, "double"),
            (bool, "boolean"),
        ]

        # These additions to types allow writing numpy types
        try:
            import numpy as np
        except ImportError:
            pass
        else:
            np_float = getattr(np, "float_", np.float64)
            # prepend so that python types are created upon read (last entry wins)
            types = [
                (np.bool_, "boolean"),
                (np.str_, "string"),
                (np.float64, "float"),
                (np.float32, "float"),
                (np.float16, "float"),
                (np_float, "float"),
                (np.int_, "int"),
                (np.int8, "int"),
                (np.int16, "int"),
                (np.int32, "int"),
                (np.int64, "int"),
                (np.uint8, "int"),
                (np.uint16, "int"),
                (np.uint32, "int"),
                (np.uint64, "int"),
                (np.int_, "int"),
                (np.intc, "int"),
                (np.intp, "int"),
            ] + types

        self.xml_type = dict(types)
        self.python_type = dict(reversed(a) for a in types)

    # This page says that data types in GraphML follow Java(TM).
    #  http://graphml.graphdrawing.org/primer/graphml-primer.html#AttributesDefinition
    # true and false are the only boolean literals:
    #  http://en.wikibooks.org/wiki/Java_Programming/Literals#Boolean_Literals
    convert_bool = {
        # We use data.lower() in actual use.
        "true": True,
        "false": False,
        # Include integer strings for convenience.
        "0": False,
        0: False,
        "1": True,
        1: True,
    }

    def get_xml_type(self, key):
        """Wrapper around the xml_type dict that raises a more informative
        exception message when a user attempts to use data of a type not
        supported by GraphML."""
        try:
            return self.xml_type[key]
        except KeyError as err:
            raise TypeError(
                f"GraphML does not support type {type(key)} as data values."
            ) from err


class GraphMLWriter(GraphML):
    # XML 1.0 allows tab, LF and CR among the C0 controls.
    _invalid_xml_char = re.compile(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]"
    )

    def __init__(
        self,
        graph=None,
        encoding="utf-8",
        prettyprint=True,
        infer_numeric_types=False,
        named_key_ids=False,
        edge_id_from_attribute=None,
    ):
        self.construct_types()
        from xml.etree.ElementTree import Element

        self.myElement = Element

        self.infer_numeric_types = infer_numeric_types
        self.prettyprint = prettyprint
        self.named_key_ids = named_key_ids
        self.edge_id_from_attribute = edge_id_from_attribute
        self._omit_ids = set()
        self.encoding = encoding
        self.xml = self.myElement(
            "graphml",
            {
                "xmlns": self.NS_GRAPHML,
                "xmlns:xsi": self.NS_XSI,
                "xsi:schemaLocation": self.SCHEMALOCATION,
            },
        )
        self._reset_keys()
        self.attributes = defaultdict(list)
        self.attribute_types = defaultdict(set)

        if graph is not None:
            self.add_graph_element(graph)

    def _reset_keys(self):
        self.keys = {}
        self._key_ids = {}
        self._key_elements = {}
        self._defaults = {}

    def __str__(self):
        from xml.etree.ElementTree import tostring

        if self.prettyprint:
            self.indent(self.xml)
        s = tostring(self.xml).decode(self.encoding)
        return s

    def attr_type(self, name, scope, value):
        """Infer the attribute type of data named name. Currently this only
        supports inference of numeric types.

        If self.infer_numeric_types is false, type is used. Otherwise, pick the
        most general of types found across all values with name and scope. This
        means edges with data named 'weight' are treated separately from nodes
        with data named 'weight'.
        """
        # A typed key serving as an edge identifier must not be generalized.
        if self._omit_ids and scope == "edge" and name == "key":
            return type(value)
        if self.infer_numeric_types:
            types = self.attribute_types[(str(name), scope)]

            if len(types) > 1:
                types = {self.get_xml_type(t) for t in types}
                if "string" in types:
                    return str
                elif self.get_xml_type(type(value)) == "boolean":
                    return bool
                elif "float" in types or "double" in types:
                    return float
                else:
                    return int
            else:
                return list(types)[0]
        else:
            return type(value)

    def get_key(self, name, attr_type, scope, default):
        keys_key = (name, attr_type, scope)
        try:
            new_id = self.keys[keys_key]
        except KeyError:
            if self._key_elements is None:
                raise EasyGraphError(
                    f"Cannot declare GraphML key {name!r} after a graph. "
                    "Use add_graphs to supply all keys together."
                ) from None
            if self.named_key_ids:
                new_id = name
                # Each id is document-wide, even across scopes and types.
                # Remember the last suffix tried, including user-supplied ids.
                while new_id in self._key_ids:
                    self._key_ids[name] += 1
                    new_id = f"{name}_{self._key_ids[name]}"
                self._key_ids[new_id] = 0
            else:
                new_id = f"d{len(self.keys)}"

            self.keys[keys_key] = new_id
            key_kwargs = {
                "id": new_id,
                "for": scope,
                "attr.name": name,
                "attr.type": attr_type,
            }
            key_element = self.myElement("key", **key_kwargs)
            self._key_elements[new_id] = key_element
            self.xml.insert(0, key_element)

        # A later graph may supply the default for an existing declaration.
        if default is not None and self._key_elements is not None:
            key_element = self._key_elements[new_id]
            if not len(key_element) and self.get_xml_type(type(default)) == attr_type:
                default_element = self.myElement("default")
                default_element.text = (
                    str(default).lower() if attr_type == "boolean" else str(default)
                )
                key_element.append(default_element)
        return new_id

    def _check_defaults(self, G):
        # Check the whole graph before changing any shared key declarations.
        defaults = {}
        for scope in ("node", "edge"):
            for name, value in G.graph.get(f"{scope}_default", {}).items():
                if value is None:
                    continue
                name = str(name)
                attr_type = self.get_xml_type(type(value))
                text = str(value)
                if self._invalid_xml_char.search(name) or self._invalid_xml_char.search(
                    text
                ):
                    raise ValueError(
                        f"Invalid XML character in {scope} default {name!r}."
                    )
                key = (scope, name)
                previous = defaults.get(key, self._defaults.get(key))
                # The reader has one Python default per scope and name.
                if previous is not None and (
                    self.python_type[previous[0]] != self.python_type[attr_type]
                    or str(previous[1]) != text
                ):
                    raise EasyGraphError(
                        f"Conflicting GraphML defaults for {scope} attribute {name!r}."
                    )
                defaults[key] = (attr_type, value)
        return defaults

    def _add_unused_defaults(self, defaults):
        # Reuse matching keys or declare defaults whose type no data uses.
        for (scope, name), (attr_type, value) in defaults.items():
            if self._key_elements is None and (scope, name) not in self._defaults:
                raise EasyGraphError(
                    f"GraphML key {name!r} was already written. "
                    "Use add_graphs to supply defaults together."
                )
            self.get_key(name, attr_type, scope, value)
        self._defaults.update(defaults)

    def _graph_data(self, G):
        data = {
            k: v
            for k, v in G.graph.items()
            if k not in ("node_default", "edge_default")
        }
        metadata = data.get("graphml")
        if (
            isinstance(metadata, dict)
            and metadata
            and metadata.keys() <= {"id", "node_default", "edge_default"}
        ):
            data.pop("graphml")
            data.update((k, v) for k, v in metadata.items() if k != "id")
            if "id" in metadata:
                return metadata["id"], data
        return data.pop("id", None), data

    def add_data(self, name, element_type, value, scope="all", default=None):
        """
        Make a data element for an edge or a node. Keep a log of the
        type in the keys table.
        """
        if element_type not in self.xml_type:
            raise eg.EasyGraphError(
                f"GraphML writer does not support {element_type} as data values."
            )
        keyid = self.get_key(name, self.get_xml_type(element_type), scope, default)
        data_element = self.myElement("data", key=keyid)
        data_element.text = str(value)
        return data_element

    def add_attributes(self, scope, xml_obj, data, default):
        """Appends attribute data to edges or nodes, and stores type information
        to be added later. See add_graph_element.
        """
        self._collect_attributes(scope, data, xml_obj)

    @classmethod
    def _xml_text(cls, value):
        text = str(value)
        if cls._invalid_xml_char.search(text):
            raise ValueError("Invalid XML character in GraphML input.")
        return text

    def _collect_attributes(self, scope, data, element=None):
        # Check each dictionary before the writer opens the output or
        # commits defaults. Two Python keys can share one XML spelling.
        checked = False
        for key, value in data.items():
            name = self._xml_text(key)
            if not checked and type(key) is not str and len(data) > 1:
                if len(set(map(str, data))) != len(data):
                    raise EasyGraphError(f"Duplicate GraphML {scope} attribute name.")
                checked = True
            if isinstance(value, str):
                self._xml_text(value)
            if type(value) not in self.xml_type:
                if element is not None:
                    raise EasyGraphError(
                        f"GraphML writer does not support {type(value)} as data values."
                    )
                self.get_xml_type(type(value))
            self.attribute_types[name, scope].add(type(value))
            if element is not None:
                self.attributes[element].append((name, value, scope))

    def add_nodes(self, G, graph_element):
        default = G.graph.get("node_default", {})
        for node, data in G.nodes.items():
            node_element = self.myElement("node", id=self._xml_text(node))
            self.add_attributes("node", node_element, data, default)
            graph_element.append(node_element)

    def add_edges(self, G, graph_element):
        attribute = self.edge_id_from_attribute
        default = G.graph.get("edge_default", {})
        multi = G.is_multigraph()
        for edge in G.edges:
            if multi:
                u, v, key, data = edge
            else:
                u, v, data = edge
            edge_element = self.myElement("edge", source=str(u), target=str(v))
            if attribute is not None and attribute in data:
                edge_element.set("id", str(data[attribute]))
            elif multi and (not self._omit_ids or (u, v, key) not in self._omit_ids):
                edge_element.set("id", self._xml_text(key))
            self.add_attributes("edge", edge_element, data, default)
            graph_element.append(edge_element)

    def add_graph_element(self, G):
        """
        Serialize graph G in GraphML to the stream.
        """
        defaults = self._check_defaults(G)
        self._omit_ids = _check_edge_ids(G, self.edge_id_from_attribute)
        if G.is_directed():
            default_edge_type = "directed"
        else:
            default_edge_type = "undirected"

        graphid, data = self._graph_data(G)
        if graphid is None:
            graph_element = self.myElement("graph", edgedefault=default_edge_type)
        else:
            graph_element = self.myElement(
                "graph", edgedefault=default_edge_type, id=self._xml_text(graphid)
            )
        try:
            self.add_attributes("graph", graph_element, data, {})
            self.add_nodes(G, graph_element)
            self.add_edges(G, graph_element)
        except Exception:
            self.attributes.clear()
            self.attribute_types.clear()
            raise

        # self.attributes contains a mapping from XML Objects to a list of
        # data that needs to be added to them.
        # We postpone processing in order to do type inference/generalization.
        # See self.attr_type
        for xml_obj, data in self.attributes.items():
            for k, v, scope in data:
                xml_obj.append(
                    self.add_data(k, self.attr_type(k, scope, v), str(v), scope)
                )
        self._add_unused_defaults(defaults)
        self.attributes.clear()
        self.attribute_types.clear()
        self.xml.append(graph_element)

    def add_graphs(self, graph_list):
        """Add many graphs to this GraphML document."""
        for G in graph_list:
            self.add_graph_element(G)

    @open_file(1, mode="wb")
    def dump(self, stream):
        from xml.etree.ElementTree import ElementTree

        if self.prettyprint:
            self.indent(self.xml)
        document = ElementTree(self.xml)
        document.write(stream, encoding=self.encoding, xml_declaration=True)

    def indent(self, elem, level=0):
        # in-place prettyprint formatter
        i = "\n" + level * "  "
        if len(elem):
            if not elem.text or not elem.text.strip():
                elem.text = i + "  "
            if not elem.tail or not elem.tail.strip():
                elem.tail = i
            for elem in elem:
                self.indent(elem, level + 1)
            if not elem.tail or not elem.tail.strip():
                elem.tail = i
        else:
            if level and (not elem.tail or not elem.tail.strip()):
                elem.tail = i


class IncrementalElement:
    """Wrapper for _IncrementalWriter providing an Element like interface.

    This wrapper does not intend to be a complete implementation but rather to
    deal with those calls used in GraphMLWriter.
    """

    def __init__(self, xml, prettyprint):
        self.xml = xml
        self.prettyprint = prettyprint

    def append(self, element):
        self.xml.write(element, pretty_print=self.prettyprint)


class GraphMLWriterLxml(GraphMLWriter):
    def __init__(
        self,
        path,
        graph=None,
        encoding="utf-8",
        prettyprint=True,
        infer_numeric_types=False,
        named_key_ids=False,
        edge_id_from_attribute=None,
    ):
        self.construct_types()
        import lxml.etree as lxmletree

        self.myElement = lxmletree.Element

        self._path = path
        self._encoding = encoding
        self._prettyprint = prettyprint
        self.named_key_ids = named_key_ids
        self.edge_id_from_attribute = edge_id_from_attribute
        self.infer_numeric_types = infer_numeric_types
        self._omit_ids = None
        self.xml = []
        self._keys = self.xml
        self._reset_keys()
        self.attribute_types = defaultdict(set)

        if graph is not None:
            self.add_graph_element(graph)

    def _start_document(self, path):
        if self._key_elements is None:
            return
        import lxml.etree as lxmletree

        self._xml_base = lxmletree.xmlfile(path, encoding=self._encoding)
        self._xml = self._xml_base.__enter__()
        self._xml.write_declaration()
        self._graphml = self._xml.element(
            "graphml",
            {
                "xmlns": self.NS_GRAPHML,
                "xmlns:xsi": self.NS_XSI,
                "xsi:schemaLocation": self.SCHEMALOCATION,
            },
        )
        self._graphml.__enter__()
        for key in self.xml:
            self._xml.write(key, pretty_print=self._prettyprint)
        self.xml.clear()
        # Even a graph with no keys closes the declaration section.
        self._key_elements = None

    def add_graph_element(self, G):
        """
        Serialize graph G in GraphML to the stream.
        """
        self.add_graphs((G,))

    def add_graphs(self, graph_list):
        # All keys must precede the first graph. Keep type inference per graph
        # while collecting shared declarations, then stream the nodes and edges.
        try:
            if type(graph_list) not in (list, tuple):
                return self._stage_graphs(graph_list)
            graphs = [self._prepare_graph(G) for G in graph_list]
            if graphs:
                self._start_document(self._path)
                for graph in graphs:
                    self._write_graph(self._xml, graph)
        except Exception:
            # An uncommitted first batch must not supply keys on a retry.
            if self._key_elements is not None:
                self.xml.clear()
                self._reset_keys()
            raise
        finally:
            self._omit_ids = None

    def _stage_graphs(self, graph_list):
        from tempfile import SpooledTemporaryFile

        import lxml.etree as etree

        # An iterator can mutate and yield the same graph again. Encode each
        # body before advancing, while later graphs can still supply defaults.
        with SpooledTemporaryFile(max_size=1024 * 1024) as bodies:
            with etree.xmlfile(bodies, encoding="utf-8") as xml, xml.element("graphs"):
                for G in graph_list:
                    self._write_graph(xml, self._prepare_graph(G))
                    self._omit_ids = None
                    del G

            # Replay one node, edge or graph attribute at a time. The final
            # xmlfile handles the destination encoding and any escaping.
            bodies.seek(0)
            events = etree.iterparse(bodies, events=("start", "end"), huge_tree=True)
            for event, graph in events:
                if event != "start" or graph.tag != "graph":
                    continue
                self._start_document(self._path)
                with self._xml.element("graph", dict(graph.attrib)):
                    for event, child in events:
                        if event == "end" and child is graph:
                            break
                        if event == "end" and child.getparent() is graph:
                            self._xml.write(child)
                            graph.remove(child)
                graph.getparent().remove(graph)

    def _prepare_graph(self, G):
        self._omit_ids = _check_edge_ids(G, self.edge_id_from_attribute)
        graphid, graphdata = self._graph_data(G)
        self.attribute_types = defaultdict(set)
        # gather attributes types for the whole graph
        # to find the most general numeric format needed.
        # Then pass through attributes to create key_id for each.
        defaults = self._check_defaults(G)
        if graphid is not None:
            graphid = self._xml_text(graphid)
        self._collect_attributes("graph", graphdata)
        for k, v in graphdata.items():
            element_type = self.get_xml_type(self.attr_type(k, "graph", v))
            self.get_key(str(k), element_type, "graph", None)
        # Nodes and data
        for node, d in G.nodes.items():
            self._xml_text(node)
            self._collect_attributes("node", d)
        for node, d in G.nodes.items():
            for k, v in d.items():
                T = self.get_xml_type(self.attr_type(k, "node", v))
                self.get_key(str(k), T, "node", None)
        # Edges and data
        multi = G.is_multigraph()
        for edge in G.edges:
            if multi:
                self._xml_text(edge[2])
            self._collect_attributes("edge", edge[-1])
        for edge in G.edges:
            for k, v in edge[-1].items():
                T = self.get_xml_type(self.attr_type(str(k), "edge", v))
                self.get_key(str(k), T, "edge", None)

        self._add_unused_defaults(defaults)
        return G, graphid, graphdata, self._omit_ids, self.attribute_types

    def _write_graph(self, xml, graph):
        G, graphid, graphdata, self._omit_ids, self.attribute_types = graph
        default_edge_type = "directed" if G.is_directed() else "undirected"
        if graphid is None:
            graph_element = xml.element("graph", edgedefault=default_edge_type)
        else:
            graph_element = xml.element(
                "graph", edgedefault=default_edge_type, id=str(graphid)
            )

        # The incremental_writer writes each node/edge as it is created
        incremental_writer = IncrementalElement(xml, self._prettyprint)
        with graph_element:
            self.add_attributes("graph", incremental_writer, graphdata, {})
            self.add_nodes(G, incremental_writer)  # adds attributes too
            self.add_edges(G, incremental_writer)  # adds attributes too

    def add_attributes(self, scope, xml_obj, data, default):
        """Appends attribute data."""
        for k, v in data.items():
            data_element = self.add_data(
                str(k), self.attr_type(str(k), scope, v), str(v), scope
            )
            xml_obj.append(data_element)

    def __str__(self):
        return object.__str__(self)

    def dump(self):
        self._start_document(self._path)
        self._graphml.__exit__(None, None, None)
        self._xml_base.__exit__(None, None, None)


# default is lxml is present.
write_graphml = write_graphml_lxml


class _GraphMLKeys(dict):
    """Key declarations with edge records local to one graph and its yEd groups."""


class GraphMLReader(GraphML):
    """Read a GraphML document.  Produces EasyGraph graph objects."""

    def __init__(self, node_type=str, edge_key_type=int, force_multigraph=False):
        self.construct_types()
        self.node_type = node_type
        self.edge_key_type = edge_key_type
        self.multigraph = force_multigraph

    def __call__(self, path=None, string=None):
        from xml.etree.ElementTree import ElementTree
        from xml.etree.ElementTree import fromstring

        if path is not None:
            xml = ElementTree(file=path)
        elif string is not None:
            xml = fromstring(string)
        else:
            raise ValueError("Must specify either 'path' or 'string' as kwarg")
        (keys, defaults) = self.find_graphml_keys(xml)
        for g in xml.findall(f"{{{self.NS_GRAPHML}}}graph"):
            yield self.make_graph(g, keys, defaults)

    def make_graph(self, graph_xml, graphml_keys, defaults, G=None):
        outermost = G is None
        if outermost:
            # Resolve parallel keys before callbacks, but insert each edge in
            # add_edge so overrides see the updated graph in document order.
            directed = graph_xml.get("edgedefault") == "directed"
            groups = defaultdict(list)
            for edge in self._graph_edges(graph_xml):
                u = self.node_type(edge.get("source"))
                v = self.node_type(edge.get("target"))
                if not directed and (v, u) in groups:
                    u, v = v, u
                groups[u, v].append(edge)
            graphml_keys = _GraphMLKeys(graphml_keys)
            if self.multigraph or any(len(group) > 1 for group in groups.values()):
                G = eg.MultiDiGraph() if directed else eg.MultiGraph()
            else:
                G = eg.DiGraph() if directed else eg.Graph()
            graphml_keys.edges = dict(self._edge_records(groups, graphml_keys))
            del groups
        # set defaults for graph attributes
        G.graph["node_default"] = {}
        G.graph["edge_default"] = {}
        for key_id, value in defaults.items():
            key_for = graphml_keys[key_id]["for"]
            name = graphml_keys[key_id]["name"]
            python_type = graphml_keys[key_id]["type"]
            if key_for == "node":
                G.graph["node_default"].update({name: python_type(value)})
            if key_for == "edge":
                G.graph["edge_default"].update({name: python_type(value)})
        # hyperedges are not supported
        hyperedge = graph_xml.find(f"{{{self.NS_GRAPHML}}}hyperedge")
        if hyperedge is not None:
            raise eg.EasyGraphError("GraphML reader doesn't support hyperedges")
        # add nodes
        for node_xml in graph_xml.findall(f"{{{self.NS_GRAPHML}}}node"):
            self.add_node(G, node_xml, graphml_keys, defaults)
        for edge_xml in graph_xml.findall(f"{{{self.NS_GRAPHML}}}edge"):
            self.add_edge(G, edge_xml, graphml_keys)
        # add graph data
        data = self.decode_data_elements(graphml_keys, graph_xml)
        metadata = {
            name: data.pop(name)
            for name in ("node_default", "edge_default")
            if name in data
        }
        if outermost:
            if "id" in data:
                metadata["id"] = graph_xml.get("id")
            elif graph_xml.get("id") is not None:
                data["id"] = graph_xml.get("id")
        if metadata:
            if "graphml" in G.graph or "graphml" in data:
                conflict = "graph id" if "id" in metadata else "defaults"
                raise EasyGraphError(
                    f"Cannot preserve GraphML {conflict} with 'graphml' graph data."
                )
            G.graph["graphml"] = metadata
        G.graph.update(data)
        return G

    def _graph_edges(self, graph_xml):
        # Follow the same yEd groups as add_node, never XML inside <data>.
        ns = f"{{{self.NS_GRAPHML}}}"
        group_path = f"{ns}node[@yfiles.foldertype='group']/{ns}graph"
        for nested in graph_xml.iterfind(group_path):
            yield from self._graph_edges(nested)
        yield from graph_xml.iterfind(f"{ns}edge")

    def add_node(self, G, node_xml, graphml_keys, defaults):
        """Add a node to the graph."""
        # warn on finding unsupported ports tag
        ports = node_xml.find(f"{{{self.NS_GRAPHML}}}port")
        if ports is not None:
            warnings.warn("GraphML port tag not supported.")
        # find the node by id and cast it to the appropriate type
        node_id = self.node_type(node_xml.get("id"))
        # get data/attributes for node
        data = self.decode_data_elements(graphml_keys, node_xml)
        G.add_node(node_id)
        if data:
            G.nodes[node_id].update(data)
        # get child nodes
        if node_xml.attrib.get("yfiles.foldertype") == "group":
            graph_xml = node_xml.find(f"{{{self.NS_GRAPHML}}}graph")
            self.make_graph(graph_xml, graphml_keys, defaults, G)

    def add_edge(self, G, edge_element, graphml_keys):
        """Add an edge to the graph."""
        # warn on finding unsupported ports tag
        ports = edge_element.find(f"{{{self.NS_GRAPHML}}}port")
        if ports is not None:
            warnings.warn("GraphML port tag not supported.")

        # raise error if we find mixed directed and undirected edges
        directed = edge_element.get("directed")
        if G.is_directed() and directed == "false":
            msg = "directed=false edge found in directed graph."
            raise eg.EasyGraphError(msg)
        if (not G.is_directed()) and directed == "true":
            msg = "directed=true edge found in undi rected graph."
            raise eg.EasyGraphError(msg)

        record = getattr(graphml_keys, "edges", {}).pop(edge_element, None)
        if record is None:  # Direct calls to add_edge outside make_graph.
            u = self.node_type(edge_element.get("source"))
            v = self.node_type(edge_element.get("target"))
            key = data = None
        else:
            u, v, key, data = record
        if data is None:
            data = self.decode_data_elements(graphml_keys, edge_element)
        edge_id = edge_element.get("id")
        if not G.is_multigraph():
            if edge_id is not None:
                data["id"] = edge_id
            G.add_edges_from([(u, v, data)])
            return
        if key is None:
            key = _edge_key(edge_id, data, self.edge_key_type)
        if key is not None and G.has_edge(u, v, key):
            raise EasyGraphError(f"Duplicate edge key {key!r} for {u!r}, {v!r}")
        G.add_edges_from([(u, v, key, data)])

    def _edge_records(self, groups, graphml_keys):
        for (u, v), group in groups.items():
            if len(group) == 1:
                yield group[0], (u, v, None, None)
                continue

            records = []
            for edge in group:
                edge_id = edge.get("id")
                # Only id-less edges may need their data to choose a key.
                data = None
                if edge_id is None:
                    data = self.decode_data_elements(graphml_keys, edge)
                records.append((edge_id, data))
            keys = _parallel_keys(records, self.edge_key_type)
            for edge, key, (_, data) in zip(group, keys, records):
                yield edge, (u, v, key, data)

    def decode_data_elements(self, graphml_keys, obj_xml):
        """Use the key information to decode the data XML if present."""
        data = {}
        for data_element in obj_xml.findall(f"{{{self.NS_GRAPHML}}}data"):
            key = data_element.get("key")
            try:
                data_name = graphml_keys[key]["name"]
                data_type = graphml_keys[key]["type"]
            except KeyError as err:
                raise eg.EasyGraphError(f"Bad GraphML data: no key {key}") from err
            text = data_element.text
            # assume anything with subelements is a yfiles extension
            if len(data_element) == 0:
                if text is None:
                    if data_type is str and not graphml_keys[key].get("yfiles"):
                        data[data_name] = ""
                elif data_type == bool:
                    # Ignore cases.
                    # http://docs.oracle.com/javase/6/docs/api/java/lang/
                    # Boolean.html#parseBoolean%28java.lang.String%29
                    data[data_name] = self.convert_bool[text.lower()]
                else:
                    data[data_name] = data_type(text)
            else:
                # Assume yfiles as subelements, try to extract node_label
                node_label = None
                # set GenericNode's configuration as shape type
                gn = data_element.find(f"{{{self.NS_Y}}}GenericNode")
                if gn is not None:
                    data["shape_type"] = gn.get("configuration")
                for node_type in ["GenericNode", "ShapeNode", "SVGNode", "ImageNode"]:
                    pref = f"{{{self.NS_Y}}}{node_type}/{{{self.NS_Y}}}"
                    geometry = data_element.find(f"{pref}Geometry")
                    if geometry is not None:
                        data["x"] = geometry.get("x")
                        data["y"] = geometry.get("y")
                    if node_label is None:
                        node_label = data_element.find(f"{pref}NodeLabel")
                    shape = data_element.find(f"{pref}Shape")
                    if shape is not None:
                        data["shape_type"] = shape.get("type")
                if node_label is not None:
                    data["label"] = node_label.text

                # check all the different types of edges avaivable in yEd.
                for edge_type in [
                    "PolyLineEdge",
                    "SplineEdge",
                    "QuadCurveEdge",
                    "BezierEdge",
                    "ArcEdge",
                ]:
                    pref = f"{{{self.NS_Y}}}{edge_type}/{{{self.NS_Y}}}"
                    edge_label = data_element.find(f"{pref}EdgeLabel")
                    if edge_label is not None:
                        break

                if edge_label is not None:
                    data["label"] = edge_label.text
        return data

    def find_graphml_keys(self, graph_element):
        """Extracts all the keys and key defaults from the xml."""
        graphml_keys = {}
        graphml_key_defaults = {}
        for k in graph_element.findall(f"{{{self.NS_GRAPHML}}}key"):
            attr_id = k.get("id")
            attr_type = k.get("attr.type")
            attr_name = k.get("attr.name")
            yfiles_type = k.get("yfiles.type")
            if yfiles_type is not None:
                attr_name = yfiles_type
                attr_type = "yfiles"
            if attr_type is None:
                attr_type = "string"
                warnings.warn(f"No key type for id {attr_id}. Using string")
            if attr_name is None:
                raise eg.EasyGraphError(f"Unknown key for id {attr_id}.")
            graphml_keys[attr_id] = {
                "name": attr_name,
                "type": self.python_type[attr_type],
                "for": k.get("for"),
            }
            if attr_type == "yfiles":
                # yFiles and plain strings both map to str.
                graphml_keys[attr_id]["yfiles"] = True
            # check for "default" sub-element of key element
            default = k.find(f"{{{self.NS_GRAPHML}}}default")
            if default is not None:
                # Handle default values identically to data element values
                python_type = graphml_keys[attr_id]["type"]
                if python_type == bool:
                    graphml_key_defaults[attr_id] = self.convert_bool[
                        default.text.lower()
                    ]
                elif python_type is str:
                    graphml_key_defaults[attr_id] = default.text or ""
                else:
                    graphml_key_defaults[attr_id] = python_type(default.text)
        return graphml_keys, graphml_key_defaults
