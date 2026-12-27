"""
**************
UCINET DL
**************
Read and write graphs in UCINET DL format.
Writes full matrices and reads full matrices, node lists and edge lists.
Format
------
The UCINET DL format is the most common file format used by UCINET package.
Basic example:
DL N = 5
Data:
0 1 1 1 1
1 0 1 0 0
1 1 0 0 1
1 0 0 0 0
1 0 1 0 0
References
----------
    See UCINET User Guide or http://www.analytictech.com/ucinet/help/hs5000.htm
    for full format information. Short version on http://www.analytictech.com/networks/dataentry.htm
"""


import re
import shlex

from ast import literal_eval
from io import StringIO
from itertools import chain
from itertools import islice

import numpy as np

import easygraph as eg

from easygraph.utils import open_file


__all__ = ["generate_ucinet", "read_ucinet", "parse_ucinet", "write_ucinet"]


def generate_ucinet(G):
    """Generate lines in UCINET graph format.
    Parameters
    ----------
    G : graph
       A EasyGraph graph
    Examples
    --------
    Notes
    -----
    The default format 'fullmatrix' is used (for UCINET DL format).

    References
    ----------
    See UCINET User Guide or http://www.analytictech.com/ucinet/help/hs5000.htm
    for full format information. Short version on http://www.analytictech.com/networks/dataentry.htm
    """

    n = G.number_of_nodes()
    try:
        nodes = sorted(G.nodes)
    except TypeError:
        nodes = list(G.nodes)  # Mixed labels need not be comparable.
    yield "dl n=%i format=fullmatrix" % n

    if not all(
        isinstance(node, (int, np.integer)) and node == i
        for i, node in enumerate(nodes)
    ):
        labels = list(map(str, nodes))
        if len(set(labels)) != n:
            raise eg.EasyGraphError("UCINET labels must be distinct as strings.")
        yield "labels:"
        escaped = (s.replace("\\", "\\\\").replace('"', '\\"') for s in labels)
        yield " ".join(f'"{s}"' for s in escaped)

    yield "data:"
    for row in eg.to_numpy_array(G, nodelist=nodes):
        yield " ".join(format(value, ".17g") for value in row)


@open_file(0, mode="rb")
def read_ucinet(path, encoding="UTF-8"):
    """Read graph in UCINET format from path.
    Parameters
    ----------
    path : file or string
       File or filename to read.
       Filenames ending in .gz or .bz2 will be uncompressed.
    Returns
    -------
    G : EasyGraph MultiGraph or MultiDiGraph.
    Examples
    --------
    >>> G=eg.path_graph(4)
    >>> eg.write_ucinet(G, "test.dl")
    >>> G=eg.read_ucinet("test.dl")
    To create a Graph instead of a MultiGraph use
    >>> G1=eg.Graph(G)
    See Also
    --------
    parse_ucinet()
    References
    ----------
    See UCINET User Guide or http://www.analytictech.com/ucinet/help/hs5000.htm
    for full format information. Short version on http://www.analytictech.com/networks/dataentry.htm
    """
    lines = (line.decode(encoding) for line in path)
    return parse_ucinet(lines)


@open_file(1, mode="wb")
def write_ucinet(G, path, encoding="UTF-8"):
    """Write graph in UCINET format to path.
    Parameters
    ----------
    G : graph
       A EasyGraph graph
    path : file or string
       File or filename to write.
       Filenames ending in .gz or .bz2 will be compressed.
    Examples
    --------
    >>> G=eg.path_graph(4)
    >>> eg.write_ucinet(G, "test.net")
    References
    ----------
    See UCINET User Guide or http://www.analytictech.com/ucinet/help/hs5000.htm
    for full format information. Short version on http://www.analytictech.com/networks/dataentry.htm
    """
    for line in generate_ucinet(G):
        line += "\n"
        path.write(line.encode(encoding))


def _dl_lines(lines):
    # A string can contain the entire file. Avoid splitting it all at once.
    if isinstance(lines, str):
        lines = (lines,)
    for text in lines:
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        start = 0
        while (end := text.find("\n", start)) >= 0:
            yield text[start : end + 1]
            start = end + 1
        if start < len(text) or not text:
            yield text[start:] + "\n"


class _DLStream:
    """Give shlex one character at a time, then pass through the remaining rows."""

    def __init__(self, lines):
        self.lines = _dl_lines(lines)
        self.current = StringIO()
        self.quoted = False

    def read(self, size):
        char = self.current.read(size)
        if not char:
            self.current = StringIO(next(self.lines, ""))
            char = self.current.read(size)
        if char == '"':
            self.quoted = True
        return char

    def readline(self):
        # shlex discards the rest of a comment line.
        return self.current.readline()

    def __iter__(self):
        return chain(self.current, self.lines)


def _lexer(text):
    lexer = shlex.shlex(text, posix=True)
    lexer.quotes = '"'
    lexer.whitespace_split = True
    return lexer


def _list_rows(lines, embedded, edgelist):
    for line in lines:
        if embedded and '"' in line:
            lexer = _lexer(line)
            if edgelist:
                # Only the endpoints are labels. Keep quotes in edge attributes.
                row = list(islice(lexer, 2))
                data = lexer.instream.read().partition("#")[0].strip()
                if data:
                    row.append(data)
            else:
                row = list(lexer)
        else:
            row = line.partition("#")[0].split(None, 2 if edgelist else -1)
        if row:
            yield row


def _edge_data(text):
    try:
        return {"weight": float(text)}
    except ValueError:
        # Also accept the dictionary literals supported by parse_edgelist.
        try:
            return dict(literal_eval(text.strip()))
        except (SyntaxError, ValueError, TypeError) as err:
            raise TypeError(f"Invalid DL edge weight or attributes: {text}") from err


def parse_ucinet(lines):
    """Parse UCINET format graph from string or iterable.
    Supports 'fullmatrix', 'nodelist1', 'nodelist1b' and 'edgelist1'.
    EDGELIST1 accepts an optional numeric weight after the two endpoints.
    Parameters
    ----------
    lines : string or iterable
       Data in UCINET format.
    Returns
    -------
    G : EasyGraph graph
    See Also
    --------
    read_ucinet()
    References
    ----------
    See UCINET User Guide or http://www.analytictech.com/ucinet/help/hs5000.htm
    for full format information. Short version on http://www.analytictech.com/networks/dataentry.htm
    """
    G = eg.MultiDiGraph()

    stream = _DLStream(lines)
    lexer = _lexer(stream)
    # Stop at the colon in DATA: even when the first value follows immediately.
    separators = lexer.whitespace + ",="
    lexer.whitespace = separators + ":"

    number_of_nodes = 0
    number_of_matrices = 0
    nr = 0  # number of rows (rectangular matrix)
    nc = 0  # number of columns (rectangular matrix)
    ucinet_format = "fullmatrix"  # Format by default
    labels = {}  # Contains labels of nodes
    embedded = False
    diagonal = True  # whether the main diagonal is present or absent

    for token in lexer:
        token = token.lower()
        if token.startswith("n"):
            if token.startswith("nr"):
                nr = int(get_param(r"\d+", token, lexer))
                number_of_nodes = max(nr, nc)
            elif token.startswith("nc"):
                nc = int(get_param(r"\d+", token, lexer))
                number_of_nodes = max(nr, nc)
            elif token.startswith("nm"):
                number_of_matrices = int(get_param(r"\d+", token, lexer))
            else:
                number_of_nodes = int(get_param(r"\d+", token, lexer))
                nr = number_of_nodes
                nc = number_of_nodes

        elif token.startswith("diagonal"):
            diagonal = get_param("present|absent", token, lexer)

        elif token.startswith("format"):
            ucinet_format = get_param(
                """^(fullmatrix|upperhalf|lowerhalf|nodelist1|nodelist2|nodelist1b|\
edgelist1|edgelist2|blockmatrix|partition)$""",
                token,
                lexer,
            )

        # TODO : row and columns labels
        elif token.startswith("row"):  # Row labels
            pass
        elif token.startswith("column"):  # Columns labels
            pass

        elif token.startswith("labels"):
            # Read the declared number of labels, including names like "Data:".
            lexer.whitespace = separators
            stream.quoted = False
            for i in range(number_of_nodes):
                label = next(lexer)
                if (
                    i == 0
                    and label.lower().rstrip(":") == "embedded"
                    and not stream.quoted
                ):
                    embedded = True
                    break
                labels[i] = label
            lexer.whitespace = separators + ":"
        elif token.startswith("data"):
            lexer.whitespace = separators
            break

    if ucinet_format == "fullmatrix":
        if embedded:
            # Column names define the node order. Skip row labels by position
            # since even a numeric string can be a label.
            for i in range(nc):
                labels[i] = next(lexer)
            values = (x for i, x in enumerate(lexer) if i % (nc + 1))
        else:
            # A matrix row may span several lines.
            values = (x for line in stream for x in line.partition("#")[0].split())
        mat = np.fromiter(values, dtype=float).reshape(number_of_nodes, number_of_nodes)
        G = eg.from_numpy_array(mat, create_using=eg.MultiDiGraph)
    elif ucinet_format in ("nodelist1", "nodelist1b", "edgelist1"):
        # DL indices start at one. Embedded names are already node labels.
        node_type = str if embedded else lambda value: int(value) - 1
        rows = _list_rows(stream, embedded, ucinet_format == "edgelist1")
        if ucinet_format == "edgelist1":
            for row in rows:
                if len(row) < 2:
                    continue
                try:
                    u, v = node_type(row[0]), node_type(row[1])
                except ValueError as err:
                    raise TypeError(f"Invalid DL endpoints {row[:2]}") from err
                attrs = _edge_data(row[2]) if len(row) > 2 else {}
                G.add_edge(u, v, **attrs)
        else:
            for i, row in enumerate(rows, start=1):
                if ucinet_format == "nodelist1b":
                    if row[0] == "0":
                        continue
                    source = node_type(i)
                else:
                    source = node_type(row[0])
                G.add_node(source)
                for neighbor in row[1:]:
                    G.add_edge(source, node_type(neighbor))
        if not embedded:
            G.add_nodes_from(range(number_of_nodes))

    return eg.relabel_nodes(G, labels) if labels else G


def get_param(regex, token, lines):
    """
    Get a parameter value in UCINET DL file
    :param regex: string with the regex matching the parameter value
    :param token: token (string) in which we search for the parameter
    :param lines: to iterate through the next tokens
    :return:
    """
    n = token
    query = re.search(regex, n)
    while query is None:
        try:
            n = next(lines)
        except StopIteration:
            raise Exception("Parameter %s value not recognized" % token)
        query = re.search(regex, n.lower())
    return query.group()
