"""
UCINET tests
"""

import io

import pytest

import easygraph as eg


# from nose import SkipTest
# from nose.tools import *


def filterEdges(edges):
    return [e[:3] for e in edges]


@pytest.mark.parametrize("n", [2, 32])
def test_fullmatrix_weights(n):
    G = eg.DiGraph()
    G.add_nodes_from(range(n))
    G.add_edge(0, n - 1, weight=0.5)
    G.add_edge(n - 1, 0, weight=-1.2345678901234567)
    buf = io.BytesIO()
    eg.write_ucinet(G, buf)
    rows = buf.getvalue().decode().split("data:\n")[1].splitlines()
    expected = [[0.0] * n for _ in range(n)]
    expected[0][-1], expected[-1][0] = 0.5, -1.2345678901234567
    assert [list(map(float, row.split())) for row in rows] == expected
    buf.seek(0)
    H = eg.read_ucinet(buf)
    assert list(H) == list(range(n))
    assert H.edges == [
        (0, n - 1, 0, {"weight": 0.5}),
        (n - 1, 0, 0, {"weight": -1.2345678901234567}),
    ]


@pytest.mark.parametrize(
    "u,v", [("A", "a"), ("1", "z"), ("A B", "Data:"), ("Embedded", "Z\"B'C")]
)
def test_roundtrip_labels(u, v):
    G = eg.DiGraph()
    G.add_edge(u, v, weight=1.5)
    buf = io.BytesIO()
    eg.write_ucinet(G, buf)
    buf.seek(0)
    H = eg.read_ucinet(buf)
    assert H.nodes == G.nodes
    assert H.edges == [(u, v, 0, {"weight": 1.5})]


@pytest.mark.parametrize("header", ["LABELS EMBEDDED", "Labels: Embedded"])
def test_embedded_labels(header):
    G = eg.parse_ucinet(
        f"DL N=3 FORMAT=FULLMATRIX {header}\nDATA:\n"
        'A a "1"\nA 0 1 0\na 0 0 0\n"1" 2 0 0'
    )
    assert list(G) == ["A", "a", "1"]
    assert G.edges == [
        ("A", "a", 0, {"weight": 1.0}),
        ("1", "A", 0, {"weight": 2.0}),
    ]


@pytest.mark.parametrize("separator", ["", " ", "\n"])
@pytest.mark.parametrize(
    "fmt,data,attrs",
    [("EDGELIST1", "1 2", {}), ("FULLMATRIX", "0 1 0 0", {"weight": 1.0})],
)
def test_data_separator(fmt, data, attrs, separator):
    G = eg.parse_ucinet(f"DL N=2 FORMAT={fmt}\nDATA:{separator}{data}\n")
    assert G.edges == [(0, 1, 0, attrs)]


@pytest.mark.parametrize("fmt", ["NODELIST1", "EDGELIST1"])
@pytest.mark.parametrize("label", ["A B", "A #b"])
def test_embedded_list_labels(fmt, label):
    G = eg.parse_ucinet(
        f'DL N=2 FORMAT={fmt} LABELS EMBEDDED\nDATA:\n"{label}" C # comment\n'
    )
    assert list(G) == [label, "C"]
    assert G.edges == [(label, "C", 0, {})]


def test_edgelist_mixed_data():
    G = eg.parse_ucinet(
        "DL N=3 FORMAT=EDGELIST1\nDATA:\n"
        '1 2 0.5\n1 2 -1.25\n1 2\n2 1 {"color": "dark blue"}\n'
    )
    assert list(G) == [0, 1, 2]
    assert G.edges == [
        (0, 1, 0, {"weight": 0.5}),
        (0, 1, 1, {"weight": -1.25}),
        (0, 1, 2, {}),
        (1, 0, 0, {"color": "dark blue"}),
    ]


def test_read_quoted_edgelist_data():
    G = eg.read_ucinet(
        io.BytesIO(
            b"DL N=2 FORMAT=EDGELIST1 LABELS EMBEDDED\n"
            b'DATA:"A B" "C #d" -0.5 # comment\n'
            b'"C #d" "A B" {"color": "dark blue"}\n'
        )
    )
    assert G.edges == [
        ("A B", "C #d", 0, {"weight": -0.5}),
        ("C #d", "A B", 0, {"color": "dark blue"}),
    ]


def test_edgelist_stops_at_invalid_weight():
    def lines():
        yield "DL N=2 FORMAT=EDGELIST1"
        yield "DATA:"
        yield "1 2 bad"
        pytest.fail("read past the invalid edge")

    with pytest.raises(TypeError):
        eg.parse_ucinet(lines())


@pytest.mark.parametrize(
    "fmt,rows,empty",
    [
        ("NODELIST1", "1 2", ""),
        ("NODELIST1B", "1 2\n0\n0", "0\n0\n0"),
        ("EDGELIST1", "1 2", ""),
    ],
)
@pytest.mark.parametrize("labels", [None, ["A", "a", "Solo"]])
def test_list_isolates(fmt, rows, empty, labels):
    header = f"DL N=3 FORMAT={fmt}\n"
    if labels:
        header += "LABELS:\n" + ",".join(labels) + "\n"
    nodes = labels or [0, 1, 2]
    for data, expected in [(rows, [(nodes[0], nodes[1], 0, {})]), (empty, [])]:
        G = eg.parse_ucinet(header + "DATA:\n" + data)
        assert list(G) == nodes
        assert G.edges == expected


class TestUcinet:
    @classmethod
    def setup_class(self):
        self.G = eg.MultiDiGraph()
        self.G.add_nodes_from(["a", "b", "c", "d", "e"])
        self.G.add_edges_from(
            [
                ("a", "b"),
                ("a", "c"),
                ("a", "d"),
                ("a", "e"),
                ("b", "a"),
                ("b", "c"),
                ("b", "d"),
                ("c", "a"),
                ("c", "b"),
                ("d", "a"),
                ("d", "b"),
                ("e", "a"),
            ]
        )
        try:
            pass
        except ImportError:
            print("NumPy not available.")
            # raise SkipTest("NumPy not available.")

    def test_generate_ucinet(self):
        Gout = eg.generate_ucinet(self.G)
        s = ""
        for line in Gout:
            s += line + "\n"
        G_generated = eg.parse_ucinet(s)

        data = """\
dl n=5 format=fullmatrix
labels:
a,b,c,d,e
data:
0 1 1 1 1
1 0 1 1 0
1 1 0 0 0
1 1 0 0 0
1 0 0 0 0"""
        G = eg.parse_ucinet(data)
        assert sorted(G.nodes) == sorted(G_generated.nodes)
        assert sorted(G.edges) == sorted(G_generated.edges)

    def test_parse_ucinet(self):
        data = """
DL N = 5
Data:
0 1 1 1 1
1 0 1 0 0
1 1 0 0 1
1 0 0 0 0
1 0 1 0 0
        """
        graph = eg.MultiDiGraph()
        graph.add_nodes_from([0, 1, 2, 3, 4])
        graph.add_edges_from(
            [
                (0, 1),
                (0, 2),
                (0, 3),
                (0, 4),
                (1, 0),
                (1, 2),
                (2, 0),
                (2, 1),
                (2, 4),
                (3, 0),
                (4, 0),
                (4, 2),
            ]
        )
        G = eg.parse_ucinet(data)
        assert sorted(G.nodes) == sorted(graph.nodes)
        assert sorted(filterEdges(G.edges)) == sorted(filterEdges(graph.edges))
        # print [n for n in G.nodes(data=True)]
        # print [e for e in G.edges]

    def test_parse_ucinet_labels(self):
        """
        Test parsing of labels : single line (data1), multiple lines (data2), embedded (data3)
        Labels must be separated by spaces, carriage returns, equal signs or commas.
        Labels with embedded spaces are not advisable, but can be entered by
        surrounding the label in quotes (e.g., "Humpty Dumpty").
        """
        data1 = """
dl n=5
format = fullmatrix
labels:
barry,david,lin,pat,russ
data:
0 1 1 1 0
1 0 0 0 1
1 0 0 1 0
1 0 1 0 1
0 1 0 1 0
                """
        data2 = """
dl n=5
format = fullmatrix
labels:
barry,david
lin,pat
russ
data:
0 1 1 1 0
1 0 0 0 1
1 0 0 1 0
1 0 1 0 1
0 1 0 1 0
        """
        data3 = """\
dl n=5
format = fullmatrix
labels embedded
data:
barry david lin pat russ
Barry 0 1 1 1 0
david 1 0 0 0 1
Lin 1 0 0 1 0
Pat 1 0 1 0 1
Russ 0 1 0 1 0
        """
        G = eg.MultiDiGraph()
        G.add_nodes_from(["russ", "barry", "lin", "pat", "david"])
        G.add_edges_from(
            [
                ("russ", "pat"),
                ("russ", "david"),
                ("barry", "lin"),
                ("barry", "pat"),
                ("barry", "david"),
                ("lin", "barry"),
                ("lin", "pat"),
                ("pat", "barry"),
                ("pat", "lin"),
                ("pat", "russ"),
                ("david", "barry"),
                ("david", "russ"),
            ]
        )
        G1 = eg.parse_ucinet(data1)
        G2 = eg.parse_ucinet(data2)
        G3 = eg.parse_ucinet(data3)
        assert sorted(G1.nodes) == sorted(G.nodes)
        assert sorted(G2.nodes) == sorted(G.nodes)
        assert sorted(G3.nodes) == sorted(G.nodes)
        assert sorted(e[:3] for e in G1.edges) == sorted(e[:3] for e in G.edges)
        assert sorted(e[:3] for e in G2.edges) == sorted(e[:3] for e in G.edges)
        assert sorted(e[:3] for e in G3.edges) == sorted(e[:3] for e in G.edges)
        # print [n for n in G.nodes]
        # print [e for e in G.edges]

    def test_parse_ucinet_nodelist1(self):
        data1 = """
DL n=4
format = nodelist1
data:
  1  3 2 1
  4  1 4
  2  2 4 1
        """
        data2 = """
DL n=4
format = nodelist1b
data:
  3  1 2 3
  3  1 2 4
  0
  2  1 4
        """
        G = eg.MultiDiGraph()
        G.add_nodes_from([0, 1, 2, 3])
        G.add_edges_from(
            [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 3), (3, 0), (3, 3)]
        )
        G1 = eg.parse_ucinet(data1)
        G2 = eg.parse_ucinet(data2)
        assert sorted(G1.nodes) == sorted(G.nodes)
        assert sorted(G2.nodes) == sorted(G.nodes)
        assert sorted(filterEdges(G1.edges)) == sorted(filterEdges(G.edges))
        assert sorted(filterEdges(G2.edges)) == sorted(filterEdges(G.edges))

    def test_parse_ucinet_nodelist1_labels(self):
        data1 = """
DL n=5
format = nodelist1
labels:
george, sally, jim, billy, jane
data:
1 2 3
2 3
4 1
5 3
        """
        data2 = """
DL n=5
format = nodelist1
labels embedded:
data:
george sally jim
sally jim
billy george
jane jim
        """
        G = eg.MultiDiGraph()
        G.add_nodes_from(["george", "sally", "jim", "billy", "jane"])
        G.add_edges_from(
            [
                ("billy", "george"),
                ("jane", "jim"),
                ("sally", "jim"),
                ("george", "jim"),
                ("george", "sally"),
            ]
        )
        G1 = eg.parse_ucinet(data1)
        G2 = eg.parse_ucinet(data2)
        assert sorted(G1.nodes) == sorted(G.nodes)
        assert sorted(G2.nodes) == sorted(G.nodes)
        assert sorted(G1.edges) == sorted(G.edges)
        assert sorted(G2.edges) == sorted(G.edges)

    def test_read_ucinet(self):
        fh = io.BytesIO()
        data = """
DL N = 5
Data:
0 1 1 1 1
1 0 1 0 0
1 1 0 0 1
1 0 0 0 0
1 0 1 0 0
        """
        Gin = eg.parse_ucinet(data)
        fh.write(data.encode("UTF-8"))
        fh.seek(0)
        Gout = eg.read_ucinet(fh)
        assert sorted(Gout.nodes) == sorted(Gin.nodes)
        assert sorted(e[:3] for e in Gout.edges) == sorted(e[:3] for e in Gin.edges)

    def test_write_ucinet(self):
        fh = io.BytesIO()
        data = """\
dl n=5 format=fullmatrix
data:
0 1 1 1 1
1 0 1 0 0
1 1 0 0 1
1 0 0 0 0
1 0 1 0 0
"""
        graph = eg.MultiDiGraph()
        graph.add_nodes_from([0, 1, 2, 3, 4])
        graph.add_edges_from(
            [
                (0, 1),
                (0, 2),
                (0, 3),
                (0, 4),
                (1, 0),
                (1, 2),
                (2, 0),
                (2, 1),
                (2, 4),
                (3, 0),
                (4, 0),
                (4, 2),
            ]
        )

        eg.write_ucinet(graph, fh)
        fh.seek(0)
        G = eg.parse_ucinet(fh.readlines())
        assert sorted(G.nodes) == sorted(graph.nodes)
        assert sorted(e[:3] for e in G.edges) == sorted(e[:3] for e in graph.edges)

    def test_parse_ucinet_edgelist1(self):
        data1 = """
DL n=5
format = edgelist1
labels:
george, sally, jim, billy, jane
data:
1 2
1 3
2 3
3 1
5 4
        """
        data2 = """
DL n=5
format = edgelist1
labels embedded:
data:
george sally
george jim
sally jim
jim george
jane billy
        """
        G = eg.MultiDiGraph()
        G.add_nodes_from(["george", "sally", "jim", "billy", "jane"])
        G.add_edges_from(
            [
                ("jim", "george"),
                ("jane", "billy"),
                ("sally", "jim"),
                ("george", "jim"),
                ("george", "sally"),
            ]
        )

        G1 = eg.parse_ucinet(data1)
        G2 = eg.parse_ucinet(data2)
        assert sorted(G1.nodes) == sorted(G.nodes)
        assert sorted(G2.nodes) == sorted(G.nodes)
        assert sorted(G1.edges) == sorted(G.edges)
        assert sorted(G2.edges) == sorted(G.edges)
