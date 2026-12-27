"""Input dispatch must preserve node identity, edge fields and import boundaries."""
import subprocess
import sys

from pathlib import Path

import pytest

import easygraph as eg


def test_small_edge_constructors_do_not_load_tabular_dependencies():
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import easygraph as eg
for kind in (eg.Graph, eg.DiGraph):
    rows = [("s", "t"), ("s", "v")]
    for source in (rows, tuple(rows), iter(rows), zip(*zip(*rows)), (r for r in rows)):
        graph = kind(source)
        assert list(graph.nodes) == ["s", "t", "v"]
        assert list(graph["s"]) == ["t", "v"]
assert not {"numpy", "pandas", "scipy", "torch"}.intersection(sys.modules)
"""
    subprocess.run(
        [
            sys.executable,
            "-ISB",
            "-c",
            script,
            str(Path(eg.__file__).resolve().parents[1]),
        ],
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_edge_frame_has_unambiguous_endpoints_even_when_square(kind):
    pd = pytest.importorskip("pandas")
    for rows in (0, 1, 2, 4):
        table = pd.DataFrame({"source": ["x"] * rows, "target": list(range(rows))})
        graph = kind(table)
        assert graph.number_of_edges() == rows
        assert list(graph.nodes) == (["x", *range(rows)] if rows else [])
    weighted = pd.DataFrame(
        {"source": [8, 8, 7], "target": [7, 6, 7], "cost": [0.5, 0.25, 1.0]}
    )
    graph = kind(weighted)
    assert list(graph[8]) == [7, 6]
    assert graph[8][7] == {"cost": 0.5}
    assert graph[7][7] == {"cost": 1.0}
    # The column name alone is not evidence of a graph-like object.
    weighted["adj"] = ["x", "y", "z"]
    assert kind(weighted)[8][7]["adj"] == "x"


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph])
def test_dataframe_adjacency_uses_real_labels_in_the_receiving_graph(kind):
    pd = pytest.importorskip("pandas")
    # Reversed columns, a self-loop and an isolate. Matching index and
    # column labels take precedence over the two reserved column names.
    labels = ["source", "target", "third"]
    frame = pd.DataFrame(
        [[0, 4, 2], [0, 0, 4], [0, 0, 0]],
        columns=labels[::-1],
        index=labels,
    )
    target = kind()
    assert eg.from_pandas_adjacency(frame, create_using=target) is target
    for g in (kind(frame), target):
        assert list(g.nodes) == labels
        assert not g["third"]
        a, b = g["source"]["target"], g["source"]["source"]
        if g.is_multigraph():
            assert len(a) == len(b) == 1
            a, b = a[0], b[0]
        assert a["weight"] == 4 and b["weight"] == 2
    pair = pd.DataFrame([[0, 1], [1, 0]], index=labels[:2], columns=labels[:2])
    assert list(kind(pair).nodes) == labels[:2]


@pytest.mark.parametrize("kind", [eg.MultiGraph, eg.MultiDiGraph])
def test_explicit_parallel_edge_keys_without_extra_fields(kind):
    pd = pytest.importorskip("pandas")
    table = pd.DataFrame(
        {"source": ["x", "x"], "target": [2, 2], "eid": ["out", "back"]}
    )
    graph = eg.from_pandas_edgelist(table, edge_key="eid", create_using=kind)
    assert list(graph["x"][2]) == ["out", "back"]
    assert graph["x"][2]["out"] == {}
    with pytest.raises(eg.EasyGraphError, match="Invalid edge_key"):
        eg.from_pandas_edgelist(table, edge_key="missing", create_using=kind)


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("attributes", [None, "cost", ["flag", "cost"], True])
def test_frame_batches_keep_integer_ids_and_live_fields(kind, attributes):
    pd = pytest.importorskip("pandas")
    n = 8201
    first = 2**55
    end = first + 1
    target = list(range(n))
    target[0] = target[4095] = target[4096] = target[-1] = end
    df = pd.DataFrame(
        {
            "source": [first] * n,
            "target": target,
            "flag": [False] * (n - 1) + [True],
            "cost": [i / 4 for i in range(n)],
        }
    )
    g = eg.from_pandas_edgelist(df, edge_attr=attributes, create_using=kind)
    assert list(g.nodes) == [first, *dict.fromkeys(target)]
    assert list(g[first]) == list(dict.fromkeys(target))
    assert g.number_of_edges() == n - 3
    edge = g[first][end]
    assert ((g.pred if g.is_directed() else g.adj)[end][first]) is edge
    if attributes is None:
        assert edge == {}
    else:
        assert edge["cost"] == (n - 1) / 4
        if attributes != "cost":
            assert edge["flag"] is True
    before = g.degree("cost")[first]
    edge["cost"] = edge.get("cost", 1) + 3
    assert g.degree("cost")[first] == before + 3


def test_numpy_adjacency_still_dispatches_to_the_array_converter():
    np = pytest.importorskip("numpy")

    class Array(np.ndarray):
        pass

    a = np.array([[0, 2, 0], [1, 0, 0], [0, 0, 0]]).view(Array)
    graph = eg.DiGraph(a)
    assert list(graph.nodes) == [0, 1, 2]
    assert graph[0][1] == {"weight": 2}
    assert graph[1][0] == {"weight": 1}
    assert not graph[2]
    with pytest.raises(eg.EasyGraphError, match="numpy matrix"):
        eg.Graph(np.ones((3, 2)))
