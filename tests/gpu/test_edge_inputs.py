"""Batched edge-list and matrix inputs must preserve the public mutable graph."""

import gc
import io
import weakref

import numpy as np
import pytest

import easygraph as eg

from easygraph.classes import _native_graphs


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("dtype", ["i4", "u4", "i8", ">i8", "u8"])
@pytest.mark.parametrize("weighted", [False, True])
def test_strided_matrix_and_append(kind, dtype, weighted):
    g = kind()
    g.add_edge(1, 2, cost=-1)
    holder = g[1][2]
    data = np.zeros((16641, 6), dtype=dtype)
    matrix = data[::-2, 1::2]
    matrix[:, 0] = np.arange(len(matrix)) % 31
    matrix[:, 1] = matrix[:, 0] + 1
    matrix[:, 2] = np.arange(len(matrix))
    matrix[-2] = [5, 5, 0]
    matrix[-1] = [1, 2, 9]
    matrix.flags.writeable = False
    if weighted:
        g.add_weighted_edges_from(matrix, weight="cost", active=True)
    else:
        g.add_edges_from(matrix[:, :2], active=True)
    assert g[1][2] is holder and holder["active"]
    assert holder["cost"] == (9 if weighted else -1)
    if weighted:
        assert type(holder["cost"]) is np.dtype(dtype).type
    labels = list(g)
    assert labels[:3] == [1, 2, 0] and type(labels[2]) is np.dtype(dtype).type
    assert g[5][5]["active"]
    if g.is_directed():
        assert g.pred[2][1] is holder and not g.has_edge(2, 1)
    else:
        assert g[2][1] is holder and g._raw_selfloop_dict[5] is g[5][5]
    before = g.degree(weight="cost")[1]
    holder["cost"] += 2
    assert g.degree(weight="cost")[1] == before + 2


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_append_can_resume_at_first_unusual_edge(kind):
    g = kind()
    g.add_edge(0, 1, tag=7)
    first = g[0][1]
    both = ("not", "numeric")
    g.add_edges_from(
        [(0, 1, {"cost": i}) for i in range(1025)] + [(3, both), [both, 4], (5, 5)],
        active=True,
    )
    assert first == {"cost": 1024, "tag": 7, "active": True}
    assert g[0][1] is first and list(g) == [0, 1, 3, both, 4, 5]
    assert g[5][5] == {"active": True}
    with pytest.raises((TypeError, ValueError)):
        g.add_weighted_edges_from([(7, 8, 1)] * 1024 + [(9, 10), (81, 82, 2)])
    assert g[7][8]["weight"] == 1 and 81 not in g


@pytest.mark.parametrize("delimiter", [None, ",", "::", "\t"])
@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_long_weighted_edge_file_preserves_comments_types_and_missing_rows(
    delimiter, kind
):
    sep = delimiter or " "
    group = [
        sep.join([str(i % 19), str((i + 1) % 19), str(i)]) + " # note\r\n"
        for i in range(1031)
    ]
    extra = [
        sep.join(parts) + "\n"
        for parts in [
            ("１", "+2", "3.75"),
            ("3", "3", "1_0.25"),
            ("-2", "2", "2e3"),
            ("3", "3"),
            ("1", "2", "5.5"),
        ]
    ]
    stream = io.BytesIO(("".join(group * 17 + extra)).encode())
    g = eg.read_weighted_edgelist(
        stream, delimiter=delimiter, create_using=kind, nodetype=int
    )
    assert list(g) == [*range(19), -2]
    assert (
        g[1][2] == {"weight": 5.5}
        and g[3][3]["weight"] == 10.25
        and g[-2][2]["weight"] == 2000
    )
    assert all(type(u) is int for u in g)
    assert type(g[1][2]["weight"]) is float


def test_native_tokenizer_hands_back_bad_row_without_lookahead():
    read = getattr(_native_graphs._cpp, "_graph_read_lines", None)
    if read is None:
        pytest.skip("optional host extension")
    for bad in ("one 2 8", "2 3 bad", "4 5", "6 7 8 9", None):
        tail = iter(["# comment\n", " id-only ", "1  2 1.5", bad, "7 8 9"])
        rows, pending = read(tail, "#", None, True, True, False)
        assert rows == [(1, 2, 1.5)] and pending == (bad,) and next(tail) == "7 8 9"
    malformed = iter(["1 2 8"] * 1100 + ["2 4 nope", "6 7 8"])
    with pytest.raises(TypeError, match="Failed to convert weight"):
        eg.parse_edgelist(malformed, nodetype=int, data=(("weight", float),))
    assert next(malformed) == "6 7 8"


def test_attributes_and_arbitrary_line_hooks_after_numeric_block():
    class Line(str):
        def split(self, *a, **k):
            raise AssertionError("unexpected split of unstripped row")

    g = eg.parse_edgelist(
        ["1 2"] * 1234 + ["3 4 {'a':3}", "1 2 {'b':7}", Line("4 3")], nodetype=int
    )
    assert g[3][4] == {"a": 3} and g[1][2] == {"b": 7}
    # The caller's conversion hook still runs in original order.
    seen = []

    def cast(x):
        seen.append(x)
        return x

    g = eg.parse_edgelist(["u v"] * 1056, nodetype=cast, data=False)
    assert seen == ["u", "v"] * 1056 and g.has_edge("u", "v")


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("dtype", [int, np.int64])
def test_saved_edge_does_not_keep_ordinary_graph_alive(kind, dtype):
    graph = kind()
    rows = [(k, k + 1, 7) for k in range(1536)]
    graph.add_weighted_edges_from(
        rows if dtype is int else np.asarray(rows, dtype=dtype)
    )
    holder = graph[1][2]
    ref = weakref.ref(graph)
    previous = graph.degree("weight")[1]
    holder["weight"] = 11
    assert graph.degree("weight")[1] == previous + 4
    del graph
    gc.collect()
    assert ref() is None
    holder["weight"] = 12
    assert holder["weight"] == 12


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_large_matrix_stops_before_custom_mapping(kind):
    class Mapping(dict):
        def update(self, *args, **kwargs):
            events.append(("update", len(self)))
            super().update(*args, **kwargs)

        def __setitem__(self, key, value):
            events.append((key, value))
            super().__setitem__(key, value)

    events = []
    graph = kind()
    graph.add_edge(1, 2, cost=8)
    graph.add_edge(6, 7, cost=7)
    held = graph[1][2]
    custom = Mapping(graph[6][7])
    graph._adj[6][7] = custom
    (graph._pred if graph.is_directed() else graph._adj)[7][6] = custom
    matrix = np.full((8500, 3), (1, 2, 5), dtype=">f8")
    matrix[-3:] = [(6, 7, -0.0), (3, 3, 0.25), (2, 8, 8)]
    graph.add_weighted_edges_from(matrix, weight="cost", ok=True)
    assert graph[1][2] is held and held == {"cost": 5, "ok": True}
    assert graph[6][7] is custom and custom == {"cost": 0, "ok": True}
    assert np.signbit(custom["cost"]) and any(k == "update" for k, _ in events)
    assert graph[3][3]["cost"] == 0.25 and graph[2][8]["cost"] == 8
    assert list(graph) == [1, 2, 6, 7, 3, 8]


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_matrix_appends_keep_distinct_nan_keys(kind):
    graph = kind()
    graph.add_edge(8, 9)
    matrix = np.full((8390, 3), (1, 2, 4.5), dtype="f4")
    matrix[-4:] = [(1, np.nan, 0), (1, np.nan, 1), (3, 5, 0.0), (5, 6, -0.0)]
    graph.add_weighted_edges_from(matrix)
    assert sum(np.isnan(key) for key in graph[1]) == 2
    assert not np.signbit(graph[3][5]["weight"])
    assert np.signbit(graph[5][6]["weight"])


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("dtype", [">i2", "<u8", ">f4", "<f8"])
def test_matrix_prefix_can_reuse_existing_scalar_keys(kind, dtype):
    data = np.empty((2, 8311, 3), dtype=dtype)
    data[:, :, 0] = np.arange(8311) % 23
    data[:, :, 1] = (data[:, :, 0] + 2) % 23
    data[:, :, 2] = 1
    data[1, -2:] = [(1, 3, 9), (3, 3, 5)]
    graph = kind()
    graph.add_weighted_edges_from(data[0])
    held = graph[1][3]
    graph.add_weighted_edges_from(data[1])
    assert graph[1][3] is held and held["weight"] == 9
    assert list(graph)[:4] == [0, 2, 1, 3] and len(graph) == 23
    assert all(type(x) is data.dtype.type for x in graph)
    assert type(held["weight"]) is data.dtype.type
    assert graph[3][3]["weight"] == 5
    if graph.is_directed():
        assert graph.pred[3][1] is held
    else:
        assert graph[3][1] is held and graph._raw_selfloop_dict[3] is graph[3][3]
