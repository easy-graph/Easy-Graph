"""Equality to the general Python view for dense, mixed and wide numeric inputs."""

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _prepared_graph as views
from easygraph.gpu._cooperative_cuda import UnsupportedInput


def _compare(graph, monkeypatch):
    actual = views.PreparedGraph(graph, views.DeviceViews(0))
    plain = views.PreparedGraph(graph, views.DeviceViews(0))
    for method, options in [
        ("edges", {}),
        ("csr", {}),
        ("csr", {"reverse": True}),
        ("csr", {"undirected": True}),
    ]:
        got = getattr(actual, method)("weight", **options)
        with monkeypatch.context() as patch:
            patch.setattr(views, "_native", lambda: None)
            expected = getattr(plain, method)("weight", **options)
        assert actual.labels == plain.labels == tuple(graph)
        for x, y in zip(got, expected):
            np.testing.assert_array_equal(x, y)
            assert x.dtype == y.dtype
    assert all(a is b for a, b in zip(actual._attrs, plain._attrs))


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize("extra", [False, True])
def test_numbering_matches_iteration(kind, dtype, extra, monkeypatch):
    n = 2153
    data = np.ndarray(
        (n, 3), dtype, buffer=bytearray(n * 3 * np.dtype(dtype).itemsize + 1), offset=1
    )
    a = np.arange(n)
    data[:, 0] = (a * 11 + 701) % n
    data[:, 1] = (a * 3 + 509) % n
    data[:, 2] = a % 13
    g = kind()
    g.add_weighted_edges_from(data)
    g.add_edge(701, 701, weight=np.float32(0.25))
    g.add_edge(701, 509, weight=np.float64(0.375))
    g.add_edge(43, 30)
    if extra:
        g.add_edge(np.uint64((1 << 64) - 1), -20, weight=np.int32(-1))
        g.add_edge(1 << 99, "label", weight=np.uint32(1))
        g.add_edge("label", np.int64(1), weight=np.uint64(2))
    _compare(g, monkeypatch)


@pytest.mark.parametrize(
    "value",
    [
        np.uint64(2**52 + 1),
        np.uint64(2**64 - 1),
        np.int64(-(2**52 + 1)),
        np.float16(0.5),
        2**120,
    ],
)
def test_no_lossy_conversion(value):
    g = eg.Graph()
    g.add_edge(0, 1, weight=value)
    state = views.PreparedGraph(g, views.DeviceViews(0))
    with pytest.raises(UnsupportedInput):
        state.edges("weight")
    assert state.edges()[2].tolist() == [1.0]


@pytest.mark.parametrize("reverse_order", [False, True])
@pytest.mark.parametrize("python", [False, True])
def test_inserted_mirror_never_replaces_existing_outgoing_cost(
    monkeypatch, reverse_order, python
):
    if python:
        monkeypatch.setattr(views, "_native", lambda: None)
    g = eg.DiGraph()
    g.add_nodes_from(range(3))
    g.add_edge(0, 2, weight=4)
    # Node 2 has both a direct 2->0 arc and the mirror of 0->2.
    edges = [(2, 1, 12), (2, 0, 19)]
    g.add_weighted_edges_from(edges[::-1] if reverse_order else edges)
    state = views.PreparedGraph(g, views.DeviceViews(0))
    row, col, weights = state.csr("weight", undirected=True)
    assert row.tolist() == [0, 1, 2, 4]
    assert col.tolist() == [2, 2, 0, 1]
    assert weights.tolist() == [4.0, 12.0, 19.0, 12.0]
    g.add_edge(2, 0, weight=27)
    state.refresh()
    assert state.csr("weight", undirected=True)[2].tolist() == [4.0, 12.0, 27.0, 12.0]
    assert weights[2] == 19.0


def test_unaligned_edit_columns_decline_native_patch():
    locate = getattr(views._native(), "_graph_edited_arcs", None)
    if locate is None:
        pytest.skip("optional host accelerator")
    ids = np.ndarray((1,), dtype=np.int64, buffer=bytearray(9), offset=1)
    ids[0] = 0
    aligned = np.zeros(1, dtype=np.int64)
    row = np.array([0, 1], dtype=np.int64)
    assert locate(row, aligned, ids, aligned, aligned, aligned, False) is None
