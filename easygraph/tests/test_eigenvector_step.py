import sys

from math import hypot
from math import sqrt
from types import SimpleNamespace

import pytest

import easygraph as eg

from easygraph.classes._native_graphs import _cpp


directed = [eg.DiGraph]
if hasattr(_cpp, "DiGraph"):
    directed.append(eg.DiGraphC)


def test_partial_start_with_ordered_legacy_extension(monkeypatch):
    def legacy_step(graph, *, nstart, **kwargs):
        # Older extensions used 1/n for nodes absent from nstart.
        a, b = (nstart.get(node, 1 / len(graph)) for node in graph)
        length = hypot(a, b)
        return dict(zip(graph, (b / length, a / length)))

    graph = eg.Graph()
    graph.add_edge("A", 7)
    graph.cflag = 1
    legacy = SimpleNamespace(cpp_eigenvector_centrality=legacy_step)
    monkeypatch.setitem(sys.modules, "cpp_easygraph", legacy)
    start = {"A": 2}
    result = eg.eigenvector_centrality(graph, max_iter=1, tol=2, nstart=start)
    assert list(result) == ["A", 7]
    assert result == pytest.approx({"A": 1 / sqrt(5), 7: 2 / sqrt(5)})
    assert start == {"A": 2}


@pytest.mark.parametrize("kind", directed)
def test_zero_product_with_self_loop(kind):
    graph = kind()
    graph.add_edges_from([(0, 0), (0, 1)])
    with pytest.raises(eg.EasyGraphError, match="converge"):
        eg.eigenvector_centrality(graph, nstart={0: 0, 1: 1})
    scores = eg.eigenvector_centrality(graph, nstart={0: 1, 1: 0})
    assert scores == pytest.approx({0: 1 / sqrt(2), 1: 1 / sqrt(2)})


@pytest.mark.parametrize("kind", directed)
def test_signed_zero_product_with_positive_start(kind):
    graph = kind()
    tiny = 2.0**-48  # Exact cancellation even with fused multiply-add.
    graph.add_edge(0, 1, weight=-tiny)
    graph.add_edge(1, 0, weight=0)
    start = {0: 1, 1: 1}
    # The nonzero edge alone leads to a sink. With the loop, the two
    # incoming contributions cancel even though there is a nonzero cycle.
    scores = eg.eigenvector_centrality(graph, nstart=start, weight="weight")
    assert scores == {0: 0, 1: 1}
    graph.add_edge(1, 1, weight=tiny)
    with pytest.raises(eg.EasyGraphError, match="converge"):
        eg.eigenvector_centrality(graph, nstart=start, weight="weight")


@pytest.mark.parametrize("kind", directed)
def test_zero_product_after_a_step(kind):
    graph = kind()
    graph.add_edge("source", 1, strength=1e-14)
    graph.add_edge(1, "source", strength=0)
    start = {"source": 1, 1: 0}
    scores = eg.eigenvector_centrality(graph, nstart=start, weight="strength")
    assert scores == {"source": 0, 1: 1}
    graph.add_edges_from([("a", "b"), ("b", "a")])
    start.update({"a": 0, "b": 0})
    step = eg.eigenvector_centrality(
        graph, nstart=start, weight="strength", max_iter=1, tol=2
    )
    assert step == {"source": 0, 1: 1, "a": 0, "b": 0}
    with pytest.raises(eg.EasyGraphError, match="converge"):
        eg.eigenvector_centrality(graph, nstart=start, weight="strength")
