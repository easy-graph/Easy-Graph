"""Regression cases that distinguish directed/weighted CUDA semantics."""

import networkx as nx
import numpy as np
import pytest


@pytest.fixture(params=[1, 2])
def backend(request):
    cupy = pytest.importorskip("cupy")
    try:
        available = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        available = 0
    if available < request.param:
        pytest.skip(f"requires {request.param} visible CUDA devices")
    import easygraph as eg
    from easygraph import gpu

    gpu.enable(devices=range(request.param))
    try:
        yield eg
    finally:
        gpu.disable()


@pytest.mark.gpu
def test_directed_reciprocal_weights_and_core(backend):
    eg = backend
    edges = [
        ("a", "b", 1.25),
        ("b", "a", -0.75),
        ("b", "c", 2.25),
        ("c", "a", 0.25),
        ("d", "e", 1.0),
        ("e", "d", 3.5),
        ("a", "d", -0.5),
        ("f", "d", 1.0),
    ]
    g, ref = eg.DiGraph(), nx.DiGraph()
    for target in (g, ref):
        target.add_nodes_from(["e", "a", "isolated", "b", "d", "f", "c"])
        for u, v, w in edges:
            target.add_edge(u, v, cost=w)
    expected = nx.clustering(ref, weight="cost")
    actual = eg.clustering(g, weight="cost")
    assert actual.keys() == expected.keys()
    np.testing.assert_allclose([actual[v] for v in ref], [expected[v] for v in ref])
    assert eg.clustering(g, nodes="a", weight="cost") == pytest.approx(expected["a"])
    assert list(eg.clustering(g, nodes=["f", "a", "missing"])) == ["f", "a"]
    assert eg.k_core(g) == [nx.core_number(ref)[v] for v in g]
    assert {frozenset(c) for c in eg.strongly_connected_components(g)} == {
        frozenset(c) for c in nx.strongly_connected_components(ref)
    }
    g["b"]["a"]["cost"] = 4.0
    ref["b"]["a"]["cost"] = 4.0
    assert eg.clustering(g, nodes="a", weight="cost") == pytest.approx(
        nx.clustering(ref, nodes="a", weight="cost")
    )


@pytest.mark.gpu
@pytest.mark.parametrize("algorithm", ["kruskal", "prim", "boruvka"])
def test_spanning_forest_ties_attributes_and_nan(backend, algorithm):
    eg = backend
    g = eg.Graph()
    g.add_nodes_from([7, 11, "alone", "four", 2])
    for u, v, w in [(7, 11, 1.25), (11, 2, 1.25), (2, 7, -0.5), (7, "four", np.nan)]:
        g.add_edge(u, v, cost=w, description=f"{u}-{v}")
    with pytest.raises(ValueError, match="NaN"):
        eg.minimum_spanning_tree(g, weight="cost", algorithm=algorithm)
    result = eg.minimum_spanning_tree(
        g, weight="cost", algorithm=algorithm, ignore_nan=True
    )
    assert set(result.nodes) == set(g.nodes)
    assert len(result.edges) == 2
    assert sum(data["cost"] for _, _, data in result.edges) == pytest.approx(0.75)
    assert all(data == g[u][v] for u, v, data in result.edges)


@pytest.mark.gpu
def test_competing_minimum_edges_on_distinct_shards(backend):
    g = backend.Graph()
    g.add_nodes_from(range(5))
    for u, v, w in [
        (0, 1, 8),
        (0, 2, 1),
        (0, 3, 8),
        (0, 4, 5),
        (1, 2, 8),
        (1, 3, 3),
        (1, 4, 3),
        (2, 3, 5),
        (2, 4, 2),
        (3, 4, 7),
    ]:
        g.add_edge(u, v, weight=w)
    result = backend.minimum_spanning_tree(g)
    assert len(result.edges) == 4
    assert sum(data["weight"] for _, _, data in result.edges) == 9


@pytest.mark.gpu
def test_weighted_hub_segments_preserve_triangles(backend):
    # The hub's adjacency exceeds one work segment. The other vertices use
    # the ordinary one-warp path, with mixed reciprocal and one-way arcs.
    g, ref = backend.DiGraph(), nx.DiGraph()
    for graph in (g, ref):
        graph.add_nodes_from(range(602))
        for i in range(1, 602):
            graph.add_edge(0, i, cost=1.5)
            graph.add_edge(i, 1 + i % 601, cost=-0.25 if i % 4 else 0.75)
            if i % 3 == 0:
                graph.add_edge(i, 0, cost=0.875)
    expected = nx.clustering(ref, weight="cost")
    actual = backend.clustering(g, weight="cost")
    np.testing.assert_allclose(
        [actual[v] for v in ref], [expected[v] for v in ref], rtol=1e-12, atol=1e-14
    )
