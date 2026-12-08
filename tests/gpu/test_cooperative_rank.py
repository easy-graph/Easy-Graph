"""Independent convergence and one-step checks for both rank exchange paths."""

import numpy as np
import pytest


@pytest.mark.parametrize("count,stage", [(1, False), (2, False), (2, True)])
def test_pagerank_owns_state_across_epochs(monkeypatch, count, stage):
    cp = pytest.importorskip("cupy")
    nx = pytest.importorskip("networkx")
    try:
        if cp.cuda.runtime.getDeviceCount() < count:
            pytest.skip("requires the requested number of CUDA devices")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("requires a CUDA driver")
    import easygraph as eg
    from easygraph.gpu import _cooperative_rank as rank

    if stage:
        monkeypatch.setattr(rank, "can_read_peers", lambda pid, devices: False)
    g, model = eg.DiGraph(), nx.DiGraph()
    nodes = ["src", 7, ("bridge", 3), "sink", "isolated", "zero"]
    for graph in (g, model):
        graph.add_nodes_from(nodes)
        graph.add_edge("src", 7, cost=2.5)
        graph.add_edge("src", ("bridge", 3), cost=1.25)
        graph.add_edge(7, "sink", cost=3)
        graph.add_edge(("bridge", 3), "src", cost=2)
        graph.add_edge("zero", "src", cost=0)
    eg.gpu.enable(devices=tuple(range(count)))
    try:
        for weight in (None, "cost"):
            alpha = 0.91
            actual = eg.pagerank(g, alpha=alpha, weight=weight, max_iter=500, tol=1e-13)
            expected = nx.pagerank(
                model, alpha=alpha, weight=weight, max_iter=500, tol=1e-13
            )
            assert tuple(actual) == tuple(g.nodes)
            np.testing.assert_allclose(
                list(actual.values()), [expected[v] for v in nodes], rtol=0, atol=1e-12
            )
            # One transition from a uniform initial vector must respect max_iter
            # even when the stopping tolerance requests more iterations.
            first = np.full(len(nodes), (1 - alpha) / len(nodes))
            for source in nodes:
                arcs = [
                    (target, model[source][target].get(weight, 1) if weight else 1)
                    for target in model[source]
                ]
                total = sum(value for _, value in arcs)
                if total == 0:
                    first += alpha / len(nodes) ** 2
                else:
                    for target, value in arcs:
                        first[nodes.index(target)] += (
                            alpha * value / (len(nodes) * total)
                        )
            single = eg.pagerank(g, alpha=alpha, weight=weight, max_iter=1, tol=0)
            np.testing.assert_allclose(list(single.values()), first, rtol=0, atol=1e-14)
            assert eg.gpu.last_execution()["backend"] == "cooperative"
    finally:
        eg.gpu.disable()


@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("scale", [1e-16, np.nextafter(0., 1.), np.finfo(float).max])
def test_pagerank_preserves_weight_scale(gpu, scale):
    import easygraph as eg
    import networkx as nx

    if gpu:
        cp = pytest.importorskip("cupy")
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip("requires one CUDA device")
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip("requires a CUDA driver")
        eg.gpu.enable(devices=(0,))
    else:
        eg.gpu.disable()
    try:
        g, unit = eg.DiGraph(), nx.DiGraph()
        for graph, value in ((g, float(scale)), (unit, 1.0)):
            graph.add_edge("start", "end", cost=value)
            graph.add_edge("start", "start", cost=value)
            graph.add_edge("zero", "start", cost=0.0)
            graph.add_node("isolate")
        expected = nx.pagerank(unit, weight="cost", tol=1e-14)
        nodes = tuple(g.nodes)
        for kwargs in ({}, {"tol": 1e-13, "max_iter": 300}):
            actual = eg.pagerank(g, weight="cost", **kwargs)
            np.testing.assert_allclose(
                [actual[v] for v in nodes], [expected[v] for v in nodes],
                rtol=0, atol=1e-6 if not kwargs else 1e-12,
            )
            if gpu:
                assert eg.gpu.last_execution()["backend"] == "cooperative"
    finally:
        eg.gpu.disable()
