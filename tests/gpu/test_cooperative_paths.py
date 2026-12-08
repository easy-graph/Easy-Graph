"""Target projections, signed edges and exact negative-cycle semantics."""

import pytest


def branching_graph(eg):
    g = eg.DiGraph()
    g.add_nodes_from(("s", "a", "b", "c", "d", "alone"))
    for u, v in (("s", "a"), ("s", "b"), ("a", "c"), ("c", "b"), ("b", "d")):
        g.add_edge(u, v, cost=1)
    return g


def test_cpu_bfs_stops_at_first_target(monkeypatch):
    import easygraph as eg
    from easygraph import gpu

    gpu.disable()
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
    g = branching_graph(eg)
    assert eg.bfs(g, "s", target="a") == {"s": 0, "a": 1}
    assert eg.bfs(g, "s") == {"s": 0, "a": 1, "b": 1, "c": 2, "d": 2}


@pytest.fixture(params=(1, 2))
def gpu_count(request):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < request.param:
            pytest.skip("CUDA device count too low")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA driver unavailable")
    return request.param


@pytest.mark.gpu
def test_gpu_paths_keep_frontier_order_and_target_scope(gpu_count):
    import easygraph as eg
    from easygraph import gpu

    g = branching_graph(eg)
    gpu.enable(devices=range(gpu_count))
    try:
        assert eg.bfs(g, "s", target="a") == {"s": 0, "a": 1}
        assert eg.bfs(g, "s") == {"s": 0, "a": 1, "b": 1, "c": 2, "d": 2}
        g["s"]["a"]["cost"] = 0.0
        g["a"]["c"]["cost"] = 0.0
        assert eg.single_source_dijkstra(g, "s", weight="cost", target="c") == {
            "s": 0,
            "a": 0,
            "c": 0,
        }
        assert eg.multi_source_bellman_ford(
            g, ["s", "alone"], weight="cost", target="a"
        ) == {"s": {"a": 0}, "alone": {"alone": 0}}
        g.add_edge("b", "s", cost=-2)
        assert eg.multi_source_bellman_ford(g, ["alone"], weight="cost") == {
            "alone": {"alone": 0}
        }
        from easygraph.utils.exception import EasyGraphError

        with pytest.raises(EasyGraphError, match="Negative weight cycle"):
            eg.multi_source_bellman_ford(g, ["s"], weight="cost", target="alone")
    finally:
        gpu.disable()
