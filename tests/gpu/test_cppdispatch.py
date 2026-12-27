"""Numerical and lifetime contracts of the fixed CUDA workers."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest


pytestmark = pytest.mark.gpu
inf = np.inf


@pytest.fixture
def runtime():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_runtime_start"):
        pytest.skip("requires the CUDA extension")
    topology = cpp.cpp_egmgpu_probe_topology()
    devices = sorted(d["device_id"] for d in topology["devices"])[:2]
    if not topology["runtime_available"] or not devices:
        pytest.skip("no visible CUDA device")
    assert not cpp.cpp_egmgpu_runtime_status()["running"]
    cpp.cpp_egmgpu_runtime_start(devices)
    try:
        yield cpp, devices
    finally:
        cpp.cpp_egmgpu_runtime_shutdown(True)


def _graph(cpp, row, col, costs=None):
    return cpp.cpp_graph_from_csr_arrays(
        np.array(row, "i4"),
        np.array(col, "i4"),
        directed=True,
        weights=None if costs is None else np.array(costs, "f8"),
        weight_key="cost",
    )


def test_minimum_edges_and_settled_rows(runtime):
    cpp, devices = runtime
    row, col = [0, 2, 3, 4, 5, 5], [1, 3, 2, 3, 4]
    a = _graph(cpp, row, col, [1, 10, 1, 1, 1])
    b = _graph(cpp, row, col, [100] * 5)

    def rows(g, target=None):
        params = dict(sources=[0, 4], target=target, weight="cost")
        result = cpp.cpp_egmgpu_single_execute(g, "sssp", params, devices[0])
        assert result["values_dense"].shape == (10,)
        return result["values_dense"].reshape(2, 5)

    first = rows(a)
    np.testing.assert_array_equal(rows(b)[0], [0, 100, 200, 100, 200])
    np.testing.assert_array_equal(rows(a)[0], [0, 1, 2, 3, 4])
    # The direct cost 10 for vertex 3 is still tentative at vertex 2.
    np.testing.assert_array_equal(
        rows(a, 2), [[0, 1, 2, inf, inf], [inf, inf, inf, inf, 0]]
    )
    np.testing.assert_array_equal(first[0], [0, 1, 2, 3, 4])


def test_unsorted_neighbors_and_zero_cost_ties(runtime):
    cpp, devices = runtime
    g = _graph(cpp, [0, 2, 2, 3, 3, 3], [2, 1, 3], [1, 1, 0])

    def run(op, target, **params):
        result = cpp.cpp_egmgpu_single_execute(
            g, op, dict(params, target=target), devices[0]
        )
        return result["values_dense"]

    prefix = [0, inf, 1, inf, inf]
    np.testing.assert_array_equal(run("bfs", 2, source=np.int32(0)), prefix)
    np.testing.assert_array_equal(run("dijkstra", 2, source=0, weight="cost"), prefix)
    # Vertex 3 ties at one, but joins the queue after vertex 1.
    np.testing.assert_array_equal(
        run("sssp", 1, sources=[0, 1], weight="cost"),
        [0, 1, 1, inf, inf, inf, 0, inf, inf, inf],
    )
    np.testing.assert_array_equal(run("sssp", 2, sources=[0, 0]), prefix * 2)
    with pytest.warns(UserWarning, match="Source node") as warnings:
        mixed = run("sssp", 2, sources=[-1, 0, 9, 4])
    assert len(warnings) == 1
    np.testing.assert_array_equal(mixed, [inf] * 5 + prefix + [inf] * 9 + [0])
    with pytest.warns(UserWarning, match="Source node"):
        mixed = run("sssp", 2, sources=[0, 2**80, 0])
    np.testing.assert_array_equal(mixed, prefix + [inf] * 5 + prefix)
    for target in (9, 2**80):
        with pytest.warns(UserWarning, match="Target node"):
            np.testing.assert_array_equal(
                run("bfs", target, source=0), [0, 1, 1, 2, inf]
            )


@pytest.mark.parametrize("scan", ["0", "1"])
def test_unweighted_target_keeps_earlier_peers(runtime, monkeypatch, scan):
    cpp, devices = runtime
    monkeypatch.setenv("EASYGRAPH_GPU_BFS_SCAN_SMALL", scan)
    # Visit 2 before 1, so the second level is 5, 4, 3 in public order.
    g = _graph(cpp, [0, 2, 4, 5, 5, 5, 6, 6], [2, 1, 4, 3, 5, 6])
    params = dict(source=0, target=4)
    result = cpp.cpp_egmgpu_single_execute(g, "dijkstra", params, devices[0])
    np.testing.assert_array_equal(result["values_dense"], [0, 1, 1, inf, 2, 2, inf])


def test_path_cost_checks_require_a_valid_source(runtime):
    cpp, devices = runtime
    g = _graph(cpp, [0, 1, 1], [1], [-1])

    def run(op, **params):
        return cpp.cpp_egmgpu_single_execute(
            g, op, dict(params, weight="cost"), devices[0]
        )

    assert run("sssp", sources=[])["values_dense"].size == 0
    with pytest.warns(UserWarning, match="Source node"):
        np.testing.assert_array_equal(
            run("dijkstra", source=9)["values_dense"], [inf, inf]
        )
    with pytest.warns(UserWarning, match="Source node") as warnings:
        missing = run("sssp", sources=[9, -1])
    assert len(warnings) == 1 and missing["kernel_seconds"] == 0
    np.testing.assert_array_equal(missing["values_dense"], [inf] * 4)
    with pytest.warns(UserWarning, match="Source node"), pytest.raises(
        ValueError, match="nonnegative"
    ):
        run("sssp", sources=[9, 0])


def test_frozen_labels_follow_snapshot_adjacency(runtime):
    import easygraph as eg

    cpp, devices = runtime
    original = eg.DiGraph()
    original.add_edge("start", "red", cost=1)
    original.add_edge("start", "blue", cost=1)
    original.add_node("isolate")
    g = cpp.cpp_egmgpu_freeze_graph_snapshot(original)
    original.remove_node("start")
    start = g.node_index["start"]
    stop = g.node_index[next(iter(g.adj["start"]))]
    expected = np.full(4, inf)
    expected[start], expected[stop] = 0, 1
    for op, weight in [("bfs", None), ("dijkstra", "cost")]:
        params = dict(source=start, target=stop, weight=weight)
        got = cpp.cpp_egmgpu_single_execute(g, op, params, devices[0])
        np.testing.assert_array_equal(got["values_dense"], expected)


def test_bellman_ford_projects_only_reachable_targets(runtime):
    cpp, devices = runtime
    g = _graph(cpp, [0, 2, 3, 3, 3], [1, 2, 2], [2, 10, -1])
    params = dict(sources=[0, 3, 1], target=2, weight="cost")
    result = cpp.cpp_egmgpu_single_execute(g, "bellman_ford", params, devices[0])
    np.testing.assert_array_equal(
        result["values_dense"],
        [inf, inf, 1, inf, inf, inf, inf, 0, inf, inf, -1, inf],
    )
    with pytest.raises(ValueError, match="nonnegative"):
        cpp.cpp_egmgpu_single_execute(g, "sssp", params, devices[0])


def test_replicated_source_order_and_empty_rows(runtime):
    cpp, devices = runtime
    g = _graph(cpp, [0, 1, 2, 3, 3], [1, 2, 3])
    bc = cpp.cpp_egmgpu_replicated_betweenness
    cc = cpp.cpp_egmgpu_replicated_closeness
    sources = [2, 0, 1]
    scores = bc(g, sources, normalized=False, devices=devices[::-1])
    assert scores["devices_used"] == devices
    np.testing.assert_array_equal(scores["values_dense"], [0, 2, 2, 0])
    np.testing.assert_allclose(
        cc(g, sources, devices=devices)["values_dense"],
        [1 / 3, 1 / 2, 4 / 9],
        rtol=1e-14,
    )
    np.testing.assert_array_equal(bc(g, [])["values_dense"], [0, 0, 0, 0])
    assert cc(g, [])["values_dense"].size == 0


def test_triangle_upload_release_and_runtime_restart(runtime):
    cpp, devices = runtime
    row = np.array([0, 2, 4, 6, 6], "i4")
    col = np.array([1, 2, 0, 2, 0, 1], "i4")
    plan = cpp.cpp_egmgpu_prepare_triangle_count(row, col, len(devices))
    with ThreadPoolExecutor(2) as pool:
        uploads = list(pool.map(plan.upload, [devices, devices]))
    assert sorted(u["cache_hit"] for u in uploads) == [False, True]
    result = plan.query(devices)
    assert result["count"] == sum(r["count"] for r in result["per_rank"]) == 1
    plan.upload(devices[:1], serial=True)
    assert plan.query(devices[:1], serial=True)["count"] == 1
    plan.release()
    plan.release()
    for ids, serial in [(devices, False), (devices[:1], True)]:
        with pytest.raises(RuntimeError, match="upload"):
            plan.query(ids, serial=serial)
    assert not plan.upload(devices)["cache_hit"]
    if len(devices) > 1:
        with pytest.raises(ValueError, match="drain=True"):
            cpp.cpp_egmgpu_runtime_shutdown(False)
        assert cpp.cpp_egmgpu_runtime_ping() == devices
        assert plan.query(devices)["count"] == 1
    cpp.cpp_egmgpu_runtime_shutdown(len(devices) > 1)
    cpp.cpp_egmgpu_runtime_start(devices)
    assert not plan.upload(devices)["cache_hit"]
    assert plan.query(devices)["count"] == 1
