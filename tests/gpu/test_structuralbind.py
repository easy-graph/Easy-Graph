"""Structural-hole selection order, native shard ownership and validation."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest


# 3 <-> 0 -> 4, 1 <-> 2, and isolate 5. At 0 the two independent
# contacts have strengths 2 and 1, hence constraint shares 4/5 and 1/5.
_ROW = np.array([0, 2, 3, 4, 5, 5, 5], dtype=np.int32)
_COL = np.array([3, 4, 2, 1, 0], dtype=np.int32)
_REQUEST = [4, 0, 5, 4, 1, 3, 0]
_ORDER = [4, 0, 5, 1, 3]
_METRICS = ["effective_size", "efficiency", "constraint", "hierarchy"]
_ALL = np.array(
    [
        [2, 1, 1, 1, 1, np.nan],
        [2 / 3, 0.5, 0.5, 0.5, 1, np.nan],
        [5 / 9, 1, 1, 1, 1, np.nan],
        [1 + 0.8 * np.log2(0.8) + 0.2 * np.log2(0.2), 0, 0, 0, 0, 0],
    ]
)
_EXPECTED = _ALL[:, _ORDER]


@pytest.fixture
def labeled_graph():
    import easygraph as eg

    # Distinct efficiencies for 7 (reciprocal tie) and "7" (one-way tie).
    labels = [("center", 0), 7, "peer", 1 << 40, "7", "alone"]
    graph = eg.DiGraph()
    graph.add_nodes_from(labels)
    for u, v in [(0, 3), (3, 0), (0, 4), (1, 2), (2, 1)]:
        graph.add_edge(labels[u], labels[v])
    return graph


def _check_public_selection(graph, metric, expected):
    requested = ["7", "absent", ("center", 0), "alone", "7", 7, 1 << 40, ("center", 0)]
    keys = ["7", "absent", ("center", 0), "alone", 7, 1 << 40]
    with pytest.warns(UserWarning, match="absent"):
        scores = metric(graph, nodes=iter(requested))
    assert list(scores) == keys
    assert list(map(type, scores)) == list(map(type, keys))
    np.testing.assert_allclose(
        list(scores.values()), np.insert(expected, 1, np.nan), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("name,expected", list(zip(_METRICS, _EXPECTED)))
def test_public_selection_keeps_labels_and_warns_for_missing_nodes(
    labeled_graph, name, expected
):
    import easygraph as eg

    from easygraph._gpu_context import call_without_gpu

    call_without_gpu(
        lambda: _check_public_selection(labeled_graph, getattr(eg, name), expected)
    )


@pytest.fixture(scope="module")
def native_devices():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_runtime_status"):
        pytest.skip("requires the CUDA-native extension")
    status = cpp.cpp_egmgpu_runtime_status()
    if status["running"]:
        return cpp, status["device_ids"][:2]
    devices = cpp.cpp_egmgpu_probe_topology()["devices"][:2]
    if not devices:
        pytest.skip("requires a visible CUDA device")
    return cpp, [d["device_id"] for d in devices]


@pytest.mark.gpu
def test_public_efficiency_borrows_native_session(
    labeled_graph, native_devices, monkeypatch
):
    import easygraph as eg

    cpp, devices = native_devices
    pytest.importorskip("cupy")
    if cpp.cpp_egmgpu_runtime_status()["running"]:
        pytest.skip("Session.native requires exclusive runtime ownership")
    native = cpp.cpp_egmgpu_replicated_efficiency
    calls = []

    def observe(*args, **kwargs):
        result = native(*args, **kwargs)
        calls.append(result["devices_used"])
        return result

    monkeypatch.setattr(cpp, "cpp_egmgpu_replicated_efficiency", observe)
    snapshot = eg.gpu.prepare(labeled_graph, devices=devices)
    with eg.gpu.Session.native({"ego": snapshot}, devices=devices), eg.gpu.use(devices):
        _check_public_selection(labeled_graph, eg.efficiency, _EXPECTED[1])
        assert calls == [devices]
        graph = labeled_graph.cpp()
        for metric, scores in zip(
            (eg.effective_size, eg.efficiency, eg.constraint), _ALL
        ):
            with pytest.warns(UserWarning, match="absent"):
                rows = metric(graph, nodes=[7, "absent", "7", 7, ("center", 0)])
            np.testing.assert_allclose(
                rows, [scores[1], np.nan, scores[4], scores[1], scores[0]], rtol=1e-12
            )
        assert calls == [devices, devices]


@pytest.fixture
def runtime(native_devices):
    cpp, devices = native_devices
    active = cpp.cpp_egmgpu_runtime_status()["running"]
    if not active:
        cpp.cpp_egmgpu_runtime_start(devices)
    try:
        yield cpp, devices
    finally:
        if not active:
            cpp.cpp_egmgpu_runtime_shutdown()


@pytest.mark.gpu
def test_partitioned_metric_rows_and_ownership(runtime):
    cpp, devices = runtime
    graph = cpp.cpp_egmgpu_prepare_csr(_ROW, _COL, None, devices, "ego", True)
    fused = cpp.cpp_egmgpu_partitioned_ego_metrics
    dense = fused(graph, iter(_REQUEST), result_format="dense")
    assert "values" not in dense and dense["metric_names"] == _METRICS
    np.testing.assert_array_equal(dense["nodes_dense"], _ORDER)
    assert dense["nodes_dense"].dtype == np.uint64
    values = dense["values_dense"]
    assert values.flags.c_contiguous and values.dtype == np.float64
    assert values.shape == (4, len(_ORDER))
    np.testing.assert_allclose(values, _EXPECTED, rtol=1e-12, atol=1e-12)

    plain = fused(graph, _REQUEST)
    assert "values_dense" not in plain and "nodes_dense" not in plain
    diag = fused(graph, _REQUEST, return_diagnostics=True)
    assert diag["result_gather_bytes"] == _EXPECTED.nbytes
    assert [d["selected_node_count"] for d in diag["per_device"]] == (
        [2, 3] if len(devices) == 2 else [5]
    )
    values.fill(-1)
    np.testing.assert_allclose(diag["values_dense"], _EXPECTED, rtol=1e-12, atol=1e-12)
    for name, expected in zip(_METRICS, _EXPECTED):
        single = getattr(cpp, "cpp_egmgpu_partitioned_" + name)
        result = single(graph, _REQUEST, result_format="dense")
        assert result["values_dense"].shape == (len(_ORDER),)
        np.testing.assert_allclose(
            result["values_dense"], expected, rtol=1e-12, atol=1e-12
        )
        for output in (plain, diag):
            row = output["values"][name]
            assert list(row) == _ORDER
            np.testing.assert_allclose(
                list(row.values()), expected, rtol=1e-12, atol=1e-12
            )
    empty = fused(graph, [], return_diagnostics=True)
    assert empty["values_dense"].shape == (4, 0)
    assert empty["kernel_launches"] == empty["result_gather_bytes"] == 0
    assert empty["values"] == {name: {} for name in _METRICS}
    efficiency = cpp.cpp_egmgpu_partitioned_efficiency
    assert efficiency(graph, [], result_format="dense")["values_dense"].shape == (0,)
    assert efficiency(graph, 3)["values"] == {3: 0.5}
    all_nodes = efficiency(graph, result_format="dense")
    np.testing.assert_array_equal(all_nodes["nodes_dense"], np.arange(6))
    np.testing.assert_allclose(all_nodes["values_dense"], _ALL[1], rtol=1e-12)
    full = fused(graph, return_diagnostics=True)
    assert full["selection_upload_count"] == full["result_gather_count"] == len(devices)
    assert full["selection_upload_bytes"] == 6 * np.dtype(np.int32).itemsize
    assert full["result_gather_bytes"] == _ALL.nbytes
    np.testing.assert_array_equal(full["nodes_dense"], np.arange(6))
    np.testing.assert_allclose(full["values_dense"], _ALL, rtol=1e-12, atol=1e-12)
    for name, expected in zip(_METRICS, _ALL):
        row = full["values"][name]
        assert list(row) == list(range(6))
        np.testing.assert_allclose(list(row.values()), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_partitioned_input_errors_preserve_python_exceptions(runtime):
    cpp, devices = runtime
    graph = cpp.cpp_egmgpu_prepare_csr(_ROW, _COL, None, devices, "errors", True)
    failure = LookupError("node iterator stopped")

    def broken():
        yield 0
        raise failure

    for name in _METRICS + ["ego_metrics"]:
        run = getattr(cpp, "cpp_egmgpu_partitioned_" + name)
        with pytest.raises(ValueError, match="result_format"):
            run(graph, result_format="unknown")
        with pytest.raises(KeyError, match="outside"):
            run(graph, [-1])
        with pytest.raises(LookupError) as caught:
            run(graph, broken())
        assert caught.value is failure


def _replicated_snapshots(cpp):
    projection = dict(
        unique_edge_count=3,
        degree=np.array([2, 1, 1, 1, 1, 0], np.int32),
        lower_V=np.array([0, 2, 3, 3, 3, 3, 3], np.int32),
        lower_E=np.array([3, 4, 2], np.int32),
        upper_V=np.array([0, 0, 0, 1, 2, 3, 3], np.int32),
        upper_E=np.array([1, 0, 0], np.int32),
        forward_V=np.array([0, 0, 1, 1, 2, 3, 3], np.int32),
        forward_E=np.array([2, 0, 0], np.int32),
    )
    options = dict(directed=True, undirected_projection=projection)
    first = cpp.cpp_graph_from_csr_arrays(_ROW, _COL, **options)
    # Move the reverse arc from 2 -> 1 to 4 -> 0 without changing the projection.
    second = cpp.cpp_graph_from_csr_arrays(
        np.array([0, 2, 3, 3, 4, 5, 5], np.int32),
        np.array([3, 4, 2, 0, 0], np.int32),
        **options,
    )
    return first, second


@pytest.mark.gpu
def test_replicated_devices_and_degrees_follow_the_snapshot(runtime):
    cpp, devices = runtime
    first, second = _replicated_snapshots(cpp)
    run = cpp.cpp_egmgpu_replicated_efficiency
    invalid = max(cpp.cpp_egmgpu_runtime_status()["device_ids"]) + 1
    for nodes in ([], [0], [0, 1]):
        with pytest.raises(IndexError, match="outside"):
            run(first, nodes, devices=devices + [invalid])
    empty = run(first, [], devices=devices, output_format="dense")
    assert empty["devices_used"] == [] and empty["values_dense"].shape == (0,)

    def one(graph):
        result = run(graph, [1, 1], devices=devices[::-1], output_format="dense")
        assert result["devices_used"] == devices[:1]
        return result["values_dense"]

    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(one, [first, first, second, first]))
    np.testing.assert_array_equal(rows, [[0.5], [0.5], [1.0], [0.5]])
    plain = run(first, _REQUEST, devices=devices)
    assert "values_dense" not in plain and "nodes_dense" not in plain
    assert list(plain["values"]) == _ORDER
    np.testing.assert_allclose(list(plain["values"].values()), _EXPECTED[1], rtol=1e-12)
    result = run(first, iter(_REQUEST), devices=devices, return_diagnostics=True)
    assert list(result["values"]) == _ORDER
    assert result["nodes_dense"].flags.owndata and result["values_dense"].flags.owndata
    np.testing.assert_array_equal(result["nodes_dense"], _ORDER)
    np.testing.assert_allclose(result["values_dense"], _EXPECTED[1], rtol=1e-12)
    result["values_dense"].fill(-1)
    np.testing.assert_allclose(
        list(result["values"].values()), _EXPECTED[1], rtol=1e-12
    )
