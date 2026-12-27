"""Numerical boundaries and row ownership for cooperative metrics."""

import sys

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative_metrics as metrics
from easygraph.gpu import _frontier
from easygraph.gpu import _mutual_cuda
from easygraph.gpu import _source_reduction
from easygraph.gpu._prepared_graph import DeviceViews
from easygraph.gpu._prepared_graph import PreparedGraph
from easygraph.gpu._prepared_graph import RequestGraph


@pytest.mark.parametrize("a,b", [(1e308, 1e308), (8e307, 4e307), (4e307, 4e307)])
def test_distance_units_before_launch(a, b):
    # Respectively the path, the sum and only the WF denominator overflow.
    expected = float(2 / (2 * Fraction(a) + Fraction(b)))
    scale = metrics._distance_scale(3, min(a, b), max(a, b), True)
    with np.errstate(over="raise"):
        d = np.cumsum(np.array([a, b]) * scale)
        score = 4 / (2 * d.sum())
    assert np.isfinite(d).all()
    for values in ([float(score)], np.array([score])):
        restored = metrics._restore_closeness(values, scale)
        np.testing.assert_array_max_ulp(restored, [expected], maxulp=1)
    with pytest.raises(OverflowError):
        metrics._distance_scale(3, 1e-310, a, False)


def test_use_largest_safe_binary_scale():
    assert metrics._distance_scale(3, 1e-307, 1e307, False) == 1
    assert metrics._distance_scale(3, 1e-307, 3e307, False) == 0.5
    assert metrics._distance_scale(3, 1, 3e307, True, paired=False) == 1
    with eg.gpu.use():
        with pytest.raises(metrics.UnsupportedInput, match="scale"):
            metrics._distance_scale(3, 1e-310, 1e308, False)


@pytest.mark.parametrize("a,b", [(1e308, 1e308), (8e292, 1e308), (8e-16, 1.0)])
def test_wide_rows_bypass_native_host_recovery(monkeypatch, a, b):
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace())
    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(0, 1, a), (1, 2, b)])
    prepared = RequestGraph(PreparedGraph(graph, DeviceViews(0)), "weight")
    columns = prepared.csr("weight")

    def submitted(view, devices, weight, jobs, *args):
        assert view.csr(weight)[2] is columns[2]
        assert list(jobs) == [0]
        return [0.0]

    def unexpected(*args):
        pytest.fail("native session would reject these weights or use the CPU")

    monkeypatch.setattr(_source_reduction, "reduce_sources", submitted)
    monkeypatch.setattr(metrics, "_native_centrality", unexpected)
    for op in ("bc", "closeness"):
        metrics.run(op, prepared, (0,), weight="weight", sources=[0])


def test_scaled_replicas_use_the_retained_key(monkeypatch):
    from easygraph.gpu import _cooperative_cuda

    cache = DeviceViews(256 << 20)
    current = [0]
    runtime = SimpleNamespace(getDevice=lambda: current[0])
    monkeypatch.setitem(
        sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime))
    )
    monkeypatch.setattr(_frontier, "forward_copies", lambda *args: {})
    costs = np.broadcast_to(1e308, 1 << 22)
    devices = (1, 0)
    transfers = []

    class Column(np.ndarray):
        @property
        def _device_allocation(self):
            return self.ctypes.data, costs.nbytes

    def stage(values, dtype, missing):
        assert values is costs
        transfers.append(values.nbytes * len(missing))
        return {d: values[:1].copy().view(Column) for d in missing}

    monkeypatch.setattr(_cooperative_cuda, "_stage", stage)
    graph = SimpleNamespace(storage=cache, key=object(), distance_scale=0.125)

    def read():
        _, key, upload, patch = _frontier._stage_arrays(
            graph, devices, None, None, costs, "weight", "f8", False, 0
        )
        for d in devices:
            current[0] = d
            values = cache.get(graph.key, "weight", d, key, upload, patch)
            assert values[0] == 1e308 * graph.distance_scale

    read()
    read()
    assert transfers == [64 << 20]
    cache.invalidate_weights(graph.key, {"weight"}, {"weight": np.array([0], "i4")})
    read()
    assert transfers == [64 << 20, 64 << 20]


def test_cold_projection_only_consults_workers_with_centers(monkeypatch):
    # Stop before allocating any CUDA arrays. Even a declined conversion
    # must not consult workers beyond the first occurrence of each center.
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace())
    attempts = []

    def decline(graph, device, weighted):
        attempts.append(device)

    class BeforeUpload(Exception):
        pass

    def stop(graph, weight):
        raise BeforeUpload

    monkeypatch.setattr(_mutual_cuda, "project", decline)
    monkeypatch.setattr(metrics, "_mutual_view", stop)
    for nodes, expected in [([7, 7], (3,)), ([7, 2, 7], (3, 1))]:
        graph = SimpleNamespace(
            compact=True,
            directed=True,
            n=16385,
            index={7: 7, 2: 2},
            original=SimpleNamespace(_col=range(1 << 20)),
            storage=object(),
            rank_stats={},
            device_cache=lambda device, key, build: build(),
        )
        attempts.clear()
        with pytest.raises(BeforeUpload):
            metrics._ego("ego_metrics", graph, (3, 1, 0), nodes)
        assert tuple(attempts) == expected
        assert graph.rank_stats["devices"] == expected


@pytest.fixture
def cuda():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("requires CUDA")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("requires a CUDA driver")
    return cp


@pytest.fixture
def launches(monkeypatch):
    """Observe actual kernel calls, including the heap fallback."""
    seen = set()
    rows = metrics._run_rows
    paths = _frontier._launch_paths
    dependency = _source_reduction._dependency

    def heap(*args):
        rows(*args)
        seen.add("heap")

    def frontier(*args, **kwargs):
        paths(*args, **kwargs)
        seen.add("frontier")

    def observed(*args, **kwargs):
        kernel = dependency(*args, **kwargs)
        chunk = args[5] if len(args) > 5 else kwargs.get("chunk", 0)

        class Launch:
            def __getattr__(self, name):
                return getattr(kernel, name)

            def __call__(self, *args, **kwargs):
                kernel(*args, **kwargs)
                seen.add("chunk" if chunk else "dependency")

        return Launch()

    monkeypatch.setattr(metrics, "_run_rows", heap)
    monkeypatch.setattr(_frontier, "_launch_paths", frontier)
    monkeypatch.setattr(_source_reduction, "_dependency", observed)
    return seen


def _route(cp, monkeypatch, heap):
    if heap:
        monkeypatch.setattr(_frontier, "cooperative_blocks", lambda pid, d: 0)
    elif not cp.cuda.runtime.getDeviceProperties(0).get("cooperativeLaunch"):
        pytest.skip("requires cooperative launch")


@pytest.mark.gpu
@pytest.mark.parametrize("n,weight", [(67, None), (1031, None), (1031, "weight")])
def test_chain_and_disjoint_hub(cuda, n, weight, launches, monkeypatch):
    if n > 67:
        _route(cuda, monkeypatch, False)
    # Depths 63, 64 and 65 exercise the change of reverse queue indexing.
    # The larger graph adds a hub at different levels in concurrent stripes.
    row = np.zeros(n + 1, dtype=np.int32)
    row[1:66] = 1
    col = np.arange(1, 66, dtype=np.int32)
    sources = [2, 1, 0, 2, 65, 66]
    bc = np.zeros(n)
    close = []
    for s in sources:
        hops = max(65 - s, 0)
        bc[s + 1 : 65] += np.arange(hops - 1, 0, -1)
        close.append(2 * hops / (hops + 1))
    if n > 67:
        row[80:82] = [1, 320]
        col = np.r_[col, np.arange(80, 401, dtype=np.int32)]
        sources.extend([79, 80])
        bc[80] = 320
        close.extend([321**2 / 641, 320])
    g = eg.gpu.from_csr(row.cumsum(), col, np.full(len(col), 2, dtype=np.uint8))
    expected = np.array(close) / ((n - 1) * (2 if weight else 1))
    for fuse in (False, True):
        launches.clear()
        run = eg.gpu.centralities(
            g, sources, weight=weight, normalized=False, devices=(0,), fuse=fuse
        )
        assert all(step.backend == "cooperative" for step in run.steps)
        assert run.steps[1].shared_with == ("bc" if fuse else None)
        np.testing.assert_allclose(run.last("bc"), bc, rtol=1e-13, atol=0)
        np.testing.assert_allclose(run.last("closeness"), expected, rtol=1e-13, atol=0)
        if n > 67:
            assert "chunk" in launches
            if weight:
                assert "frontier" in launches


@pytest.mark.gpu
@pytest.mark.parametrize("heap", [False, True])
def test_huge_finite_paths(cuda, monkeypatch, heap, launches):
    _route(cuda, monkeypatch, heap)
    g = eg.gpu.from_csr([0, 1, 2, 2], [1, 2], [1e308, 1e308])
    with eg.gpu.use(devices=(0,)):
        for second in (1.0, 0.5):
            if second != 1:
                g.update_weights([(1, 2, second * 1e308)])
            for fuse, output in [(False, "python"), (True, "array"), (True, "cupy")]:
                launches.clear()
                run = eg.gpu.centralities(
                    g,
                    [2, 0, 1, 0],
                    weight="weight",
                    normalized=False,
                    output=output,
                    fuse=fuse,
                )
                assert all(step.backend == "cooperative" for step in run.steps)
                assert run.steps[1].shared_with == ("bc" if fuse else None)
                assert launches == ({"heap"} if heap else {"frontier", "dependency"})
                bc, close = (step.value for step in run.steps)
                if output == "cupy":
                    bc, close = bc.get(), close.get()
                np.testing.assert_array_equal(bc, [0, 2, 0])
                start = 2 / (2 + second)
                np.testing.assert_allclose(
                    np.asarray(close) * 1e308,
                    [0, start, 0.5 / second, start],
                    rtol=2e-15,
                    atol=0,
                )
            if not heap:
                # A normal path query must still see the unscaled column.
                assert g.run("dijkstra", source=1).last("dijkstra")[2] == second * 1e308


@pytest.mark.gpu
@pytest.mark.parametrize("heap", [False, True])
def test_mixed_range_and_unreachable_extreme(cuda, heap, monkeypatch, launches):
    _route(cuda, monkeypatch, heap)
    expected = "heap" if heap else "frontier"
    with eg.gpu.use(devices=(0,)):
        g = eg.gpu.from_csr([0, 1, 2, 2], [1, 2], [1e-307, 1e307])
        values = eg.closeness_centrality(g, weight="weight", sources=[0, 1])
        assert launches == {expected}
        np.testing.assert_allclose(
            np.asarray(values) * 1e307, [2, 0.5], atol=0, rtol=2e-15
        )
        g = eg.gpu.from_csr([0, 1, 2, 2, 3, 3], [1, 2, 4], [1, 1, 1e307])
        for fuse in (False, True):
            launches.clear()
            run = eg.gpu.centralities(
                g, [0], weight="weight", normalized=False, fuse=fuse
            )
            assert expected in launches and all(
                s.backend == "cooperative" for s in run.steps
            )
            np.testing.assert_array_equal(run.last("bc"), [0, 1, 0, 0, 0])
            np.testing.assert_allclose(run.last("closeness"), [1 / 3], atol=0)
        g.update_weights([(0, 1, 1e307)])
        with pytest.raises(OverflowError, match="increment"):
            eg.betweenness_centrality(g, weight="weight", sources=[0])


@pytest.mark.gpu
def test_repeat_scaled_upload_on_two_devices(cuda, monkeypatch, launches):
    from easygraph.gpu import _cooperative_cuda

    if cuda.cuda.runtime.getDeviceCount() < 2 or not all(
        cuda.cuda.runtime.getDeviceProperties(d).get("cooperativeLaunch")
        for d in (0, 1)
    ):
        pytest.skip("requires two cooperative CUDA devices")
    n = 2048
    graph = eg.gpu.from_csr(
        np.arange(n + 1, dtype=np.int32) * n,
        np.tile(np.arange(n, dtype=np.int32), n),
        np.full(n * n, 1e308),
    )
    stage = _cooperative_cuda._stage
    transfers = []

    def record(data, dtype, devices):
        if dtype == np.float64:
            assert data is graph._weight
            transfers.append(data.nbytes * len(devices))
        return stage(data, dtype, devices)

    monkeypatch.setattr(_cooperative_cuda, "_stage", record)
    with eg.gpu.use(devices=(1, 0), cache_bytes=256 << 20):
        for turn in range(3):
            if turn == 2:
                graph.update_weights([(0, 1, 5e307)])
            launches.clear()
            scores = eg.closeness_centrality(graph, weight="weight", sources=[0, 1])
            assert launches == {"frontier"}
            assert transfers == [64 << 20] * (1 + (turn == 2))
            expected = (n - 1) / (n - 1.5) if turn == 2 else 1
            np.testing.assert_allclose(
                np.asarray(scores) * 1e308, [expected, 1], rtol=2e-14, atol=0
            )


@pytest.mark.gpu
def test_borrowed_session_uses_cuda_for_wide_paths(
    cuda, tmp_path, monkeypatch, launches
):
    from easygraph.gpu.io import write_partitioned_graph

    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_replicated_betweenness"):
        pytest.skip("requires CUDA-native sessions")
    _route(cuda, monkeypatch, False)
    manifest = write_partitioned_graph(
        3,
        np.array([(0, 1), (1, 2)], dtype=np.int64),
        tmp_path / "g",
        devices=(0,),
        directed=True,
    )
    with eg.gpu.use(devices=(0,)), eg.gpu.Session.native({"g": manifest}, devices=(0,)):
        for a in (1e308, 8e292):
            graph = eg.DiGraph()
            graph.add_weighted_edges_from([(0, 1, a), (1, 2, 1e308)])
            launches.clear()
            bc = eg.betweenness_centrality(
                graph, weight="weight", sources=[0], normalized=False
            )
            assert launches == {"frontier", "dependency"}
            np.testing.assert_array_equal(bc, [0, 1, 0])
            launches.clear()
            close = eg.closeness_centrality(graph, weight="weight", sources=[0])
            assert launches == {"frontier"}
            assert close[0] * 1e308 == pytest.approx(
                2 / (1 + 2 * (a / 1e308)), abs=0, rel=2e-15
            )


@pytest.mark.gpu
def test_single_center_then_tiled_centers(cuda, monkeypatch):
    # Complete directed bipartite graph plus isolates. No alter pair is tied.
    row = np.minimum(np.arange(16386, dtype=np.int32), 8192) * 128
    col = np.tile(np.arange(8192, 8320, dtype=np.int32), 8192)
    g = eg.gpu.from_csr(row, col)
    devices = (1, 0) if cuda.cuda.runtime.getDeviceCount() > 1 else (0,)
    attempts = []
    project = _mutual_cuda.project

    def record(graph, device, weighted):
        attempts.append(device)
        return project(graph, device, weighted)

    monkeypatch.setattr(_mutual_cuda, "project", record)
    with eg.gpu.use(devices=devices):
        first = eg.gpu.ego_metrics(g, nodes=[0, 0])
        assert attempts == [devices[0]]
        assert eg.gpu.last_execution()["devices"] == devices[:1]
        assert first["effective_size"] == {0: 128}
        step = g.run([("ego_metrics", {"nodes": [8192, 16384, 0, 8192]})]).steps[0]
        assert step.backend == "cooperative" and step.devices == devices
        np.testing.assert_allclose(
            step.value,
            [
                [8192, np.nan, 128],
                [1, np.nan, 1],
                [1 / 8192, np.nan, 1 / 128],
                [0, 0, 0],
            ],
            atol=1e-13,
            rtol=1e-13,
            equal_nan=True,
        )
