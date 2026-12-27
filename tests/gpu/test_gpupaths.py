"""Completion, projection and numerical regressions for cooperative paths."""

import sys

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative_paths as paths
from easygraph.gpu import _path_merge as merge
from easygraph.gpu._path_output import ordered_neighbors
from easygraph.gpu._path_output import settled_prefix
from easygraph.gpu._prepared_graph import DeviceViews
from easygraph.gpu._prepared_graph import PreparedGraph
from easygraph.gpu._prepared_graph import RequestGraph


@pytest.mark.parametrize("peer", [True, False])
def test_pinned_row_is_ready_on_return(monkeypatch, peer):
    # Producer writes, merges and downloads only take effect on a stream wait.
    current = []

    class Stream(list):
        def synchronize(self):
            assert self is current[-1]
            for write in self:
                write()
            self.clear()

    streams = {1: Stream(), 0: Stream()}

    @contextmanager
    def device(d):
        current.append(streams[d])
        try:
            yield
        finally:
            current.pop()

    class Buffer(np.ndarray):
        @property
        def data(self):
            return SimpleNamespace(ptr=self.ctypes.data)

        def get(self, *, out, stream=None, blocking=True):
            stream = current[-1] if stream is None else stream
            stream.append(lambda: np.copyto(out, self))
            if blocking:
                stream.synchronize()

        def set(self, host, stream):
            stream.append(lambda: np.copyto(self, host))

    owner = np.array([0, 7, np.inf, np.inf]).view(Buffer)
    other = np.full_like(owner, np.inf)
    temporary = np.empty(8, np.int32).view(Buffer)
    streams[0].append(lambda: np.copyto(other, [0, 3, 1e303, np.inf]))

    def launch(name, n, dtype, unit, result, ptr, *args):
        data = other if peer else temporary.view("f8")
        assert ptr == data.ctypes.data
        current[-1].append(lambda: np.minimum(result, data, out=result))

    cuda = SimpleNamespace(Device=device, get_current_stream=lambda: current[-1])
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(merge, "can_read_peers", lambda *args: peer)
    monkeypatch.setattr(merge, "pinned_array", np.empty)
    monkeypatch.setattr(merge, "host_result", lambda s, d: (np.full(s, -1, d), False))
    monkeypatch.setattr(merge, "_launch", launch)
    row = merge.collect([(1, owner, temporary), (0, other, None)], "f8", 0)
    np.testing.assert_array_equal(row, [0, 3, 1e303, np.inf])
    assert not current and not any(streams.values())


def test_project_fp64_rows_with_numpy_costs_and_mixed_labels(monkeypatch):
    graph = eg.DiGraph()
    mid = ("via", 1)
    graph.add_nodes_from([0, mid, "before", 2, "after", "alone"])
    graph.add_edge(0, mid, length=16777217.0)
    graph.add_edge(0, "before", length=16777218.0)
    graph.add_edge(mid, 2, length=np.float32(1))
    graph.add_edge(mid, "after", length=1)
    prepared = RequestGraph(PreparedGraph(graph, DeviceViews(0)), "length")
    # Feed completed distance rows in graph order to the host projection.
    rows = {
        0: np.array([0, 16777217, 16777218, 16777218, 16777218, np.inf]),
        1: np.array([np.inf, 0, np.inf, 1, 1, np.inf]),
        5: np.array([np.inf, np.inf, np.inf, np.inf, np.inf, 0]),
    }

    def completed(graph, devices, weight, sources, *args, **kwargs):
        return (rows[i] for i in sources)

    monkeypatch.setattr(paths, "_distances", completed)
    source, target = np.int64(0), np.int64(2)
    options = dict(weight="length", target=target)
    single = paths.run("dijkstra", prepared, (0,), source=source, **options)
    batch = paths.run(
        "sssp", prepared, (0,), sources=[source, mid, source, "alone"], **options
    )
    expected = [(0, 0), (mid, 16777217), ("before", 16777218), (2, 16777218)]
    assert list(single.items()) == list(batch[source].items()) == expected
    assert list(batch) == [source, mid, "alone"]
    assert list(batch[mid].items()) == [(mid, 0), (2, 1)]
    assert batch["alone"] == {"alone": 0}


def test_native_path_adapter_keeps_exact_integer_target(monkeypatch):
    from easygraph.utils import gpu_eggpu_backend as backend

    graph = eg.DiGraph()
    exact = 2**53 + 1
    graph.add_edge(0, 1, weight=np.int64(exact))

    def unexpected_solve(*args, **kwargs):
        pytest.fail("An inexact integer reached the native FP64 solver")

    monkeypatch.setattr(backend, "_solve_paths", unexpected_solve)
    monkeypatch.setattr(backend, "_native_cuda_available", lambda: True)
    monkeypatch.setattr(backend, "cuda_devices_hidden", lambda: False)
    with pytest.warns(RuntimeWarning, match="precision"):
        full = backend.single_source_dijkstra(graph, 0)
        single = backend.single_source_dijkstra(graph, 0, target=1)
        batch = backend.multi_source_dijkstra(graph, [0, 1], target=1)
    # A NumPy float comparison could round the expected integer too.
    for row in (full, single, batch[0]):
        assert row[0] == 0 and int(row[1]) == exact
    assert batch[1] == {1: 0}


def test_bfs_stops_reading_the_row_at_discovery():
    graph = SimpleNamespace(adj={0: {3: {}, 1: {}, 2: {}}, 3: {4: {}, 5: {}}})
    neighbors = ordered_neighbors(graph, None)
    for target, expected in [
        (0, [(0, 0)]),
        (3, [(0, 0), (3, 1)]),
        (4, [(0, 0), (3, 1), (1, 1), (2, 1), (4, 2)]),
    ]:
        # A lookup beyond the target would fail.
        row = settled_prefix(
            np.int64(0), np.int64(target), dict(expected).__getitem__, neighbors
        )
        assert list(row.items()) == expected


def _cuda(count):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < count:
            pytest.skip("Not enough visible CUDA devices")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA driver unavailable")
    return cp


@pytest.fixture
def frontier_merges(monkeypatch):
    cp = _cuda(2)
    for device in (1, 0):
        if not cp.cuda.runtime.getDeviceProperties(device).get("cooperativeLaunch"):
            pytest.skip(f"Device {device} lacks cooperativeLaunch")

    # Record each merge's host transfers without retaining buffers or waiting.
    merges = []
    collect, post = merge.collect, merge._post

    def record_collect(parts, dtype, unit, *, on_device=False):
        assert not on_device and tuple(part[0] for part in parts) == (1, 0)
        merges.append([])
        return collect(parts, dtype, unit, on_device=on_device)

    def record_post(vector, scratch, dtype, unit, pending):
        host = post(vector, scratch, dtype, unit, pending)
        merges[-1].append((len(vector), unit or host.itemsize))
        return host

    monkeypatch.setattr(merge, "collect", record_collect)
    monkeypatch.setattr(merge, "_post", record_post)
    return cp, merges


@pytest.mark.gpu
@pytest.mark.parametrize("n, weight", [(1024, 1e303), (4097, 1e306)])
def test_weighted_star_closeness(n, weight):
    _cuda(1)
    offsets = np.full(n + 1, n - 1, dtype=np.int32)
    offsets[0] = 0
    graph = eg.gpu.from_csr(offsets, np.arange(1, n), np.full(n - 1, weight))
    with eg.gpu.use(devices=(0,)):
        scores = eg.closeness_centrality(graph, weight="weight", sources=[1, 0])
        assert eg.gpu.last_execution()["backend"] == "cooperative"
    np.testing.assert_allclose(scores, [0, 1 / weight], rtol=1e-13, atol=0)


@pytest.mark.gpu
def test_two_device_bfs_immediate_reads(monkeypatch, frontier_merges):
    cp, merges = frontier_merges
    n = 1 << 20
    offsets = np.full(n + 1, 6, dtype=np.int32)
    offsets[:4] = [0, 2, 4, 5]
    graph = eg.gpu.from_csr(offsets, [1, 2, 2, 3, 3, 0])
    with cp.cuda.Device(1), cp.cuda.Stream(non_blocking=True), eg.gpu.use((1, 0)):
        for staged in (False, True):
            if staged:
                monkeypatch.setattr(merge, "can_read_peers", lambda *args: False)
            for s, prefix in [(0, [0, 1, 1, 2]), (1, [2, 0, 1, 1])]:
                merges.clear()
                row = graph.run("bfs", source=np.int64(s)).last("bfs")
                assert row.dtype == np.int32 and row.shape == (n,)
                np.testing.assert_array_equal(row[:4], prefix)
                assert (row[4:] == -1).all()
                assert len(merges) == 1
                assert eg.bfs(graph, s) == dict(enumerate(prefix))
                assert eg.gpu.last_execution()["devices"] == (1, 0)
                assert len(merges) == 2
                for packets in merges:
                    # Peer reads post nothing. A staged merge sends one whole row.
                    if staged or packets:
                        assert packets == [(n, 2)]


@pytest.mark.gpu
def test_staged_bucket_overflow_and_wide_weight_edit(monkeypatch, frontier_merges):
    _, merges = frontier_merges
    monkeypatch.setattr(merge, "can_read_peers", lambda *args: False)
    # The second device owns the only first edge. Its 384 long distances
    # exceed the 256 exception slots in the 16-bit packet.
    n, edges = 1 << 18, 640
    offsets = np.minimum(np.arange(n + 1, dtype=np.int32), edges)
    graph = eg.gpu.from_csr(offsets, np.arange(1, edges + 1), np.full(edges, 255, "u1"))
    with eg.gpu.use(devices=(1, 0)):
        for first, packets in [(255, [(n, 2), (n, 8)]), (1e303, [(n, 8)])]:
            if first != 255:
                graph.update_weights([(0, 1, first)])
            merges.clear()
            step = graph.run("dijkstra", source=0).steps[0]
            assert step.backend == "cooperative" and step.devices == (1, 0)
            assert merges == [packets]
            assert step.value.dtype == np.float64 and step.value.shape == (n,)
            expected = np.r_[0.0, first + 255 * np.arange(edges)]
            np.testing.assert_array_equal(step.value[: edges + 1], expected)
            assert np.isposinf(step.value[edges + 1 :]).all()


@pytest.mark.gpu
def test_signed_source_split_only_stages_shared_rows(monkeypatch):
    from easygraph.utils.exception import EasyGraphError

    _cuda(2)
    allocations = []
    allocate = paths.pinned_array

    def record(shape, dtype):
        if np.dtype(dtype).kind == "f":
            allocations.append(shape)
        return allocate(shape, dtype)

    monkeypatch.setattr(paths, "pinned_array", record)
    monkeypatch.setattr(paths, "_can_peer", lambda *args: False)
    graph = eg.DiGraph()
    graph.add_nodes_from(range(5))
    graph.add_weighted_edges_from([(0, 1, 4), (0, 2, 3), (1, 2, -2), (2, 3, 0)])
    with eg.gpu.use(devices=(1, 0)):
        rows = eg.multi_source_bellman_ford(graph, [0, 1, 4])
        assert rows == {
            0: {0: 0, 1: 4, 2: 2, 3: 2},
            1: {1: 0, 2: -2, 3: -2},
            4: {4: 0},
        }
        assert not allocations
        assert eg.multi_source_bellman_ford(graph, [0]) == {0: rows[0]}
        assert allocations == [(5, 1)]
        graph.add_edge(2, 1, weight=1)
        with pytest.raises(EasyGraphError, match="Negative weight cycle"):
            eg.multi_source_bellman_ford(graph, [0])
