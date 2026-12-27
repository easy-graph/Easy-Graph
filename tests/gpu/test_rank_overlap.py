"""Exercise the asynchronous weight copy, including teardown while DMA is live."""

from types import SimpleNamespace

import numpy as np
import pytest

from easygraph.gpu import _frontier
from easygraph.gpu import _rank_overlap
from easygraph.gpu._rank_overlap import overlap


pytestmark = pytest.mark.gpu


@pytest.fixture
def cuda():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("no visible CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA driver unavailable")
    return cp


def _request(size, monkeypatch):
    data = np.random.default_rng(9125).integers(0, 256, size, dtype=np.uint8)
    stored = {}
    graph = SimpleNamespace(
        original=SimpleNamespace(_weight=data, _mutation_generation=0),
        key="sample",
        rank_prefetched_bytes=None,
        storage=SimpleNamespace(missing=lambda *a: not stored, fits=lambda *a: True),
    )

    def save(device, key, load, dependency):
        assert key == ("forward.weights", "u1", None)
        assert dependency == "weight" and not stored
        stored[device] = load()

    graph.device_cache = save
    monkeypatch.setattr(_frontier, "_PRELOAD_BYTES", 1)
    monkeypatch.setattr(_rank_overlap, "_CHUNK", 1 << 17)
    return graph, stored


@pytest.mark.parametrize("advances", [0, 1, 20])
def test_pending_costs_follow_their_copy_stream(cuda, monkeypatch, advances):
    graph, stored = _request((33 << 17) + 3, monkeypatch)
    before = cuda.cuda.runtime.getDevice()
    device = (before + 1) % cuda.cuda.runtime.getDeviceCount()
    with cuda.cuda.Stream(non_blocking=True) as caller:
        with overlap(graph, device) as step:
            for _ in range(advances):
                step()
            assert cuda.cuda.get_current_stream().ptr == caller.ptr
            assert not stored
        assert cuda.cuda.get_current_stream().ptr == caller.ptr
        assert cuda.cuda.runtime.getDevice() == before
        assert graph.rank_prefetched_bytes == graph.original._weight.nbytes
        np.testing.assert_array_equal(stored[device].get(), graph.original._weight)
        with overlap(graph, device) as step:
            assert step is None


def test_failure_or_generation_change_cannot_publish_partial_weights(cuda, monkeypatch):
    graph, stored = _request((8 << 17) + 1, monkeypatch)
    device = cuda.cuda.runtime.getDevice()
    with pytest.raises(RuntimeError, match="stop rank"):
        with overlap(graph, device) as step:
            step()
            raise RuntimeError("stop rank")
    assert not stored and graph.rank_prefetched_bytes is None
    with overlap(graph, device) as step:
        step()
        graph.original._mutation_generation += 1
    assert not stored and graph.rank_prefetched_bytes is None
    graph.storage.fits = lambda *a: False
    with overlap(graph, device) as step:
        assert step is None


def test_optional_allocation_failure_leaves_no_cached_view(cuda, monkeypatch):
    from easygraph.gpu import _cooperative_cuda

    def pressure(*args):
        raise MemoryError("pinned pressure")

    graph, stored = _request(9 << 17, monkeypatch)
    monkeypatch.setattr(_cooperative_cuda, "pinned_array", pressure)
    with overlap(graph, cuda.cuda.runtime.getDevice()) as step:
        assert step is None
    assert not stored and graph.rank_prefetched_bytes is None
