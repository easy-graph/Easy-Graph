"""CPU fallback is scoped to the caller, including ordinary C++ graph methods."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest


def test_nested_cpu_fallback_restores_state_on_error(monkeypatch):
    from easygraph.utils.gpu_runtime import (
        call_without_gpu,
        gpu_runtime_enabled,
        is_gpu_suspended,
    )

    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "TRUE")

    def raises_in_inner_scope():
        assert is_gpu_suspended()
        assert not gpu_runtime_enabled()
        assert os.environ["EASYGRAPH_ENABLE_GPU"] == "TRUE"
        raise ValueError("inner failure")

    def outer_scope():
        with pytest.raises(ValueError, match="inner failure"):
            call_without_gpu(raises_in_inner_scope)
        assert is_gpu_suspended()
        raise ValueError("outer failure")

    with pytest.raises(ValueError, match="outer failure"):
        call_without_gpu(outer_scope)
    assert not is_gpu_suspended()
    assert gpu_runtime_enabled()


def test_native_cpu_fallback_leaves_other_threads_on_gpu(monkeypatch):
    import easygraph as eg
    from easygraph.utils.gpu_runtime import call_without_gpu

    native = pytest.importorskip("cpp_easygraph")
    if not hasattr(native, "cpp_gpu_device_csr_cache_stats"):
        pytest.skip("requires the CUDA-native extension")
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("requires a visible GPU")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("requires a CUDA driver")

    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "TRUE")
    graph = eg.Graph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 3)])
    native_graph = graph.cpp()
    entered, finished = Event(), Event()

    def visits():
        stats = native.cpp_gpu_device_csr_cache_stats()
        return stats["structure_hits"] + stats["structure_misses"]

    def run():
        return native.cpp_closeness_centrality(native_graph, weight=None)

    def on_cpu():
        def held():
            entered.set()
            assert finished.wait(10)
            before = visits()
            scores = call_without_gpu(run)
            assert visits() == before
            assert list(scores) == pytest.approx([0.5, 0.75, 0.75, 0.5])
            raise ValueError("finished CPU scope")

        with pytest.raises(ValueError, match="finished CPU scope"):
            call_without_gpu(held)
        before = visits()
        run()
        assert visits() > before

    with ThreadPoolExecutor(max_workers=1) as worker:
        operation = worker.submit(on_cpu)
        try:
            assert entered.wait(10)
            before = visits()
            assert list(run()["values_dense"]) == pytest.approx([0.5, 0.75, 0.75, 0.5])
            assert visits() > before
        finally:
            finished.set()
        operation.result()
