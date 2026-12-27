"""Ordinary component calls outside a cooperative GPU scope."""

import os
import sys

from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.classes._csr_view import ReadOnlyCSR
from easygraph.utils import gpu_eggpu_backend as backend


@pytest.fixture
def bulk():
    graph = ReadOnlyCSR()
    graph._bind(
        np.array([0, 1, 1], "i4"), np.array([1], "i4"), None, None, True, True, 0
    )
    return graph


@pytest.mark.parametrize("compiled", [False, True])
def test_cpu_with_gpu_opt_in(monkeypatch, compiled, bulk):
    if compiled:
        cpp = pytest.importorskip("cpp_easygraph")
        if hasattr(cpp, "cpp_gpu_device_csr_cache_stats"):
            pytest.skip("requires a CPU-only extension")
    else:
        monkeypatch.setitem(sys.modules, "cpp_easygraph", None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("EASYGRAPH_GPU_STRICT_ERRORS", raising=False)
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "1")

    assert eg.number_connected_components(eg.path_graph(2)) == 1
    for graph in (eg.DiGraph([(0, 1)]), bulk):
        assert eg.is_weakly_connected(graph)
        assert not eg.is_strongly_connected(graph)
        assert eg.number_strongly_connected_components(graph) == 2


def test_empty_native_partition_cannot_hide_vertices(monkeypatch):
    # An older backend can expose only the set and dictionary return paths.
    native = SimpleNamespace(
        cpp_gpu_device_csr_cache_stats=lambda: {},
        cpp_graph_from_easygraph=lambda graph, directed: graph,
        cpp_gpu_connected_components_sets=lambda graph, directed: {"components": []},
        cpp_gpu_connected_component_labels=lambda graph, directed: {"labels": {}},
    )
    monkeypatch.setitem(sys.modules, "cpp_easygraph", native)
    monkeypatch.setattr(backend, "cuda_devices_hidden", lambda: False)
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "1")
    graph = eg.DiGraph([(0, 1)])
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "0")
    assert eg.number_connected_components(graph) == 1
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "1")
    with pytest.raises(RuntimeError, match="component"):
        eg.is_strongly_connected(graph)

    def fail(graph, directed):
        raise RuntimeError("CUDA launch failed")

    native.cpp_gpu_connected_components_sets = fail
    with pytest.raises(RuntimeError, match="CUDA launch failed"):
        eg.number_connected_components(graph)


def test_component_of_index_label(bulk):
    class Label:
        def __index__(self):
            return 1

    label = Label()
    graph = eg.DiGraph()
    graph.add_edge(0, label)
    assert eg.connected_component_of_node(graph, label) == {0, label}
    compact = eg.gpu.from_csr([0, 1, 1], [1], directed=True)
    for graph in (compact, bulk):
        assert eg.connected_component_of_node(graph, label) == {0, 1}


def test_native_digraph_in_strict_mode(monkeypatch):
    pytest.importorskip("cpp_easygraph")
    graph = eg.DiGraph([(0, 1)]).cpp()
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "1")
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "1")
    monkeypatch.setattr(backend, "eggpu_backend_enabled", lambda: True)
    monkeypatch.setattr(backend, "_native_cuda_available", lambda: True)
    assert eg.connected_components_directed(graph) == [{0, 1}]
    assert eg.connected_components(graph) == [{0, 1}]
    assert eg.number_connected_components(graph) == 1
    assert eg.number_strongly_connected_components(graph) == 2


@pytest.mark.gpu
def test_cuda_component_dispatch(monkeypatch):
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() in ("", "-1"):
        pytest.skip("select a CUDA device explicitly")
    if not backend._native_cuda_available():
        pytest.skip("requires the CUDA extension")
    import cpp_easygraph as cpp

    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "1")
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "1")
    monkeypatch.setenv("EASYGRAPH_GPU_ADAPTIVE_HOST", "0")
    graph = eg.DiGraph([(0, 1), (2, 1)])
    backend.set_last_kernel_time("cc", None)
    assert next(eg.connected_components_directed(graph)) == {0, 1, 2}
    assert backend.get_last_kernel_time("cc") is not None
    graph.add_node("alone")
    assert eg.number_connected_components(graph) == 2
    assert eg.number_strongly_connected_components(graph) == 4
    native = graph.cpp()
    parts = eg.connected_components_directed(native)
    assert isinstance(parts, list) and {0, 1, 2} in parts and {"alone"} in parts
    assert eg.number_connected_components(native) == 2
    assert eg.number_strongly_connected_components(native) == 4

    bulk = cpp.cpp_graph_from_csr_arrays(
        np.array([0, 1, 1], "i4"), np.array([1], "i4"), directed=True
    )
    parts = eg.connected_components_directed(bulk)
    assert len(parts.labels_numpy()) == 2 and list(parts) == [{0, 1}]
    assert eg.number_strongly_connected_components(bulk) == 2
