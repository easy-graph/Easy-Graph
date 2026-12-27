"""Calibration must describe the same graph and selection as the workflow."""

from enum import IntEnum

import numpy as np
import pytest

from easygraph import Graph
from easygraph import gpu
from easygraph.gpu import _tuning
from tests.gpu.test_gpuprofile import calibrate as calibrate
from tests.gpu.test_gpuprofile import inventory
from tests.gpu.test_gpuprofile import timings


def test_bulk_csr_defaults_to_python_and_reuses_workflow_timings(calibrate, tmp_path):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_graph_from_csr_arrays"):
        pytest.skip("requires the native CSR loader")

    def bulk():
        return cpp.cpp_graph_from_csr_arrays(
            np.array([0, 2, 3, 3, 3], "i4"),
            np.array([1, 2, 2], "i4"),
            directed=True,
            weights=np.array([2, 5, 1], "f8"),
        )

    graph, other = bulk(), bulk()
    path = tmp_path / "bulk.json"
    calibrate(graph, "wcc", path)
    assert gpu.load_tuning(other, path) == 1
    for g in (graph, other):
        assert timings(g, "wcc", output="python") == {(0, 1): 3}
        assert not timings(g, "wcc", output="array")
        assert g.run("wcc", dry_run=True).devices == (0, 1)


@pytest.mark.parametrize("length", [256, 257])
def test_csr_integer_labels_cross_digest_boundary(length, calibrate, tmp_path):
    class Node(IntEnum):
        A = 0
        B = 1

    graph = gpu.from_csr([0, 1, 1], [1])
    other = gpu.from_csr([0, 1, 1], [1])
    sources = [Node.A] * (length - 1) + [Node.B]
    path = tmp_path / "closeness.json"
    calibrate(graph, "closeness", path, sources=sources)
    gpu.load_tuning(other, path)
    for g in (graph, other):
        assert timings(g, "closeness", sources=sources) == {(0, 1): 3}
        assert timings(g, "closeness", sources=list(map(int, sources))) == {(0, 1): 3}
        assert not timings(g, "closeness", sources=sources[::-1])
        assert not timings(g, "closeness", sources=sources[1:])


def test_repeated_opaque_source_does_not_allocate_a_graph_index(calibrate):
    graph = Graph()
    graph.add_nodes_from(range(50000))
    label = frozenset({-1})
    graph.add_nodes_from([label, frozenset({-2})])
    calibrate(graph, "closeness", None, sources=[label] * 257)
    assert timings(graph, "closeness", sources=[frozenset({-1})] * 257) == {(0, 1): 3}
    assert not timings(graph, "closeness", sources=[frozenset({-2})] * 257)
    assert "node_index" not in graph.cache


@pytest.mark.parametrize(
    "node, group", [(0, [0, 1]), ("ab", ["a", "b"]), ((0, 1), [0, 1])]
)
def test_lcc_single_node_and_group(node, group, calibrate, tmp_path):
    graph = Graph()
    graph.add_nodes_from([0, 1, (0, 1), "ab", "a", "b"])
    other = graph.copy()
    path = tmp_path / "lcc.json"
    calibrate(graph, "lcc", path, nodes=node)
    gpu.load_tuning(other, path)
    for g in (graph, other):
        assert g.run([("lcc", {"nodes": node})], dry_run=True).devices == (0, 1)
        for nodes in (group, [node]):
            assert g.run([("lcc", {"nodes": nodes})], dry_run=True).devices == (0,)
        # Once the caller freezes both forms to tuples, only the original
        # single-node flag differentiates the scalar from a one-element list.
        args = g, "lcc", {"nodes": (node,)}, False, inventory()
        assert _tuning._lookup(*args, lcc_scalar=True) == {(0, 1): 3}
        assert not _tuning._lookup(*args, lcc_scalar=False)


@pytest.mark.parametrize("op", ["sssp", "bellman_ford", "bc", "closeness"])
def test_array_sources_follow_operation_semantics(op, calibrate, tmp_path):
    row = np.zeros(301, dtype=np.int32)
    graph, other = gpu.from_csr(row, []), gpu.from_csr(row, [])
    labels = np.arange(300, dtype=np.int32)
    sources = np.append(labels, labels[0])
    path = tmp_path / "sources.json"
    calibrate(graph, op, path, sources=sources)
    gpu.load_tuning(other, path)
    for g in (graph, other):
        assert timings(g, op, sources=sources) == {(0, 1): 3}
        assert timings(g, op, sources=sources.tolist()) == {(0, 1): 3}
        assert not timings(g, op, sources=sources[::-1])
        paths = op in ("sssp", "bellman_ford")
        assert bool(timings(g, op, sources=labels)) == paths
        # Standalone dispatch can pass an array directly to placement.
        params = {"sources": labels if paths else sources}
        assert _tuning._lookup(g, op, params, True, inventory()) == {(0, 1): 3}


def test_passive_lookup_leaves_metric_iterator_intact(calibrate):
    class Names(list):
        def __iter__(self):
            return self

        def __next__(self):
            if not self:
                raise StopIteration
            return self.pop(0)

    graph = gpu.from_csr([0, 1, 1], [1])
    metrics = ["efficiency", "constraint"]
    calibrate(graph, "ego_metrics", None, metrics=metrics)
    once = Names(metrics)
    assert not _tuning._lookup(
        graph, "ego_metrics", {"metrics": once}, True, inventory()
    )
    assert once == metrics
    assert timings(graph, "ego_metrics", metrics=once) == {(0, 1): 3}
