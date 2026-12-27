"""Weight visibility across retained CSR queries, without a CUDA runtime."""

import sys

from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _compact_workflow
from easygraph.gpu import _cooperative
from easygraph.gpu import _prepared_graph


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_inherited_edges_with_copied_attributes(monkeypatch, kind):
    class Row(dict):
        def items(self):
            return ((v, dict(attrs)) for v, attrs in super().items())

    class Graph(kind):
        adjlist_inner_dict_factory = Row

    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    graph = Graph()
    graph.add_edge(0, 1, weight=2)
    state = _prepared_graph.PreparedGraph(graph, None)
    before = state.csr("weight")[2]
    graph[0][1]["weight"] = 11
    state.refresh()
    arcs = 1 if graph.is_directed() else 2
    np.testing.assert_array_equal(before, [2] * arcs)
    np.testing.assert_array_equal(state.csr("weight")[2], [11] * arcs)


@pytest.fixture(params=[(0,), (1, 0)])
def star(request, monkeypatch):
    devices = request.param
    m = 2048
    graph = eg.gpu.from_coo([0] * m, range(1, m + 1), np.ones(m, "u1"))
    layouts = []

    class Layout:
        # Each leaf is one hop from the source. Its distance is the stored cost.
        _update_shape = (m + 1, m)
        _device_allocation = (1, m)
        _device_allocations = ((1, m),) * len(devices)

        def __init__(self, *args):
            costs = args[len(devices) + 2]
            self.copies = [costs.copy() for _ in devices] if costs is not None else []

        def _update_costs(self, positions, values):
            for costs in self.copies:
                costs[slice(None) if positions is None else positions] = values

        def query(self, op, source, weighted=False, transport=False):
            layouts.append(self)
            assert source == 0 and weighted == (op == "sssp")
            row = np.ones(m + 1, "f8" if weighted else "i4")
            row[0] = 0
            if weighted:
                row[1:] = self.copies[0]
                for costs in self.copies[1:]:
                    np.testing.assert_array_equal(costs, row[1:])
            return (row, 0, 0, 0) if transport else (row, 0)

    native = SimpleNamespace(
        _CompactWorkflow=Layout,
        _CompactPair=Layout,
        _compact_snapshot=Layout,
        _compact_cooperative=lambda d: True,
    )
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    monkeypatch.setattr(_cooperative, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: SimpleNamespace(devices=()))
    monkeypatch.setattr(_compact_workflow, "_explicit_free", lambda *a, **kw: 1 << 30)
    with eg.gpu.use(devices=devices):
        yield graph, layouts, len(devices)


def test_overflow_refreshes_costs_without_uploading_topology(star, monkeypatch):
    graph, layouts, replicas = star
    monkeypatch.setattr(_prepared_graph, "_PATCH_BYTES", 12)
    first = graph.run("sssp", source=0)
    graph.update_weights([(0, 1, 8)])
    graph.run("bfs", source=0)
    for value in (4, 7):
        graph.update_weights([(0, 2, value), (0, 3, value + 1)])
    hops = graph.run("bfs", source=0)
    assert hops.steps[0].new_input_bytes == hops.cache["patch_bytes"] == 0
    graph.update_weights([(0, 3, 12)])
    final = graph.run("sssp", source=0)
    np.testing.assert_array_equal(first.last("sssp")[0, :4], [0, 1, 1, 1])
    np.testing.assert_array_equal(final.last("sssp")[0, :4], [0, 8, 7, 12])
    assert layouts[-1] is layouts[0]
    assert final.steps[0].new_input_bytes == 0
    assert (
        final.cache["patch_bytes"] - first.cache["patch_bytes"]
        == replicas * graph.size()
    )


def test_interleaved_bfs_defers_bounded_edits_until_sssp(star):
    graph, layouts, replicas = star
    graph.run("sssp", source=0)
    cache = _cooperative.current().cache
    for i in range(256):
        graph.update_weights([(0, 1 + i % 2, i)])
        hops = graph.run("bfs", source=0)
        assert hops.last("bfs")[1] == 1 and hops.cache["patch_bytes"] == 0
    assert max(map(len, cache.pending.values())) <= 2
    updated = graph.run("sssp", source=0)
    np.testing.assert_array_equal(updated.last("sssp")[0, :3], [0, 254, 255])
    assert updated.cache["patch_bytes"] == 10 * replicas
    graph.update_weights([(0, 2, 9)])
    again = graph.run("sssp", source=0)
    np.testing.assert_array_equal(again.last("sssp")[0, :3], [0, 254, 9])
    assert again.cache["patch_bytes"] - updated.cache["patch_bytes"] == 5 * replicas
    assert all(layout is layouts[0] for layout in layouts)


def test_forward_and_rank_consume_pending_positions_independently():
    graph = eg.gpu.from_coo([0] * 64, range(1, 65), np.ones(64, "u1"))
    cache = _prepared_graph.DeviceViews(4096)
    state = _prepared_graph.PreparedGraph(graph, cache)
    forward = ("forward.weights", "u1", None)
    rank = ("rank.byte", 0, len(graph))

    def read(view):
        def build():
            return SimpleNamespace(
                _device_allocation=(id(view), 64),
                dtype=np.dtype("u1"),
                nbytes=64,
                costs=graph._weight.copy(),
                factors=np.ones(len(graph)),
            )

        def patch(target, positions):
            target.costs[positions] = graph._weight[positions]
            return positions.nbytes + positions.size

        return cache.get(state.key, "weight", 0, view, build, patch)

    paths, scores = read(forward), read(rank)
    for v in (1, 2, 3):
        graph.update_weights([(0, v, v + 10)])
        state.refresh()
        assert read(forward) is paths
    np.testing.assert_array_equal(paths.costs[:3], [11, 12, 13])
    np.testing.assert_array_equal(scores.costs[:3], [1, 1, 1])
    assert read(rank) is scores
    np.testing.assert_array_equal(scores.costs, paths.costs)
