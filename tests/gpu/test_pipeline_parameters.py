"""CPU checks for placement decisions made before launching a graph operation."""

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative
from easygraph.gpu import _planner
from easygraph.gpu import _tuning


def _inventory(count=1, free=4 << 30):
    cards = tuple(
        eg.gpu.Device(
            i,
            "GPU",
            str(i),
            "",
            (8, 0),
            64,
            free,
            free_bytes=free,
            supported=True,
            utilization=0,
            compute_processes=0,
        )
        for i in range(count)
    )
    return eg.gpu.Inventory(cards, (), count, "fixture", None, True)


@pytest.mark.parametrize("mask", ["", "-1"])
def test_hidden_devices_override_live_inventory_only(monkeypatch, mask):
    graph = eg.path_graph(3)
    cards = _inventory()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(_cooperative, "perf_counter", lambda: 1.0)
    with eg.gpu.use():
        _cooperative.current().record_inventory(cards)
        assert eg.gpu.recommend(graph, "bfs", source=0).devices == (0,)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert not eg.gpu.recommend(graph, "bfs", source=0).candidates
        assert not eg.gpu.run(graph, "bfs", source=0, dry_run=True).devices
        assert not _cooperative.current().probe()
        with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
            eg.gpu.run(graph, "bfs", source=0, output="cupy", dry_run=True)
        assert eg.gpu.recommend(graph, "bfs", source=0, snapshot=cards).devices == (0,)
        plan = eg.gpu.run(
            graph, "bfs", source=0, output="cupy", dry_run=True, snapshot=cards
        )
        assert plan.offline and plan.device_results and plan.devices == (0,)


@pytest.mark.parametrize("op", ["ego_metrics", "constraint"])
def test_undirected_loops_require_host_scores_but_allow_an_empty_result(
    monkeypatch, op
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    graph = eg.gpu.from_csr([0, 2, 3], [0, 1, 0], directed=False)
    cards = _inventory()
    plan = eg.gpu.recommend(graph, op, snapshot=cards, output="cupy")
    assert not plan.candidates and "loop" in plan.reason
    assert not eg.gpu.recommend(plan.graph, op, snapshot=cards).devices
    preview = dict(snapshot=cards, dry_run=True)
    assert not graph.run(op, **preview).devices
    result = graph.run(op)
    assert not result.steps[0].devices and result.last(op).shape[-1] == len(graph)
    with pytest.raises(RuntimeError, match="loop"):
        graph.run(op, output="cupy", devices=(0,), **preview)
    with pytest.raises(RuntimeError, match="loop"):
        graph.run([(op, {"nodes": iter([1, 0])})], output="cupy", **preview)
    empty = graph.run([(op, {"nodes": iter(())})], output="cupy", **preview)
    assert empty.device_results and empty.retained_array_bytes == 0


def test_repeated_python_centers_still_fit_the_local_neighborhood():
    n = 1 << 20
    graph = eg.gpu.from_csr(
        np.arange(n + 1, dtype="i4"), np.arange(1, n + 1, dtype="i4") % n
    )
    cards = _inventory(free=270 << 20)
    options = dict(output="python", snapshot=cards)
    for op in ("constraint", "ego_metrics"):
        single = eg.gpu.recommend(graph, op, nodes=[0], **options)
        assert single.devices == (0,) and single.requires_neighborhood
        repeated = [0] * 4097
        assert eg.gpu.recommend(graph, op, nodes=iter(repeated), **options) == single
        (step,) = graph.run(
            [(op, {"nodes": iter(repeated)})], dry_run=True, **options
        ).steps
        assert step.devices == single.devices
        assert step.memory_per_device == single.candidates[0].memory_per_device
        with eg.gpu.use(cache_bytes=0):
            config = _cooperative.current()
            config.devices = (0,)
            config.record_inventory(cards)
            chosen, _ = config.choose(config.state(graph), op, {"nodes": repeated})
            assert chosen == single.devices


def test_tuple_vertex_uses_its_calibration_and_counts_as_one_row(monkeypatch):
    graph = eg.Graph()
    node = (7, 9)
    graph.add_edges_from([(node, 7), (node, 9), (7, 9)])
    cards = _inventory(2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(_planner, "mygpu", lambda: cards)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: cards)
    key = _tuning._key(graph, "lcc", {"nodes": node}, False)
    _tuning._remember(graph, key, cards, graph._mutation_generation, {(1,): 2.5})
    plan = eg.gpu.recommend(graph, "lcc", nodes=node)
    assert plan.devices == (1,) and any(c.measured_ms == 2.5 for c in plan.candidates)
    assert all(len(c.devices) == 1 for c in plan.candidates)
    assert eg.gpu.run(graph, [("lcc", {"nodes": node})], dry_run=True).devices == (1,)
    batch = eg.gpu.recommend(graph, "lcc", nodes=iter(node))
    assert any(len(c.devices) == 2 for c in batch.candidates)
    assert all(c.measured_ms is None for c in batch.candidates)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    result = eg.gpu.run(
        graph, [("lcc", {"nodes": node}), ("lcc", {"nodes": iter(node)})]
    )
    assert result.steps[0].value == 1
    assert result.steps[1].value == {7: 1, 9: 1}


def test_fixed_path_previews_skip_row_scan_and_leave_distance_sampling_intact(
    monkeypatch,
):
    offsets = np.ones((1 << 20) + 1, dtype="i4")
    offsets[0] = 0
    graph = eg.gpu.from_csr(offsets, [1], weights=[2.5])
    cards = _inventory()
    with monkeypatch.context() as patch:
        patch.setattr(
            _planner, "_row_summary", lambda row: pytest.fail("scanned all rows")
        )
        for _ in range(2):
            plan = graph.run(
                ["bfs", "dijkstra"],
                source=0,
                devices=(0,),
                dry_run=True,
                snapshot=cards,
            )
            assert plan.devices == (0,)
    profile = eg.gpu.graph_profile(graph)
    assert profile.sampled_arcs == profile.diameter_lower_bound == 1
    for step in plan.steps:
        expected = eg.gpu.recommend(graph, step.operation, source=0, snapshot=cards)
        assert step.memory_per_device == expected.candidates[0].memory_per_device
