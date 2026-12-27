"""Small, independent measurements exercise width preferences without CUDA."""

import json

from dataclasses import replace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _planner
from easygraph.gpu import _width_policy


def fleet(n):
    card = eg.gpu.Device(
        0,
        "GPU",
        "0",
        "0",
        (8, 0),
        108,
        40 << 30,
        supported=True,
        free_bytes=39 << 30,
        compute_processes=0,
        utilization=0,
        memory_utilization=0,
        clock_mhz=1410,
        memory_mhz=1215,
        memory_bus_bits=5120,
    )
    devices = tuple(replace(card, id=i, uuid=str(i)) for i in range(n))
    return eg.gpu.Inventory(devices, (), n, "test", "test", True)


def columns():
    return eg.gpu.from_csr(
        np.array([0, 2, 3, 4], dtype="i4"), np.array([1, 2, 0, 1], dtype="i4")
    )


def test_measured_width_uses_original_minimum_and_ignores_untimed_cards():
    p = eg.gpu.graph_profile(columns())
    inv = fleet(4)
    # A chain of individually small changes cannot move the threshold.
    times = {(0,): 112.0, (1, 2): 105.0, (0, 1, 2): 100.0}

    def choose(**kw):
        return _planner._rank(p, "pr", {}, inv, measured=times, **kw)

    assert choose(max_slowdown=0).devices == (0, 1, 2)
    assert choose().devices == (1, 2)
    assert choose(max_slowdown=0.10).devices == (1, 2)
    assert choose(max_slowdown=0.12).devices == (0,)
    assert choose(max_slowdown=0.5, count=2).devices == (1, 2)
    assert choose().devices == (1, 2)


@pytest.mark.parametrize("n", [2, 10])
def test_cost_cache_and_fixed_count_do_not_leak_across_policies(n):
    profile = eg.gpu.GraphProfile(
        1 << 23,
        1 << 28,
        1 << 28,
        True,
        32.0,
        100,
        1.2,
        0.01,
        8,
        4096,
        weight_bytes=1,
        compact=True,
        remote_source_fraction=0.05,
        sink_fraction=0.22,
    )
    inv = fleet(n)

    def choose(factor, count=None):
        return _planner._rank(
            profile, "pr", {}, inv, layout_calls=20, count=count, max_slowdown=factor
        )

    fast = choose(0)
    assert fast.count > 1
    slow = choose(10.0)
    assert slow.count == 1 and slow.candidates == fast.candidates
    assert choose(10.0, 2).count == 2
    assert choose(0) == fast


def test_workflow_uses_recorded_medians_and_restores_parent(monkeypatch):
    from easygraph.gpu import _cooperative
    from easygraph.gpu import _preview
    from easygraph.gpu import _tuning

    inv = fleet(2)
    g = columns()
    monkeypatch.setattr(_planner, "mygpu", lambda: inv)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: inv)
    monkeypatch.setattr(_tuning, "_lookup", lambda *a: {(0,): 108.0, (0, 1): 100.0})
    monkeypatch.setattr(_preview, "_lookup", _tuning._lookup)
    assert eg.gpu.recommend(g).count == 2
    assert eg.gpu.recommend(g, max_slowdown=0.10).count == 1
    assert eg.gpu.recommend(g, count=2, max_slowdown=0.10).count == 2
    assert len(g.run("pr", dry_run=True).steps[0].devices) == 2
    with _width_policy.use(0.25):
        assert len(g.run("pr", max_slowdown=0.0, dry_run=True).steps[0].devices) == 2
        assert len(g.run("pr", max_slowdown=0.10, dry_run=True).steps[0].devices) == 1
        assert _width_policy.current.get() == 0.25
    assert _width_policy.current.get() == 0.05


def test_native_workflow_uses_one_tolerance_and_its_own_cache(monkeypatch):
    from easygraph.gpu import _cooperative
    from easygraph.gpu import _native_run

    # Native placement compares model scores across the resident workflow.
    scores = (
        {(0,): 150.0, (1,): 117.0, (0, 1): 100.0},
        {(0,): 150.0, (1,): 100.0, (0, 1): 101.0},
    )

    def rank(profile, op, params, inv, **options):
        plan = _planner._rank(profile, op, params, inv, **options)
        costs = scores[params["source"]]
        candidates = tuple(replace(c, score=costs[c.devices]) for c in plan.candidates)
        return replace(plan, candidates=candidates)

    monkeypatch.setattr(_cooperative, "mygpu", lambda: fleet(2))
    monkeypatch.setattr(_native_run, "_rank", rank)
    graph = columns()
    sequence = [("bfs", {"source": i}) for i in (0, 1)]
    # The two equally weighted steps cost 2.17 on one GPU and 2.01 on two.
    for options, expected in (
        ({"max_slowdown": 0.1}, (1,)),
        ({}, (0, 1)),
        ({"max_slowdown": 0.0}, (0, 1)),
    ):
        plan = graph.run(sequence, backend="native", dry_run=True, **options)
        assert [s.devices for s in plan.steps] == [expected, expected]


def test_portable_profile_uses_only_the_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(_planner, "mygpu", lambda: pytest.fail("unexpected GPU probe"))
    profile = tmp_path / "p.json"
    capture = tmp_path / "cards.json"
    profile.write_text(json.dumps(eg.gpu.graph_profile(columns()).to_dict()))
    capture.write_text(json.dumps(fleet(2).to_dict()))
    plan = eg.gpu.recommend(
        eg.gpu.read_profile(profile), snapshot=capture, max_slowdown=0.2
    )
    info = plan.to_dict()
    assert info["max_slowdown"] == 0.2 and info["offline"]
    assert plan.devices and set(plan.devices) <= {0, 1}


@pytest.mark.parametrize(
    "value", [-1, np.inf, np.nan, True, np.bool_(False), "10", None]
)
def test_invalid_width_preference_rejected_before_probing(monkeypatch, value):
    monkeypatch.setattr(_planner, "mygpu", lambda: pytest.fail("device probe"))
    graph = columns()
    with pytest.raises(ValueError, match="max_slowdown"):
        eg.gpu.recommend(graph, max_slowdown=value)
    with pytest.raises(ValueError, match="max_slowdown"):
        graph.run("pr", max_slowdown=value, dry_run=True)
    with pytest.raises(ValueError, match="max_slowdown"):
        eg.gpu.run_csr(
            "missing", "missing", "pr", file_format="raw", max_slowdown=value
        )


def test_edge_table_preference_is_used_for_a_live_preview(tmp_path, monkeypatch):
    from easygraph.gpu import _cooperative
    from easygraph.gpu import _preview

    graph = tmp_path / "small.csv"
    graph.write_text("source,target\n0,1\n1,2\n2,0\n")
    monkeypatch.setattr(_cooperative, "mygpu", lambda: fleet(2))
    monkeypatch.setattr(_preview, "_lookup", lambda *a: {(0,): 109.0, (0, 1): 100.0})
    g = eg.gpu.from_edgelist(graph)
    for options, expected in [({}, (0, 1)), ({"max_slowdown": 0.1}, (0,))]:
        plan = g.run("pagerank", dry_run=True, **options)
        assert [s.devices for s in plan.steps] == [expected]
    monkeypatch.setattr(_cooperative, "mygpu", lambda: pytest.fail("device probe"))
    with pytest.raises(ValueError, match="max_slowdown"):
        g.run("pagerank", dry_run=True, max_slowdown=np.nan)
