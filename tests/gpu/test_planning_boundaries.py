"""Memory admission, offline placement and device identity."""

import json

from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import pytest

import easygraph as eg

from easygraph.gpu import _cooperative
from easygraph.gpu import _inventory
from easygraph.gpu import _planner


def _fleet(n):
    devices = tuple(
        eg.gpu.Device(
            i,
            "GPU",
            str(i),
            str(i),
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
        for i in range(n)
    )
    return eg.gpu.Inventory(devices, (), n, "test", "test", True)


def _profile():
    return eg.gpu.GraphProfile(
        1 << 20,
        1 << 24,
        1 << 24,
        True,
        16.0,
        100,
        1.2,
        0.01,
        8,
        4096,
        weight_bytes=1,
        compact=True,
    )


def test_fused_ego_cost_reuses_the_compact_graph_profile():
    # Same number of centers and hubs. Only the two-hop work changes.
    inventory = _fleet(2)
    small = eg.gpu.GraphProfile(
        80000,
        400000,
        800000,
        False,
        10,
        3150,
        4.0,
        3150 / 79999,
        4,
        4096,
        weight_bytes=0,
        compact=True,
    )
    larger = replace(small, arcs=1920000, edges=960000, mean_degree=24)

    def choose(p, **params):
        return _planner._rank(p, "ego_metrics", {}, inventory, **params)

    assert choose(small).count == 1
    assert choose(larger).count == 2
    assert choose(small, count=2).count == 2
    assert choose(small, measured={(0,): 4.0, (0, 1): 1.0}).count == 2


def test_reused_eligibility_is_bound_to_one_inventory():
    p, inv = _profile(), _fleet(3)
    eligible = _planner._eligible(inv, {0, 2})
    assert _planner._rank(p, "bfs", {}, inv, eligible=eligible) == _planner._rank(
        p, "bfs", {}, inv, allowed={0, 2}
    )
    busy = replace(inv.devices[0], compute_processes=2)
    updated = replace(inv, devices=(busy, *inv.devices[1:]))
    with pytest.raises(ValueError, match="same inventory"):
        _planner._rank(p, "bfs", {}, updated, eligible=eligible)
    with pytest.raises(ValueError, match="filters"):
        _planner._rank(p, "bfs", {}, inv, eligible=eligible, allowed={1})
    live = _planner._rank(p, "bfs", {}, updated)
    assert {c.devices for c in live.candidates} == {(1,), (2,)}


def test_measured_groups_keep_individual_times_on_equal_cards():
    p, inv = _profile(), _fleet(5)
    samples = {(0, 2): 17.0, (1, 4): 4.0, (2, 4): 8.5}
    plan = _planner._rank(p, "pr", {}, inv, count=2, measured=samples)
    assert plan.devices == (1, 4)
    assert len(plan.candidates) == 10
    assert all(c.measured_ms == samples.get(c.devices) for c in plan.candidates)
    assert len({c.score for c in plan.candidates}) == 1


def test_equal_wcc_spokes_keep_first_root_at_different_summation_orders():
    # Two three-card islands. Every GPU has two 100 GB/s peer paths
    # and three 9 GB/s staged paths. A plain left fold of these rates
    # rounds the first island's cost up on some versions of Python.
    p = replace(_profile(), arcs=5 << 20, edges=5 << 20, mean_degree=5.0)
    links = tuple(
        eg.gpu.Link(a, b, True, "NVSwitch", transfer_gbs=100.0)
        for a, b in combinations(range(6), 2)
        if a // 3 == b // 3
    )
    inv = replace(_fleet(6), links=links)
    plan = _planner._rank(p, "wcc", {}, inv, count=6)
    assert plan.devices == tuple(range(6))
    assert plan.candidates[0].path == "host staging"


@pytest.mark.parametrize("op", ["wcc", "pr", "sssp", "bc"])
@pytest.mark.parametrize("asymmetric", [False, True])
def test_shared_estimates_match_individual_subsets(op, asymmetric):
    p, inv = _profile(), _fleet(6)
    links = tuple(
        eg.gpu.Link(a, b, True, "NVSwitch", transfer_gbs=rate)
        for a, b, rate in [
            (0, 1, 160.0),
            (1, 2, 160.0),
            (1, 3, 160.0),
            (1, 4, None),
            (2, 3, 85.0),
            (4, 5, 9.0),
        ]
    )
    cards = list(inv.devices)
    if asymmetric:
        cards[2] = replace(cards[2], clock_mhz=950, memory_mhz=800)
        cards[4] = replace(cards[4], pcie_gen=3, pcie_width=8)
    inv = replace(inv, devices=tuple(cards), links=links)
    params = {"sources": range(45), "nodes": range(17)}
    plan = _planner._rank(p, op, params, inv, count=3, dense=True)
    assert len(plan.candidates) == 20
    for c in plan.candidates:
        isolated = _planner._rank(
            p, op, params, inv, count=3, dense=True, allowed=set(c.devices)
        )
        assert isolated.candidates == (c,)


def test_reuse_cannot_cross_full_or_local_memory_boundary():
    p = _profile()
    inv = _fleet(2)
    op = "effective_size"
    params = {"nodes": range(16)}
    full = _planner._memory(p, op, 1, False, 16)
    local = _planner._neighborhood_bytes(p, op, False, 16)
    assert 0 < local < full

    def choose(free):
        cards = tuple(
            replace(d, context_active=True, compute_processes=1, free_bytes=size)
            for d, size in zip(inv.devices, (full, free))
        )
        return _planner._rank(p, op, params, replace(inv, devices=cards), count=2)

    full_plan = choose(full)
    assert not full_plan.requires_neighborhood
    assert full_plan.candidates[0].memory_per_device == full
    hits = _planner._cached_score.cache_info().hits
    assert choose(full + 1) == full_plan
    assert _planner._cached_score.cache_info().hits > hits
    assert choose(full - 1).requires_neighborhood
    assert choose(local).candidates[0].memory_per_device == local
    with pytest.raises(_planner._NoPlacement):
        choose(local - 1)
    assert choose(full) == full_plan


def test_multiple_widths_keep_each_wcc_memory_cut():
    p = _profile()
    inv = _fleet(4)
    need = [_planner._memory(p, "wcc", k, False, p.nodes) for k in range(1, 5)]
    assert len(set(need)) == 4
    for free in (n + offset for n in need for offset in (0, -1, 1)):
        cards = tuple(
            replace(d, free_bytes=free, context_active=True, compute_processes=1)
            for d in inv.devices
        )
        plan = _planner._rank(p, "wcc", {}, replace(inv, devices=cards))
        assert {len(c.devices) for c in plan.candidates} == {
            k for k, n in enumerate(need, 1) if free >= n
        }


@pytest.mark.parametrize("op", ["bfs", "sssp", "pr", "wcc"])
def test_native_joint_widths_match_individual_plans(op):
    p = _profile()
    inv = _fleet(4)
    params = dict(sources=(0,), weight="weight")
    plan = _planner._rank(p, op, params, inv, common_limit=3, dense=True)
    expected = [
        candidate
        for width in (1, 2, 3)
        for candidate in _planner._rank(
            p, op, params, inv, count=width, dense=True
        ).candidates
    ]
    assert set(plan.candidates) == set(expected)
    assert len(plan.candidates) == 14
    if op in ("bfs", "sssp"):
        default = _planner._rank(p, op, params, inv)
        assert all(len(c.devices) == 1 for c in default.candidates)


def test_offline_workflow_preserves_graph_and_context(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("offline planning queried live devices")

    monkeypatch.setattr(_cooperative, "mygpu", forbidden)
    monkeypatch.setattr(_planner, "mygpu", forbidden)
    g, h = eg.path_graph(10), eg.path_graph(11)
    inv = _fleet(2)
    path = tmp_path / "node.json"
    path.write_text(json.dumps(inv.to_dict()))
    before = dict(g[0][1])
    with eg.gpu.use(devices=[91]):
        outer = _cooperative.current()
        for snapshot in (path, inv, inv.to_dict()):
            plan = eg.gpu.run(
                (g, h),
                "w2",
                source=1,
                updates=[[(0, 1, 0.25)]],
                devices=[1],
                cycles=1,
                dry_run=True,
                snapshot=snapshot,
            )
            assert plan.offline and plan.devices == (1,)
            assert plan.updates_per_cycle == (1,)
            assert [(s.graph_index, s.operation) for s in plan.steps] == [
                (0, "bfs"),
                (0, "sssp"),
                (1, "bfs"),
                (0, "sssp"),
            ]
            assert g[0][1] == before and _cooperative.current() is outer
        small = replace(inv.devices[0], total_bytes=64 << 20, free_bytes=64 << 20)
        with pytest.raises(ValueError, match="Insufficient"):
            eg.gpu.run(
                g,
                "pr",
                devices=[0],
                dry_run=True,
                snapshot=replace(inv, devices=(small, inv.devices[1])),
            )
        assert (
            _cooperative.current() is outer and _cooperative._reservation.get() is None
        )


@pytest.mark.parametrize(
    "fields",
    [
        dict(supported=False),
        dict(compute_processes=1, context_active=True),
        dict(free_bytes=None),
        dict(utilization=6),
        dict(verified=False),
    ],
)
def test_offline_planning_excludes_unavailable_devices(fields):
    inv = _fleet(2)
    inv = replace(inv, devices=(replace(inv.devices[0], **fields), inv.devices[1]))
    g = eg.path_graph(5)
    assert eg.gpu.run(g, "pr", dry_run=True, snapshot=inv).devices == (1,)
    with pytest.raises(ValueError, match="idle"):
        eg.gpu.run(g, "pr", devices=[0], dry_run=True, snapshot=inv)


def test_snapshots_cover_sparse_logical_ids_up_to_64_cards():
    inv = _fleet(1)
    cards = tuple(replace(inv.devices[0], id=i * 13, uuid=str(i)) for i in range(65))
    snapshot = replace(inv, devices=cards[:64])
    g = eg.path_graph(4)
    plan = eg.gpu.run(g, "pr", devices=[819], dry_run=True, snapshot=snapshot)
    assert plan.devices == (819,) and len(eg.gpu.read_snapshot(snapshot).devices) == 64
    with pytest.raises(ValueError):
        eg.gpu.run(
            g, "pr", devices=[819], dry_run=True, snapshot=replace(inv, devices=cards)
        )


def test_inventory_pairs_each_handle_with_its_device(monkeypatch):
    cards = _fleet(5).devices
    nv = SimpleNamespace()
    handles = ["d", None, "a", "c", "b"]
    observed = []

    def sample(_, h, card, static):
        assert static
        assert handles[card.id] == h
        observed.append(h)
        return replace(card, name=h)

    monkeypatch.setattr(_inventory, "_sample", sample)
    result = _inventory._sample_cards(nv, handles, cards, True)
    assert [d.name for d in result] == ["d", "GPU", "a", "c", "b"]
    assert sorted(observed) == list("abcd")


def test_admission_reads_free_memory_without_energy_counters(monkeypatch):
    def unexpected(*args):
        pytest.fail("placement requested energy counters")

    def request():
        return _inventory._sample_cards(nv, [1, 0], _fleet(2).devices, False)

    nv = SimpleNamespace(
        NVMLError=RuntimeError,
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(
            free=(30 + handle) << 30
        ),
        nvmlDeviceGetTotalEnergyConsumption=unexpected,
    )
    monkeypatch.setattr(_inventory, "mygpu", request)
    assert [d.free_bytes for d in _inventory._placement_inventory()] == [
        31 << 30,
        30 << 30,
    ]


@pytest.mark.parametrize("fail", [0, 1])
def test_inventory_propagates_device_read_failures(monkeypatch, fail):
    def sample(nv, handle, device, static):
        if handle == fail:
            raise RuntimeError(f"failed to read device {device.id}")
        return device

    monkeypatch.setattr(_inventory, "_sample", sample)
    with pytest.raises(RuntimeError, match=f"failed to read device {fail}"):
        _inventory._sample_cards(SimpleNamespace(), [0, 1], _fleet(2).devices, False)
