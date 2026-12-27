"""Wide-host placement checks use synthetic telemetry and no real GPU."""

from dataclasses import replace
from itertools import combinations
from random import Random

import pytest

import easygraph as eg

from easygraph.gpu import _planner
from easygraph.gpu._link_groups import LinkGroups
from easygraph.gpu._link_groups import RouteTable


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


def _mixed_fleet(size, *, measure_host):
    """Devices with different clocks and caches share overlapping fast links."""
    base = _fleet(size)
    jitter = Random(841)
    cards = tuple(
        replace(
            d,
            clock_mhz=(1410, 990, 1410)[i % 3],
            memory_mhz=(1215, 900, 1215)[i % 3],
            l2_bytes=(40 if i % 3 else 72) << 20,
            pcie_gen=3 if i % 4 == 3 else 4,
            pcie_width=16,
            upload_gbs=jitter.choice([9.0, 18.0, 25.0]) if measure_host else None,
            download_gbs=jitter.choice([10.0, 20.0]) if measure_host else None,
        )
        for i, d in enumerate(base.devices)
    )
    links = tuple(
        eg.gpu.Link(
            i, j, speed > 10, "NVSwitch" if speed > 10 else "SYS", transfer_gbs=speed
        )
        for i, j in combinations(range(size), 2)
        for speed in [jitter.choice([5.0, 9.0, 70.0, 85.0, 95.0])]
    )
    return replace(base, devices=cards, links=links)


@pytest.mark.parametrize("op", ["wcc", "pr", "closeness", "sssp", "lcc", "bc"])
def test_heterogeneous_placements_match_isolated_groups(op):
    # With no host tie-breaker, an allowed subset must have exactly the same
    # score on its own. Independently enumerate every four-card group.
    p = replace(_profile(), remote_source_fraction=0.7)
    inv = _mixed_fleet(9, measure_host=False)
    options = {"sources": range(98), "weight": "weight" if op == "sssp" else None}

    def price(allowed):
        return _planner._rank(p, op, options, inv, count=4, dense=True, allowed=allowed)

    complete = {}
    for subset in combinations(range(9), 4):
        (candidate,) = price(subset).candidates
        complete[candidate.devices] = candidate
    actual = price(None)
    assert actual.candidates[0].score == min(c.score for c in complete.values())
    assert all(complete[c.devices] == c for c in actual.candidates)


@pytest.mark.parametrize(
    "op", ["wcc", "pr", "ego_metrics", "kcore", "closeness", "sssp"]
)
def test_explicit_count_does_not_change_the_shortlist_for_that_width(op, monkeypatch):
    p = replace(_profile(), remote_source_fraction=0.7)
    inv = _mixed_fleet(16, measure_host=True)
    params = {"sources": range(1311), "nodes": range(1789)}
    auto = _planner._rank(p, op, params, inv, dense=True)
    assert len(auto.candidates) == len({c.devices for c in auto.candidates})
    widths = range(1, 17)
    assert {len(c.devices) for c in auto.candidates} == set(widths)
    for width in widths:
        fixed = _planner._rank(p, op, params, inv, count=width, dense=True)
        assert fixed.candidates == tuple(
            c for c in auto.candidates if len(c.devices) == width
        )
        # A first request at this width must also produce the same ordering.
        with monkeypatch.context() as fresh:
            fresh.setattr(_planner, "_wide_score", _planner._score)
            independent = _planner._rank(p, op, params, inv, count=width, dense=True)
        assert independent == fixed


def _wide_trial():
    jitter = Random(683)
    inv = _mixed_fleet(12, measure_host=True)
    cards = []
    for k, d in enumerate(inv.devices):
        cards.append(
            replace(
                d,
                sm_count=jitter.choice([56, 80, 108, 128]),
                clock_mhz=jitter.randrange(860, 1790),
                memory_mhz=jitter.randrange(960, 1480),
                pcie_width=jitter.choice([8, 16]),
                l2_bytes=jitter.choice([None, 6 << 20, 40 << 20]),
                upload_gbs=jitter.uniform(7, 24),
                download_gbs=jitter.uniform(8, 28),
                compute_processes=1 if k == 7 else 0,
                utilization=82 if k == 7 else 0,
            )
        )
    return replace(inv, devices=tuple(reversed(cards)))


@pytest.mark.parametrize(
    "op,items,weighted,fresh",
    [
        ("wcc", 0, False, True),
        ("wcc", 0, False, False),
        ("pr", 0, False, True),
        ("pr", 0, False, False),
        ("kcore", 0, False, False),
        ("bc", 1048013, False, False),
        ("bc", 412, True, False),
        ("closeness", 1048013, False, False),
        ("closeness", 97, False, False),
        ("closeness", 97, True, False),
        ("sssp", 27, True, False),
        ("sssp", 97, False, False),
        ("lcc", 13989, False, False),
        ("lcc", (1 << 29) + 13, False, False),
    ],
)
@pytest.mark.parametrize("portable", [True, False])
def test_wide_filter_matches_full_ranking(
    monkeypatch, op, items, weighted, fresh, portable
):
    from easygraph.gpu import _link_groups
    from easygraph.gpu import _prepared_graph

    if portable:
        monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    elif not hasattr(_prepared_graph._native(), "_graph_teams"):
        pytest.skip("optional host placement extension is not installed")

    p = replace(_profile(), remote_source_fraction=0.72, sink_fraction=0.6)
    inv = _wide_trial()
    params = {"weight": "weight" if weighted else None}
    if items:
        params["nodes" if op == "lcc" else "sources"] = range(items)
    monkeypatch.setattr(_planner, "_wide_score", _planner._score)

    def propose():
        return _planner._rank(
            p, op, params, inv, dense=True, layout_calls=1, transient_csr=fresh
        )

    trial = propose()
    # Keep the same price model and whole-host PCIe reference. Replace
    # only the group generator so every feasible subset gets a price.
    monkeypatch.setattr(_planner, "_subsets", lambda ids, k, *_: combinations(ids, k))
    monkeypatch.setattr(_link_groups, "expand", lambda choices, *_: choices)
    full = propose()
    known = {c.devices: c for c in full.candidates}
    assert trial.devices and len(trial.devices) == len(full.devices)
    assert all(7 not in c.devices and c == known[c.devices] for c in trial.candidates)
    assert known[trial.devices].score == pytest.approx(
        known[full.devices].score, rel=1e-13
    )

    def best(plan):
        result = {}
        for c in plan.candidates:
            result.setdefault(len(c.devices), c.score)
        return result

    assert best(trial) == pytest.approx(best(full), rel=1e-13)


@pytest.mark.parametrize("portable", [True, False])
def test_explicit_closeness_can_exceed_word_count(monkeypatch, portable):
    from easygraph.gpu import _link_groups
    from easygraph.gpu import _prepared_graph

    if portable:
        monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    elif not hasattr(_prepared_graph._native(), "_graph_teams"):
        pytest.skip("optional host placement extension is not installed")

    p = _profile()
    inv = _wide_trial()
    monkeypatch.setattr(_planner, "_wide_score", _planner._score)

    def price():
        return _planner._rank(
            p,
            "closeness",
            {"sources": range(67), "weight": None},
            inv,
            count=6,
            dense=True,
        )

    trial = price()
    monkeypatch.setattr(_planner, "_subsets", lambda ids, k, *_: combinations(ids, k))
    monkeypatch.setattr(_link_groups, "expand", lambda choices, *_: choices)
    full = price()
    assert len(trial.devices) == 6
    assert trial.candidates[0].score == full.candidates[0].score


def test_wide_placement_without_optional_extension(monkeypatch):
    from easygraph.gpu import _prepared_graph

    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    monkeypatch.setattr(_planner, "_wide_score", _planner._score)
    p = replace(_profile(), remote_source_fraction=0.72)
    inv = _wide_trial()
    pin = (10, 3, 9, 5)
    for op in ("bc", "pr", "wcc", "lcc"):
        plan = _planner._rank(
            p, op, {}, inv, measured={pin: 1.0}, layout_calls=2, count=4
        )
        assert plan.devices == pin
        assert all(7 not in c.devices for c in plan.candidates)


@pytest.mark.parametrize("op", ["pr", "wcc", "bc", "sssp", "lcc"])
def test_fixed_width_rechecks_the_live_snapshot(monkeypatch, op):
    p = replace(_profile(), remote_source_fraction=0.67)
    base = _wide_trial()
    params = {"sources": range(61), "weight": "weight" if op == "sssp" else None}
    plan = _planner._rank(p, op, params, base, dense=True, layout_calls=3)
    group = next(c.devices for c in plan.candidates if len(c.devices) == 4)

    def capacity(k, **changes):
        devices = tuple(replace(d, **changes) if d.id == k else d for d in base.devices)
        return replace(base, devices=devices)

    shift = replace(
        base, links=tuple(replace(edge, transfer_gbs=7.5) for edge in base.links)
    )
    for task, fleet, kw in (
        (p, base, {}),
        (p, capacity(group[0], free_bytes=1), {}),
        (p, capacity(group[0], compute_processes=1, utilization=100), {}),
        (p, capacity(group[0], clock_mhz=140, upload_gbs=2.0), {}),
        (replace(p, diameter_lower_bound=17), base, {}),
        (p, shift, {}),
        (p, base, {"layout_calls": 2}),
        (p, base, {"measured": {group[::-1]: 0.001}}),
    ):
        settings = {"dense": True, "layout_calls": 3, "count": 4}
        settings.update(kw)
        actual = _planner._rank(task, op, params, fleet, **settings)
        with monkeypatch.context() as fresh:
            fresh.setattr(_planner, "_wide_score", _planner._score)
            expected = _planner._rank(task, op, params, fleet, **settings)
        assert actual == expected
        if fleet is base and task is p and not kw:
            assert actual.candidates == tuple(
                c for c in plan.candidates if len(c.devices) == 4
            )


@pytest.mark.parametrize("kind", [3, 4, 5])
def test_equal_row_workers_prefer_the_same_host_prefix(kind):
    from easygraph.gpu import _portable_groups
    from easygraph.gpu import _prepared_graph

    # One worker costs less to reach, but at width 3 the largest host
    # penalty is always 1. Keep that worker even when the scores tie.
    cards = [
        (1.0, float(i != 8), 1.0 if kind == 3 else -1.0, 1.0, 32, 0) for i in range(9)
    ]
    links = [0.0] * 81
    model = None if kind == 5 else (0, 8, 1.0, 2.0, 3.0)
    groups = _portable_groups.teams(
        3, 8, kind, cards, links, 24, lambda width: (24, model)
    )
    cpp = _prepared_graph._native()
    for width in range(3, 9):
        expected = [(1 << 8) | ((1 << (width - 1)) - 1)]
        assert groups[width] == expected
        if hasattr(cpp, "_graph_teams"):
            assert cpp._graph_teams(width, kind, cards, links, 24, model) == expected


def test_equal_merge_forests_follow_root_then_spoke_order():
    from easygraph.gpu import _portable_groups
    from easygraph.gpu import _prepared_graph

    # Root 0 with neighbors 4 and 5 costs as much as root 2 with
    # neighbors 0 and 1. The former is the first equal-cost star.
    cards = [(1.0, 0.0, 0.0, 1.0, 32, 0)] * 9
    links = [8.0] * 81
    for a, b, price in [(0, 4, 1.0), (0, 5, 1.0), (2, 0, 1.5), (2, 1, 0.5)]:
        links[9 * a + b] = links[9 * b + a] = price
    result = _portable_groups.teams(3, 3, 1, cards, links, 0, None)
    expected = [(1 << 0) | (1 << 4) | (1 << 5)]
    assert result[3] == expected
    cpp = _prepared_graph._native()
    if hasattr(cpp, "_graph_teams"):
        assert cpp._graph_teams(3, 1, cards, links, 0, None) == expected


def test_native_filter_rejects_inconsistent_dimensions():
    from easygraph.gpu import _prepared_graph

    cpp = _prepared_graph._native()
    if not hasattr(cpp, "_graph_teams"):
        pytest.skip("optional host placement extension is not installed")
    cards = [(1.0, 0.0, 0.0, 1.0, 1.0, 0.0)] * 9
    links = [-1.0] * 81
    for n, kind, edges, rows, model in [
        (10, 0, links, 0, None),
        (5, 1, links[:-1], 0, None),
        (4, 3, links, 32, (1, 0, 0, 1, 2, 3)),
        (4, 4, links, 0, (0, 1, 0, 0, 0)),
        (4, 4, links, 47, (2, 1, 10)),
        (3, 5, [float("nan")] * 81, 8, None),
    ]:
        with pytest.raises(ValueError):
            cpp._graph_teams(n, kind, cards, edges, rows, model)
    with pytest.raises(ValueError):
        cpp._graph_startup(3, 10, True, cards, [(1.0, 0.0, 0.0)] * 81)


def test_fast_pair_is_available_despite_anchor_choices():
    inv = _fleet(32)
    cards = tuple(
        (
            replace(d, sm_count=12, memory_mhz=700, memory_bus_bits=256, clock_mhz=1100)
            if d.id < 30
            else d
        )
        for d in inv.devices
    )
    inv = replace(inv, devices=cards)
    assert _planner._rank(_profile(), "pr", {}, inv, count=2).devices == (30, 31)
    # Every individual GPU prefers the link to 0, even the two fastest.
    links = tuple(
        eg.gpu.Link(
            i,
            j,
            True,
            "NVSwitch",
            transfer_gbs=120.0 if not i else 90.0 if i == 30 else 24.0,
        )
        for i, j in combinations(range(32), 2)
    )
    plan = _planner._rank(_profile(), "pr", {}, replace(inv, links=links), count=2)
    assert len(plan.candidates) == 496
    assert plan.devices == (30, 31)


@pytest.mark.parametrize("n", [9, 32, 64])
def test_fast_spokes_can_hide_a_better_triangle(n):
    # Each member of the best triple has a faster link to a different GPU.
    links = tuple(
        eg.gpu.Link(
            i,
            j,
            True,
            "NVSwitch",
            transfer_gbs=(
                130.0
                if j >= n - 3 and i == j - (n - 3)
                else 90.0
                if i >= n - 3
                else 19.0
            ),
        )
        for i, j in combinations(range(n), 2)
    )
    inv = replace(_fleet(n), links=links)

    def rank(allowed=None):
        return _planner._rank(_profile(), "pr", {}, inv, count=3, allowed=allowed)

    assert rank().devices == (n - 3, n - 2, n - 1)
    assert n - 1 not in rank(range(n - 1)).devices
    with pytest.raises(_planner._NoPlacement, match="3 compatible"):
        rank((n - 2, n - 1))


def test_link_priority_and_route_reuse_match_direct_search():
    rng = Random(439)
    ids = rng.sample(range(200), 10)
    p = _profile()
    for _ in range(3):
        rates = {
            k: rng.choice(
                [
                    ("host staging", 9.0, False),
                    ("PCIe", 9.0, True),
                    ("NVSwitch", 90.0, True),
                ]
            )
            for k in combinations(sorted(ids), 2)
        }
        props = tuple({d: rng.randrange(3) for d in ids} for _ in range(2))
        groups = LinkGroups(ids, rates)
        direct = RouteTable(ids, rates)
        merge = RouteTable(ids, rates, _planner._staged_bytes(p))

        def score(g, rates=rates, props=props):
            speed = _planner._fabric(g, rates)[1]
            return (speed,) + tuple(min(field[d] for d in g) for field in props)

        for width in range(2, 11):
            group = groups.best(width, *props)
            assert group == max(combinations(ids, width), key=score)
            assert direct.fabric(group) == _planner._fabric(group, rates)
            if width >= 3:
                for fixed in (True, False):
                    assert merge.component(group, fixed) == _planner._component_fabric(
                        p, group, rates, fixed
                    )


@pytest.mark.parametrize("op", ["pr", "wcc"])
def test_ordered_measurements_must_still_fit(op):
    inv = _fleet(12)
    p = _profile()
    target = (11, 8, 3)
    links = tuple(
        eg.gpu.Link(8, i, True, "NVSwitch", transfer_gbs=130.0) for i in (11, 3)
    )
    inv = replace(inv, links=links)

    def rank(x, measured=None):
        return _planner._rank(p, op, {}, x, count=3, measured=measured)

    other = (0, 1, 2)
    samples = {target: 4.0, other: 17.0, (1, 1, 2): 1.0, (1, 2, 35): 2.0}
    result = rank(inv, samples)
    assert result.devices == target
    assert len({c.devices for c in result.candidates}) == len(result.candidates)
    # First GPU is the measured WCC merge root, even if 8 has faster spokes.
    assert next(c for c in result.candidates if c.devices == target).measured_ms == 4.0
    need = rank(inv).candidates[0].memory_per_device

    def update(**fields):
        return replace(
            inv,
            devices=inv.devices[:-1]
            + (replace(inv.devices[-1], context_active=True, **fields),),
        )

    assert rank(update(compute_processes=2), samples).devices == other
    assert rank(update(free_bytes=need - 1), samples).devices == other
    assert rank(update(free_bytes=need), samples).devices == target
    # The same memory cut applies even when reusing a computed ranking.
    assert any(11 in c.devices for c in rank(update(free_bytes=need)).candidates)
    assert all(
        11 not in c.devices for c in rank(update(free_bytes=need - 1)).candidates
    )
