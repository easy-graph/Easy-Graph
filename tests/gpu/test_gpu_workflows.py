"""System boundary tests for GPU discovery, selection and graph ownership."""

import json
import sys

from dataclasses import replace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import Device
from easygraph.gpu import GraphProfile
from easygraph.gpu import Inventory
from easygraph.gpu import Link
from easygraph.gpu._planner import _rank


def _devices():
    return tuple(
        Device(
            i,
            "A100",
            str(i),
            str(i),
            (8, 0),
            108,
            40 << 30,
            memory_mhz=1215,
            memory_bus_bits=5120,
            clock_mhz=1410,
            free_bytes=39 << 30,
            utilization=0,
            compute_processes=0,
            supported=True,
        )
        for i in range(3)
    )


def _inventory(devices, links=()):
    return Inventory(devices, links, len(devices), "test", "test", True)


def _csr():
    return eg.gpu.from_csr(
        [0, 2, 3, 4, 4, 4], [1, 2, 2, 3], np.array([1, 4, 1, 3], dtype=np.uint8)
    )


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.delenv("EASYGRAPH_ENABLE_GPU", raising=False)
    with eg.gpu.use():
        yield


def test_rank_cache_ignores_cosmetic_readings_but_honors_live_constraints():
    from easygraph.gpu._planner import _cached_score

    a, b = _devices()[:2]
    p = GraphProfile(21_111, 180_000, 180_000, True, 8.5, 71, 1.2, 0.01, 9, 4096)
    inv = _inventory((a, b))
    base = _rank(p, "bfs", {"source": "first"}, inv)
    assert base.devices == (0,)
    hits = _cached_score.cache_info().hits
    cooler = _inventory((replace(a, power_w=92, temperature_c=40), b))
    assert _rank(p, "bfs", {"source": "another"}, cooler) == base
    assert _cached_score.cache_info().hits > hits
    need = base.candidates[0].memory_per_device
    for other in (
        replace(a, compute_processes=2),
        replace(a, utilization=80),
        replace(a, memory_utilization=80),
        replace(a, supported=False),
        replace(a, context_active=True, free_bytes=need - 1),
    ):
        assert _rank(p, "bfs", {}, _inventory((other, b))).devices == (1,)
    fitted = replace(a, context_active=True, free_bytes=need)
    assert _rank(p, "bfs", {}, _inventory((fitted, b))).devices == (0,)
    assert _rank(p, "bfs", {}, inv, measured={(1,): 0.01}).devices == (1,)
    assert _rank(p, "bfs", {}, inv) == base
    assert _rank(p, "bfs", {}, inv, allowed=(1,)).devices == (1,)


def test_recurrent_layout_needs_both_directions_and_spare_memory(monkeypatch):
    from easygraph.gpu import _cooperative
    from easygraph.gpu._cooperative import Configuration
    from easygraph.gpu._pipeline import _recurring_layout_bytes

    graph = _csr()
    walk = (0, graph, "pr", None, {})
    path = (0, graph, "sssp", None, {"weight": "weight"})
    both = [walk, path]
    calls = {(id(graph), "pr"): 2}
    assert _recurring_layout_bytes((graph,), both, {}) == 0
    assert _recurring_layout_bytes((graph,), [walk], calls) == 0
    goal = _recurring_layout_bytes((graph,), both, calls)
    unweighted = _recurring_layout_bytes(
        (graph,), [walk, (*path[:4], {"weight": None})], calls
    )
    assert goal - unweighted == len(graph._col)
    cfg = Configuration(None, None)
    card = _devices()[0]
    assert cfg._retention_limit(card) == card.free_bytes // 4
    cfg.recurring_bytes = 14 << 30
    assert cfg._retention_limit(card) == cfg.recurring_bytes
    owned = replace(card, free_bytes=20 << 30, context_active=True, compute_processes=1)
    monkeypatch.setattr(_cooperative, "pool_slack", lambda d: (0, None))
    assert cfg._retention_limit(owned) == 12 << 30
    monkeypatch.setattr(_cooperative, "pool_slack", lambda d: (25 << 30, None))
    assert cfg._retention_limit(owned) == cfg.recurring_bytes
    cfg.recurring_bytes = 29 << 30
    assert cfg._retention_limit(owned) == 15 << 30
    monkeypatch.setattr(_cooperative, "pool_slack", lambda d: (25 << 30, 3 << 30))
    assert cfg._retention_limit(owned) == 3 << 30
    assert cfg._retention_limit(replace(owned, compute_processes=2)) == 5 << 30
    assert cfg._retention_limit(replace(owned, compute_processes=None)) == 5 << 30
    assert cfg._retention_limit(replace(owned, free_bytes=None)) == 256 << 20


def test_topology_load_and_memory_change_placement():
    cards = _devices()
    p = GraphProfile(
        2_000_000, 160_000_000, 160_000_000, True, 80.0, 1000, 0.5, 0.0005, 4, 4096
    )
    slow = _inventory(cards, (Link(0, 1, False, "NVLink"), Link(1, 2, False, "SYS")))
    assert _rank(p, "pr", {}, slow).count == 1
    fast = _inventory(cards, (Link(1, 2, True, "NV12", 12),))
    assert set(_rank(p, "pr", {}, fast).devices) == {1, 2}
    assert set(_rank(p, "pr", {}, fast, count=2).devices) == {1, 2}
    assert _rank(p, "bfs", {}, fast).count == 1
    other = _inventory(
        (
            replace(cards[0], compute_processes=1),
            replace(cards[1], free_bytes=1),
            cards[2],
        )
    )
    assert _rank(p, "pr", {}, other).devices == (2,)
    with pytest.raises(RuntimeError):
        _rank(p, "pr", {}, other, count=2)
    assert _rank(p, "pr", {}, other, active=(0,), count=2).count == 2
    assert _rank(p, "pr", {}, other, allowed=(0, 1)).count == 0
    assert other.idle_count == 1
    assert replace(cards[2], utilization=None).idle is None


def test_link_width_and_partial_measurements_use_the_slowest_pair():
    cards = _devices()
    profile = GraphProfile(
        2_000_000,
        90_000_000,
        90_000_000,
        True,
        45,
        1024,
        1.0,
        0.000512,
        4,
        4096,
        remote_source_fraction=0.67,
    )
    links = [Link(0, 1, True, "NV2", 2), Link(1, 2, True, "NV12", 12)]
    plan = _rank(profile, "pr", {}, _inventory(cards, links), count=2)
    assert set(plan.devices) == {1, 2}
    assert plan.candidates[0].estimated_link_gbs > plan.candidates[1].estimated_link_gbs
    assert plan.candidates[0].transfer_gbs is None
    # A slow measurement on a fast-looking path wins over the width prior.
    links[1] = replace(links[1], transfer_gbs=1.25)
    pair = _rank(profile, "pr", {}, _inventory(cards, links), count=2)
    assert set(pair.devices) == {0, 1}
    triple = _rank(profile, "pr", {}, _inventory(cards, links), count=3)
    assert triple.candidates[0].transfer_gbs is None
    assert triple.candidates[0].estimated_link_gbs == 1.25
    links = [replace(link, transfer_gbs=2.5) for link in links] + [
        Link(0, 2, False, "SYS", transfer_gbs=1.5)
    ]
    result = _rank(profile, "pr", {}, _inventory(cards, links), count=3)
    assert result.candidates[0].transfer_gbs == 1.5
    assert result.candidates[0].estimated_link_gbs is None
    assert result.candidates[0].path == "host staging"


def test_independent_sources_use_host_links_not_the_peer_route():
    g = GraphProfile(300_000, 500_000, 500_000, True, 5 / 3, 43, 2, 0.00014, 4, 4096)
    cards = tuple(replace(d, pcie_gen=4, pcie_width=16) for d in _devices())
    slow = replace(cards[0], pcie_gen=3, pcie_width=4)
    fast_link = Link(0, 1, True, "NV12", 12)
    topology = _inventory((slow,) + cards[1:], (fast_link,))
    pair = _rank(g, "sssp", dict(sources=[1, 2]), topology, dense=True)
    assert set(pair.devices) == {1, 2}
    assert "2 independent sources" in pair.reason
    assert "MiB" in pair.reason
    assert _rank(g, "sssp", dict(sources=[1]), topology, dense=True).count == 1
    assert _rank(g, "sssp", dict(sources=[1, 2]), topology, dense=False).count == 1


def test_bandwidth_and_measurements():
    devices = _devices()
    weak = replace(devices[0], name="Low bandwidth", memory_bus_bits=128, sm_count=10)
    inventory = _inventory((weak, devices[1]))
    profile = eg.gpu.graph_profile(_csr())
    assert _rank(profile, "bfs", {}, inventory).devices == (1,)
    assert _rank(
        profile, "bfs", {}, inventory, measured={(1,): 3.1, (1, 0): 3.0}
    ).devices == (1,)
    assert _rank(
        profile, "bfs", {}, inventory, measured={(1,): 4.2, (1, 0): 3.0}
    ).devices == (1, 0)
    with pytest.raises(ValueError):
        _rank(profile, "bfs", {}, inventory, count=True)


def test_bounded_profile_with_custom_labels():
    g = eg.Graph()
    g.add_edges_from([("a", "z"), ("z", "z"), ("z", "b"), ("b", "c")])
    profile = eg.gpu.graph_profile(g, sample_edges=5)
    assert (profile.nodes, profile.edges, profile.arcs, profile.max_degree) == (
        4,
        4,
        7,
        4,
    )
    assert 0 < profile.diameter_lower_bound <= 3 and profile.sampled_arcs <= 5
    assert eg.gpu.graph_profile(_csr()).diameter_lower_bound == 2
    assert eg.gpu.graph_profile(eg.Graph()).mean_degree == 0


@pytest.mark.parametrize("preset", ["w1", "w2", "w3", "q3"])
def test_compact_presets_bind_graph_state_and_arguments_per_call(preset):
    from easygraph.gpu._pipeline import _compile
    from easygraph.gpu._pipeline import _expand

    n = {"w2": 2, "w3": 3}.get(preset, 1)
    graphs = tuple(_csr() for _ in range(n))
    name, steps, _ = _expand(graphs, preset.upper(), None)
    for sources in (tuple(range(n)), (3,) * n, (np.int64(1),) * n):
        for output in ("array", "python", "cupy"):
            for weight in (None, "weight"):
                settings = (name, weight, sources, output)
                jobs = _compile(graphs, steps, *settings)
                expected = _compile(graphs, list(steps), *settings)
                assert jobs == expected
                kwargs = [j[4] for j in jobs if j is not None]
                assert len({id(v) for v in kwargs}) == len(kwargs)
                for kw in kwargs:
                    kw["changed"] = True
                assert _compile(graphs, steps, *settings) == expected
    for weight, src, output in (
        ("cost", 0, "array"),
        ("weight", -1, "array"),
        ("weight", 0, "invalid"),
    ):
        errors = []
        for seq in (steps, list(steps)):
            with pytest.raises(ValueError) as err:
                _compile(graphs, seq, name, weight, (src,) * n, output)
            errors.append(err.value.args)
        assert errors[0] == errors[1]


@pytest.mark.parametrize("dry_run", [False, True])
def test_missing_workflow_source_identifies_graph_before_updates(cpu, dry_run):
    g = _csr()
    before = g._weight.copy()
    generation = g._mutation_generation
    with pytest.raises(ValueError, match="Source node -1 for bfs is not in graph 0"):
        g.run("w1", source=-1, dry_run=dry_run)
    with pytest.raises(ValueError, match="Source node 9 for sssp is not in graph 0"):
        g.run([("sssp", {"sources": [0, 9]})], source=0, dry_run=dry_run)
    with pytest.raises(ValueError, match="Source node 9 for bfs is not in graph 1"):
        eg.gpu.run(
            (g, _csr()),
            "w2",
            graph_sources=(0, 9),
            updates=[[(0, 1, 7)], [(0, 2, 9)]],
            dry_run=dry_run,
        )
    assert g._mutation_generation == generation
    np.testing.assert_array_equal(g._weight, before)


def test_text_sources_and_mirrored_cost_edits(cpu):
    g = eg.Graph()
    g.add_weighted_edges_from(
        [("001", "1", 2), ("1", "Port A", 2), ("001", "Port A", 12), ("1", "港", 7)]
    )
    for source in ("missing", 1):
        with pytest.raises(
            ValueError, match=f"Source node {source!r} for sssp is not in graph 0"
        ):
            g.run("sssp", source=source)
    snapshot = _inventory(_devices()[:2])
    for sequence in ("sssp", "w1"):
        plan = g.run(sequence, source="001", count=2, snapshot=snapshot, dry_run=True)
        assert plan.offline and plan.devices == (0, 1)
    before = g.run(["bfs", "sssp"], source="001")
    assert before.last("bfs") == {"001": 0, "1": 1, "Port A": 1, "港": 2}
    assert g.run("sssp", source="Port A").last("sssp")["Port A"]["001"] == 4
    g["001"]["Port A"]["weight"] = 0.125
    updated = g.run([("sssp", {"sources": ["001", "Port A"]})]).last("sssp")
    assert updated["001"]["Port A"] == updated["Port A"]["001"] == 0.125
    assert updated["001"]["港"] == 9
    assert before.last("sssp")["001"] == {"001": 0, "1": 2, "Port A": 4, "港": 9}


@pytest.mark.parametrize("stream", [False, True])
def test_q3_uses_current_costs_but_w1_stays_unweighted(cpu, stream):
    g = eg.gpu.from_csr([0, 2, 3, 4], [1, 2, 0, 0], [1, 2, 1, 1])
    for name, updates, a, b in (
        ("q3", [[]], 1, 2),
        ("q3", [[(0, 1, 0)]], 0, 2),
        ("w1", None, 1, 1),
        ("q3", [[(0, 2, 0)]], 0, 0),
    ):
        delivered = []
        options = dict(keep="none", on_step=delivered.append) if stream else {}
        run = g.run(name, source=0, updates=updates, **options)
        steps = delivered if stream else run.steps
        ranks = [s.value for s in steps if s.operation == "pr"]
        assert len(ranks) == (2 if name == "w1" else 1)
        row = [0, a / (a + b), b / (a + b)] if a + b else [1 / 3] * 3
        transition = np.array([row, [1, 0, 0], [1, 0, 0]])
        for score in ranks:
            assert score.shape == (3,)
            assert (
                np.abs(score - (0.85 * (transition.T @ score) + 0.15 / 3)).sum()
                < 1.00001e-6
            )
    assert g._mutation_generation == 2


@pytest.mark.parametrize("kind", ["Graph", "DiGraph", "GraphC", "DiGraphC"])
def test_graph_workload_preserves_labels_and_plan(cpu, kind):
    if kind.endswith("C"):
        pytest.importorskip("cpp_easygraph")
    g = getattr(eg, kind)()
    g.add_edge("a", "b", weight=4)
    g.add_edge("b", "c", weight=3)
    plan = g.run(source="a", cycles=1, dry_run=True)
    assert [s.operation for s in plan.steps] == ["pr", "wcc", "bfs", "sssp"]
    one = g.run("w1", source="a", cycles=1)
    assert [s.operation for s in one.steps] == [s.operation for s in plan.steps]
    ref = eg.gpu.run(g, ["bfs", "sssp"], source="a")
    for op in ("bfs", "sssp"):
        np.testing.assert_equal(one.last(op), ref.last(op))
    if not kind.endswith("C"):
        assert one.last("sssp")["a"]["c"] == 7
        g["a"]["b"]["weight"] = 1
    paths = g.run([eg.bfs, "sssp"], source="a", output="array")
    np.testing.assert_array_equal(paths.last("bfs"), [0, 1, 2])
    np.testing.assert_array_equal(
        paths.last("sssp"), [[0, 4, 7]] if kind.endswith("C") else [[0, 1, 4]]
    )
    with pytest.raises(ValueError, match="Expected 2 graph"):
        g.run("w2", source="a")


def test_w1_rechecks_unit_weights_and_sources(cpu):
    graph = _csr()
    weighted = graph.run("w1", source=0, cycles=1)
    assert weighted.last("sssp")[0, 3] == 5
    simple = graph.run("w1", source=1, weight=None, cycles=1)
    assert simple.last("sssp")[0, 3] == 2
    assert simple.cache["shared_traversals"] == 1
    graph.update_weights([(0, 2, 1), (2, 3, 1)])
    unit = graph.run("w1", source=0, cycles=1)
    assert unit.cache["shared_traversals"] == 1
    assert unit.last("sssp")[0, 3] == 2
    graph.update_weights([(2, 3, 5)])
    revised = graph.run("w1", source=0, cycles=1)
    assert revised.last("sssp")[0, 3] == 6
    assert revised.last("bfs")[3] == 2
    assert weighted.last("sssp")[0, 3] == 5
    assert "shared_traversals" not in revised.cache


def test_compact_ownership_cpu_presets_and_sparse_changes(cpu):
    offsets = np.array([0, 2, 3, 4, 4, 4])
    cols = np.array([1, 2, 2, 3])
    weights = np.array([1, 4, 1, 3])
    graph = eg.gpu.from_csr(offsets, cols, weights)
    offsets.fill(0)
    cols.fill(0)
    weights.fill(0)
    run = graph.run(source=0)
    assert [x.operation for x in run.steps] == ["pr", "wcc", "bfs", "sssp"] * 2
    assert all(x.backend == "default" for x in run.steps)
    np.testing.assert_array_equal(run.last("bfs"), [0, 1, 1, 2, -1])
    np.testing.assert_array_equal(run.last("sssp"), [[0, 1, 2, 5, np.inf]])
    np.testing.assert_array_equal(run.last("wcc"), [0, 0, 0, 0, 4])
    assert abs(sum(run.last("pr")) - 1) < 1e-12
    second = _csr()
    r = eg.gpu.run(
        (graph, second),
        "w2",
        source=0,
        output="array",
        updates=[[(0, 2, 0.25)], [(0, 2, 3.0), (0, 2, 0.0)]],
    )
    assert r.steps[1].value[0, 3] == 3.25 and r.last("sssp")[0, 3] == 3.0
    assert r.steps[3].generation == 1 and r.steps[-1].generation == 2
    assert run.last("sssp")[0, 3] == 5.0
    w3 = eg.gpu.run(
        (graph, second, _csr()), "w3", source=0, keep="last", output="array"
    )
    assert len(w3.steps) == 24
    assert sum(s.value is not None for s in w3.steps) == 1
    assert w3.last("sssp")[0, 3] == 5.0
    assert second.run("bfs", source=0, output="python").steps[0].value == {
        0: 0,
        1: 1,
        2: 1,
        3: 2,
    }


@pytest.mark.parametrize(
    "offsets,cols,weights",
    [
        ([1, 1], [], None),
        ([0, 2], [0, 0], None),
        ([0, 2, 2], [1, 0], None),
        ([0, 1], [1], None),
        ([0, 1], [0], [-1]),
        ([0, 1], [0], [np.nan]),
        ([0, 1], [0], [np.inf]),
        ([0, 1], [0], [2**54]),
    ],
)
def test_bad_csr_fails_before_execution(offsets, cols, weights):
    with pytest.raises(ValueError):
        eg.gpu.from_csr(offsets, cols, weights)


def test_large_csr_ownership_order_and_alignment(cpu):
    n = 1024
    rows = np.arange(n + 1, dtype=np.int32) * 256
    cols = np.tile(np.arange(256, dtype=np.int32), n)
    weights = np.full(len(cols), 3, dtype=np.uint8)
    expected = eg.gpu.from_csr(rows, cols, weights)
    # A strided or unaligned input must give the same owned, aligned result.
    raw = np.empty(cols.nbytes + 1, dtype=np.uint8)
    odd = raw[1:].view(np.int32)
    odd[:] = cols
    other = eg.gpu.from_csr(rows, odd, weights)
    assert eg.gpu.graph_profile(expected) == eg.gpu.graph_profile(other)
    assert eg.gpu.graph_profile(expected).max_degree == 256
    assert expected._col.flags.aligned and other._col.flags.aligned
    for pos, bad in ((0, -1), (256, 1), (-1, n), (-1, 254)):
        broken = cols.copy()
        broken[pos] = bad
        with pytest.raises(ValueError):
            eg.gpu.from_csr(rows, broken)
    for bad in (-1, len(cols) + 1):
        broken = rows.copy()
        broken[-2] = bad
        with pytest.raises(ValueError):
            eg.gpu.from_csr(broken, cols)
    with pytest.raises(ValueError):
        eg.gpu.from_csr(rows, cols, weights[:-1])
    rows.fill(0)
    cols.fill(0)
    weights.fill(0)
    assert expected.has_edge(n - 1, 255) and expected._weight[-1] == 3


def test_large_csr_row_spans_tiles_and_tails(cpu):
    # One long row, empty ranges and two short rows with decreasing first IDs.
    width = (1 << 18) + 5
    n = width + 23
    ids = np.concatenate([np.arange(x, dtype=np.int32) for x in (width, 3, 21)])
    offsets = np.full(n + 1, len(ids), dtype=np.int32)
    offsets[:6] = [0, 0, width, width, width + 3, width + 3]
    graph = eg.gpu.from_csr(offsets, ids)
    np.testing.assert_array_equal(graph._col, ids)
    assert eg.gpu.graph_profile(graph).max_degree == width
    for pos in (1, 15, 16, 17, 16383, 16384, 32768, width - 1, width + 1, len(ids) - 1):
        previous = ids[pos]
        ids[pos] = ids[pos - 1]
        with pytest.raises(ValueError):
            eg.gpu.from_csr(offsets, ids)
        ids[pos] = previous
    ids[width] = -1
    with pytest.raises(ValueError):
        eg.gpu.from_csr(offsets, ids)
    ids[width] = 0
    ids[-1] = n
    with pytest.raises(ValueError):
        eg.gpu.from_csr(offsets, ids)


@pytest.mark.parametrize(
    "rows,cols", [("i8", "i8"), ("i4", "u8"), ("u8", "i4"), ("u4", "u4")]
)
def test_csr_validates_original_width_before_narrowing(cpu, rows, cols):
    # Invalid IDs that look valid in the low word must never wrap into
    # the graph. Include the high half of a vector and the final tail.
    n = (1 << 18) + 29
    ids = np.arange(n, dtype=cols)
    offsets = np.full(n + 1, n, dtype=rows)
    offsets[:2] = 0
    graph = eg.gpu.from_csr(offsets, ids)
    assert graph._row.dtype == graph._col.dtype == np.int32
    for at in (0, 9, 16384, n - 1):
        ids[at] = (
            (1 << 32) + at
            if ids.itemsize == 8
            else (-1 if cols == "i4" else (1 << 31) + at)
        )
        with pytest.raises(ValueError):
            eg.gpu.from_csr(offsets, ids)
        ids[at] = at
    if offsets.itemsize == 8:
        offsets[2] = (1 << 32) + n
        with pytest.raises(ValueError):
            eg.gpu.from_csr(offsets, ids)
    if cols == "u8":
        ids[0] = 1 << 63
        offsets[2] = n
        with pytest.raises(ValueError):
            eg.gpu.from_csr(offsets, ids)
    offsets[:] = 0
    ids[:] = 0
    assert graph.has_edge(1, n - 1)


@pytest.mark.parametrize("dtype", ["f4", "f8", "i4", "i8", "u4", "u8"])
def test_large_cost_column_validation_and_ownership(cpu, dtype):
    n = 2048
    ids = np.tile(np.arange(512, dtype=np.int32), n)
    offsets = np.arange(n + 1, dtype=np.int32) * 512
    costs = np.ones(len(ids), dtype=dtype)
    errors = []
    if costs.dtype.kind == "f":
        costs[:2] = [-0.0, np.nextafter(costs.dtype.type(0), costs.dtype.type(1))]
        errors.extend([-costs[1], np.nan, np.inf, -np.inf])
    else:
        if costs.dtype.kind == "i":
            errors.append(-1)
        if costs.dtype.itemsize == 8:
            costs[0] = (1 << 53) // n
            errors.extend([int(costs[0]) + 1, np.iinfo(costs.dtype).max])
    graph = eg.gpu.from_csr(offsets, ids, costs)
    assert graph._weight.dtype == costs.dtype
    assert graph._weight[:2].tobytes() == costs[:2].tobytes()
    costs[0] = 3
    assert graph._weight[0] != 3
    for bad in errors:
        costs[-1] = bad
        with pytest.raises(ValueError):
            eg.gpu.from_csr(offsets, ids, costs)


def test_parallel_csr_copy_checks_empty_ranges_and_boundaries(cpu):
    n, width = 8192, 1024
    offsets = np.maximum(0, np.arange(n + 1, dtype=np.int32) - n // 2) * width
    ids = np.tile(np.arange(width, dtype=np.int32), n // 2)
    weights = np.full(len(ids), 7, dtype=np.uint8)
    weights[0], weights[-1] = 0, 255
    g = eg.gpu.from_csr(offsets, ids, weights)
    profile = eg.gpu.graph_profile(g)
    assert profile.mean_degree == width / 2
    assert profile.degree_cv == 1.0 and profile.max_degree == width
    assert g._range == (0, 255)
    weights.fill(1)
    assert g._weight[0] == 0 and g._weight[-1] == 255
    # Corrupt an entry inside a later worker's range, then an offset
    # that would cause overlapping writes without a full preflight.
    boundary = len(ids) * 3 // 4
    ids[boundary] = 1
    with pytest.raises(ValueError):
        eg.gpu.from_csr(offsets, ids)
    ids[boundary] = 0
    offsets[7 * n // 8] = 1
    with pytest.raises(ValueError):
        eg.gpu.from_csr(offsets, ids)
    assert g.has_edge(7 * n // 8, 0)


def test_validation_precedes_all_writes(cpu):
    g = _csr()
    for changes in ([[(0, 1, 0)], [(0, 3, 1)]], [[(0, 1, 0)], [(0, 1, np.nan)]]):
        with pytest.raises(ValueError):
            eg.gpu.run((g, g), "w2", source=0, updates=changes)
    assert g._mutation_generation == 0
    with pytest.raises(ValueError, match="Source node 9 for bfs is not in graph 0"):
        g.run(["pr", "bfs"], source=9)
    with pytest.raises(ValueError):
        g.run("mst")
    with pytest.raises(ValueError):
        g.run("bfs", source=0, devices=[0], count=1)


def test_sparse_duplicate_batch_is_atomic_with_or_without_native(cpu, monkeypatch):
    from easygraph.gpu import _prepared_graph

    for native in (True, False):
        if not native:
            monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
        g = _csr()
        batch = [(0, 1, 5), (0, 2, 3)] * 64
        for bad in ((0, 3, 0), (2**99, 0, 0), (0, 2, 2**98), (0, 1, -1.0)):
            with pytest.raises(ValueError):
                g.update_weights(batch + [bad])
        with pytest.raises(ValueError):
            eg.gpu.run(
                (g, g), "w2", source=0, updates=[batch, batch + [(0, 1, np.nan)]]
            )
        assert g._mutation_generation == 0
        np.testing.assert_array_equal(g._weight, [1, 4, 1, 3])
        g.update_weights(tuple(batch + [[0, 1, 0], (0, 2, 2.0)]))
        assert g._weight.dtype == np.uint8
        np.testing.assert_array_equal(g._weight, [0, 2, 1, 3])
        g.update_weights(batch + [(0, 2, 0.125)])
        assert g._weight.dtype == np.float64
        np.testing.assert_array_equal(g._weight, [5, 0.125, 1, 3])
        g.update_weights(batch + [(0, 2, np.float32(0.25))])
        g.update_weights(iter([(0, 1, 3), (1, 2, 8)]))
        np.testing.assert_array_equal(g._weight, [3, 0.25, 8, 3])


def test_custom_labels_and_context_restoration(cpu):
    g = eg.DiGraph()
    g.add_nodes_from(["alone", "a", "c", "b"])
    g.add_edges_from([("a", "b", {"cost": 2}), ("b", "c", {"cost": 3})])
    r = eg.gpu.run(
        g,
        ["bfs", ("sssp", {"sources": ["a", "b", "a"], "weight": "cost"}), "wcc"],
        source="a",
        output="array",
    )
    np.testing.assert_array_equal(r.last("bfs"), [-1, 0, 2, 1])
    np.testing.assert_allclose(
        r.last("sssp"), [[np.inf, 0, 5, 2], [np.inf, np.inf, 3, 0]]
    )
    np.testing.assert_array_equal(r.last("wcc"), [0, 1, 1, 1])
    assert eg.bfs(g, "b") == {"b": 0, "c": 1}
    with pytest.raises(RuntimeError):
        with eg.gpu.use(devices=[0]):
            eg.bfs(g, "b")
    assert eg.bfs(g, "a") == {"a": 0, "b": 1, "c": 2}


def test_models_and_measured_transfer_rates_change_placement(monkeypatch):
    from easygraph.gpu import _link_probe

    # A compute-bound FP64 request can prefer the slower-clocked accelerator.
    a = replace(_devices()[0], cores=6912, fp32_per_fp64=2)
    b = replace(
        _devices()[1],
        name="GeForce",
        sm_count=128,
        memory_mhz=10500,
        memory_bus_bits=384,
        clock_mhz=2520,
        cores=16384,
        fp32_per_fp64=64,
    )
    profile = GraphProfile(
        3_000_000,
        210_000_000,
        210_000_000,
        True,
        70,
        1000,
        1.0,
        1 / 3000,
        6,
        4096,
        1,
        0.95,
    )
    assert _rank(profile, "pr", {}, _inventory((b, a)), count=1).devices == (0,)
    cards = (a, replace(a, id=1, uuid="second", pci_bus="second"))
    slow_link = Link(0, 1, True, "NVLink", transfer_gbs=1.5)
    fast_link = replace(slow_link, transfer_gbs=200.0)
    assert _rank(profile, "pr", {}, _inventory(cards, (slow_link,))).count == 1
    plan = _rank(profile, "pr", {}, _inventory(cards, (fast_link,)))
    assert plan.count == 2 and plan.candidates[0].transfer_gbs == 200.0

    # A busy peer must stay untouched, even for an explicit bandwidth probe.
    from easygraph.gpu import _inventory as inventory

    slow_cards = (cards[0], replace(cards[1], compute_processes=1))
    visible = _inventory(slow_cards, (slow_link,))
    monkeypatch.setattr(inventory, "mygpu", lambda: visible)
    called = []
    monkeypatch.setattr(_link_probe, "_rate", lambda *args: called.append(args) or 10.0)
    monkeypatch.setattr(_link_probe, "_samples", {})
    assert "skipped" in eg.gpu.benchmark_links().message
    with pytest.raises(RuntimeError):
        eg.gpu.benchmark_links(devices=[0, 1])
    assert called == []
    visible = _inventory(cards, (replace(slow_link, transfer_gbs=None),))
    measured = eg.gpu.benchmark_links()
    assert measured.links[0].transfer_gbs == 10.0 and len(called) == 2
    assert (
        _link_probe._attach((a, b), visible.links, visible.driver)[0].transfer_gbs
        is None
    )


def test_smi_fallback_respects_reordered_cuda_mask(monkeypatch):
    from easygraph.gpu import _inventory as inv

    devices = (replace(_devices()[0], uuid="c"), replace(_devices()[1], uuid="a"))
    links = (Link(0, 1, True, "unknown"),)
    table = (
        "\t\x1b[4mGPU0 GPU1 GPU2 CPU Affinity\x1b[0m\n"
        "GPU0 X PIX NV12 0-27\nGPU1 PIX X SYS 0-27\nGPU2 NV12 SYS X 28-55\n"
    )

    def smi(args):
        if args[0] == "topo":
            return table
        return "GPU-a, 0, 4, 16\nGPU-b, 1, 5, 16\nGPU-c, 2, 3, 8\n"

    monkeypatch.setattr(inv, "_smi", smi)
    observed, paths = inv._smi_topology(devices, links)
    assert [d.pcie_width for d in observed] == [8, 16]
    assert paths == (Link(0, 1, True, "NV12", 12),)
    # A one-sided response does not prove a path. Unknown MIG UUIDs must
    # never inherit a physical device's properties by ordinal.
    table = table.replace("NV12 SYS", "PHB SYS")
    assert inv._smi_topology(devices, links)[1] == links
    unknown = (replace(devices[0], uuid="mig"), devices[1])
    assert inv._smi_topology(unknown, links)[0][0].pcie_width is None


def test_profile_summary_and_compact_signatures(monkeypatch):
    import inspect

    from easygraph.gpu import _prepared_graph
    from easygraph.gpu._compact import _ENTRIES
    from easygraph.gpu._operations import function

    for op, call in _ENTRIES.items():
        real = inspect.signature(function(op, eg.DiGraph()))
        compact = inspect.signature(call)
        assert [(k, p.default) for k, p in real.parameters.items()] == [
            (k, p.default) for k, p in compact.parameters.items()
        ]
    row = np.zeros(300_004, dtype="i4")
    row[275_002:] = 3
    graph = eg.gpu.from_csr(row, [0, 3, 100])
    reference = eg.gpu.graph_profile(graph, sample_edges=20)
    assert reference.max_degree == 3 and reference.diameter_lower_bound == 1
    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    assert reference == eg.gpu.graph_profile(graph, sample_edges=20)


def test_compact_route_independent_of_machine_learning_imports():
    import os
    import subprocess

    code = """
import sys
import easygraph as eg
g=eg.gpu.from_csr([0,2,3,4], [1,2,2,0])
assert eg.gpu.graph_profile(g).edges==4
assert g.run(source=0).last("bfs").tolist()==[0,1,1]
assert "torch" not in sys.modules
assert "easygraph._legacy_exports" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        check=True,
    )


def test_sparse_matrix_ownership_zero_weight_and_isolate(cpu):
    from scipy.sparse import csr_matrix

    a = csr_matrix(([0.0, 2.0, 9.0], ([0, 1, 0], [1, 2, 2])), shape=(4, 4))
    graph = eg.gpu.from_csr(a)
    a.data.fill(100)
    a.indices.fill(0)
    first = graph.run(["bfs", "sssp", "wcc"], source=0)
    np.testing.assert_array_equal(first.last("bfs"), [0, 1, 1, -1])
    np.testing.assert_array_equal(first.last("sssp"), [[0, 0, 2, np.inf]])
    np.testing.assert_array_equal(first.last("wcc"), [0, 0, 0, 3])
    with pytest.raises(ValueError):
        eg.gpu.from_csr(csr_matrix((3, 4)))
    with pytest.raises(ValueError):
        eg.gpu.from_csr(csr_matrix((3, 3)).tocsc())


def test_compact_pr_preserves_extreme_finite_transition_rows(cpu):
    # Each nonempty row has the same probabilities as the unweighted case.
    tiny = np.nextafter(0.0, 1.0)
    offsets, indices = [0, 2, 2, 4, 4], [1, 2, 1, 3]
    g = eg.gpu.from_csr(offsets, indices, [1.0e308, 1.0e308, tiny, tiny])
    expected = eg.gpu.from_csr(offsets, indices)
    steps = [("pr", {"weight": "weight", "tol": 1.0e-13})]
    np.testing.assert_allclose(
        g.run(steps).last("pr"), expected.run(steps).last("pr"), rtol=1.0e-13
    )


def test_cpu_steps_have_independent_results_and_bounded_repr(
    cpu, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    graph = _csr()
    result = graph.run(["bfs", "bfs", "sssp"], source=0)
    assert [s.operation for s in result.steps] == ["bfs", "bfs", "sssp"]
    assert all(s.backend == "default" and s.elapsed_ms >= 0 for s in result.steps)
    np.testing.assert_array_equal(result.steps[0].value, [0, 1, 1, 2, -1])
    result.steps[0].value[0] = 100
    np.testing.assert_array_equal(result.last("bfs"), [0, 1, 1, 2, -1])
    np.testing.assert_array_equal(result.last("sssp"), [[0, 1, 2, 5, np.inf]])
    assert "3 steps" in repr(result)
    assert "array" not in repr(result.steps)
    np.testing.assert_array_equal(graph.run("wcc").last("wcc"), [0, 0, 0, 0, 4])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("directed", [False, True])
def test_sampled_cut_with_label_order_loops_and_bounded_lookup(directed, monkeypatch):
    from easygraph.gpu import _planner
    from easygraph.gpu import _prepared_graph
    from easygraph.gpu._prepared_graph import DeviceViews
    from easygraph.gpu._prepared_graph import PreparedGraph

    n = 4096
    labels = [str((u * 17) % n) for u in range(n)]
    g = eg.DiGraph() if directed else eg.Graph()
    g.add_nodes_from(labels)
    g.add_edges_from((labels[i], labels[i + n // 2]) for i in range(n // 2))
    g.add_edge(labels[1], labels[1])
    # A profile sample can be substantially smaller than the graph.
    p = eg.gpu.graph_profile(g, sample_edges=64)
    assert p.remote_source_fraction == (0.5 if directed else 1.0)
    assert p.edges == n // 2 + 1 and p.max_degree == (2 if directed else 3)
    state = PreparedGraph(g, DeviceViews(0))
    assert _planner._profile(g, 64, prepared=state) == p
    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    assert eg.gpu.graph_profile(g, sample_edges=64) == p
    assert eg.gpu.graph_profile(g, sample_edges=0).remote_source_fraction is None


def test_hardware_pressure_and_partial_telemetry():
    # Hold the product name constant. Only the memory hierarchy, route and
    # measured bandwidth should influence a full FP64 sweep.
    cards = tuple(
        replace(d, l2_bytes=72 << 20, pcie_gen=4, pcie_width=16) for d in _devices()[:2]
    )
    p = GraphProfile(
        8_000_000, 144_000_000, 144_000_000, True, 18.0, 40, 0.5, 0.0, 4, 4096, 8, 0.82
    )
    sys = Link(0, 1, False, "SYS")
    fast = Link(0, 1, True, "NV12", 12)
    local = _rank(p, "pr", {}, _inventory(cards, (sys,)))
    assert local.count == 1
    assert _rank(p, "pr", {}, _inventory(cards, (fast,))).count == 2
    spill = tuple(replace(d, l2_bytes=8 << 20) for d in cards)
    plan = _rank(p, "pr", {}, _inventory(spill, (sys,)))
    assert plan.count == 2
    assert (
        _rank(
            p,
            "pr",
            {},
            _inventory(tuple(replace(d, pcie_width=4) for d in spill), (sys,)),
        ).count
        == 1
    )
    partial = tuple(
        replace(d, l2_bytes=None, clock_mhz=None, memory_mhz=None, pcie_width=None)
        for d in cards
    )
    unknown = _rank(p, "pr", {}, _inventory(partial))
    assert unknown.count and all(
        np.isfinite(c.score)
        and c.score
        == pytest.approx(c.compute_score + c.launch_score + c.exchange_score)
        for c in unknown.candidates
    )
    assert (
        _rank(
            replace(p, remote_source_fraction=0.01), "pr", {}, _inventory(cards, (sys,))
        ).count
        == 2
    )


def test_source_batches_distinguish_bitsets_and_deep_graphs():
    cards = _inventory(_devices()[:2])
    graph = GraphProfile(32_768, 196_608, 393_216, False, 12.0, 24, 0.2, 0.0, 4, 4096)
    assert _rank(graph, "closeness", dict(sources=range(128)), cards).count == 1
    assert _rank(graph, "closeness", dict(sources=range(1024)), cards).count == 2
    assert _rank(graph, "closeness", dict(sources=range(32)), cards, count=2).count == 2
    mesh = GraphProfile(4096, 8064, 16128, False, 3.94, 4, 0.1, 0.0, 32, 4096)
    # Four sources can now share all barriers in one GPU launch.
    assert _rank(mesh, "sssp", dict(sources=range(4)), cards).count == 1
    multiple = _rank(mesh, "sssp", dict(sources=range(32)), cards)
    assert multiple.count == 2 and "host mapping" in multiple.reason
    assert (
        _rank(
            replace(mesh, diameter_lower_bound=3),
            "sssp",
            dict(sources=range(32)),
            cards,
        ).count
        == 1
    )


def test_revoked_devices_lose_stale_load_readings(monkeypatch):
    from easygraph.gpu import _inventory as inventory

    initial = _inventory(_devices()[:2])
    # A valid driver query can return no handle after revoking a device.
    monkeypatch.setattr(
        inventory, "_nvml", lambda devices, peers, static: (devices, (), 0, None)
    )
    lost = inventory._telemetry(initial.devices, {}, False)[0]
    assert all(
        d.idle is None and d.used_bytes is None and d.utilization is None for d in lost
    )


def test_high_load_is_excluded_even_when_process_count_is_redacted():
    p = eg.gpu.graph_profile(_csr())
    busy = replace(_devices()[0], compute_processes=None, utilization=99)
    hidden = replace(
        _devices()[1], compute_processes=None, utilization=None, free_bytes=None
    )
    other = replace(_devices()[2], context_active=True, compute_processes=2)
    assert not _rank(p, "pr", {}, _inventory((busy, other))).devices
    assert _rank(p, "pr", {}, _inventory((busy, hidden, other))).devices == (1,)
    usable = replace(
        busy,
        reserved_bytes=4 << 30,
        free_bytes=35 << 30,
        compute_processes=0,
        utilization=0,
    )
    assert usable.idle is True


def test_auto_refresh_preserves_target_identity_and_load(monkeypatch):
    from easygraph.gpu import _tuning
    from easygraph.gpu._prepared_graph import DeviceViews
    from easygraph.gpu._prepared_graph import PreparedGraph

    graph = eg.Graph()
    graph.add_nodes_from(range(512))
    g = PreparedGraph(graph, DeviceViews(4096))
    cards = _devices()[:2]
    inventory = _inventory(cards)
    measurements = []

    def timed(graph, name, params, dense, inventory):
        ids = params["sources"]
        measurements.append(len(ids))
        return {(ids[0],): 0.5}

    monkeypatch.setattr(_tuning, "_lookup", timed)

    def pick(ids, info=inventory):
        return g.placement.choose("bc", g, {"sources": ids}, (0, 1), inventory=info)[0]

    assert pick([0, 1]) == pick([0, 1]) == (0,)
    assert len(measurements) == 1
    assert pick(list(range(300))) == (0,)
    assert pick(list(range(1, 301))) == (1,)
    changed = _inventory((replace(cards[0], compute_processes=2), cards[1]))
    assert pick([0, 1], changed) == (1,)
    assert len(measurements) == 4


def test_notebook_views_are_local_escaped_and_omit_user_arrays(cpu):
    name = '<script>"a" & b</script>'
    cards = (replace(_devices()[0], name=name, uuid="private-card-id"), _devices()[1])
    info = replace(_inventory(cards, (Link(0, 1, False, "SYS"),)), driver="v1&v2")
    html = info._repr_html_()
    assert "&lt;script&gt;" in html and "<script" not in html
    assert "private-card-id" not in html and "v1&amp;v2" in html
    assert "SYS" in html and "P2P no" in html
    p = GraphProfile(5, 4, 4, True, 0.8, 2, 0.4, 0.1, 2, 5)
    plan = _rank(p, "bfs", {}, info)
    assert plan.devices == (0,)
    run = _csr().run("bfs", source=0)
    run.steps[0].value[0] = 84725203
    assert "84725203" not in repr(run) and "84725203" not in repr(run.steps)
    assert run.steps[0].operation == "bfs" and run.steps[0].backend == "default"


def test_nvml_reference_is_balanced_across_readers_and_init_failure():
    from concurrent.futures import ThreadPoolExecutor

    from easygraph.gpu._discovery import _NVMLSession

    class Library:
        NVMLError = RuntimeError
        opens = closes = 0

        def nvmlInit(self):
            self.opens += 1
            if self.opens == 1:
                raise self.NVMLError("not ready")

        def nvmlShutdown(self):
            self.closes += 1

    lib = Library()
    session = _NVMLSession()
    with pytest.raises(OSError):
        session.acquire(lib)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(session.acquire, [lib] * 20))
    assert lib.opens == 2 and lib.closes == 0
    session.close()
    session.close()
    assert lib.closes == 1


def test_wcc_chooses_by_empty_rows_and_actual_link_capacity():
    assert eg.gpu.graph_profile(_csr()).sink_fraction == 2 / 5
    cards = _devices()[:2]
    p = GraphProfile(
        20_000_000,
        600_000_000,
        600_000_000,
        True,
        30.0,
        1024,
        2.0,
        0.001,
        4,
        4096,
        1,
        0.44,
        0.14,
    )
    slow = _inventory(cards, (Link(0, 1, False, "SYS", transfer_gbs=1.0),))
    fast = _inventory(cards, (Link(0, 1, True, "NV12", 12, 180.0),))
    assert _rank(p, "wcc", {}, slow).count == 1
    assert _rank(p, "wcc", {}, fast).count == 2
    assert _rank(replace(p, sink_fraction=0), "wcc", {}, fast).count == 1
    assert _rank(p, "wcc", {}, slow, count=2).count == 2


def test_cache_overrides_keep_outer_device_constraints(monkeypatch):
    from easygraph.gpu import _cooperative as engine
    from easygraph.gpu import _inventory
    from easygraph.gpu import _link_probe
    from easygraph.gpu import _pipeline
    from easygraph.gpu import _planner
    from easygraph.gpu import _tuning

    inv = Inventory(
        _devices()[:2], (Link(0, 1, True, "NV12", 12),), 2, "test", "", True
    )
    monkeypatch.setattr(_planner, "mygpu", lambda: inv)
    monkeypatch.setattr(_inventory, "mygpu", lambda: inv)
    monkeypatch.setattr(_tuning, "mygpu", lambda: inv)

    def no_pair(*args):
        pytest.fail("the unselected GPU was probed")

    monkeypatch.setattr(_link_probe, "_rate", no_pair)
    g = _csr()
    with eg.gpu.use(devices=(1,), cache_bytes=2345, retention="lru"):
        original = engine.current()
        with _pipeline._scope(None, None, None, 1234):
            sub = engine.current()
            assert sub.requested == (1,) and sub.budget == 2345
            assert sub.cache.policy == "lru" and sub.cache.per_device_limit == 1234
        assert engine.current() is original
        assert eg.gpu.recommend(g, "wcc").devices == (1,)
        assert "skipped" in eg.gpu.benchmark_links().message
        with pytest.raises(RuntimeError, match="Cannot fit"):
            eg.gpu.tune(g, "wcc", counts=[2])
    with eg.gpu.use(count=2):
        with _pipeline._scope(None, None, 0):
            assert engine.current().count == 2


def test_ordinary_cpu_fallback_is_observable_in_and_out_of_a_sequence(cpu):
    graph = eg.Graph()
    graph.add_edge("s", "t")
    direct = eg.bfs(graph, "s")
    info = eg.gpu.last_execution()
    result = eg.gpu.run(graph, ["bfs", "wcc"], source="s")
    assert direct == result.last("bfs") == {"s": 0, "t": 1}
    assert result.last("wcc") == [{"s", "t"}]
    assert info["operation"] == "bfs" and info["backend"] == "default"
    assert info["devices"] == () and info["reason"] and info["elapsed_ms"] >= 0
    assert [s.operation for s in result.steps] == ["bfs", "wcc"]
    assert all(
        s.backend == "default" and s.devices == () and s.reason for s in result.steps
    )


def test_fresh_pcie_workflow_charges_the_first_replica():
    cards = tuple(
        replace(
            d,
            name="Ada",
            sm_count=128,
            capability=(8, 9),
            memory_mhz=10501,
            memory_bus_bits=384,
            clock_mhz=2520,
            l2_bytes=72 << 20,
            fp32_per_fp64=64,
            pcie_gen=4,
            pcie_width=16,
        )
        for d in _devices()[:2]
    )
    inv = _inventory(cards, (Link(0, 1, False, "SYS"),))
    graph = GraphProfile(
        3_000_000,
        213_000_000,
        213_000_000,
        True,
        71,
        27466,
        1.97,
        0.009,
        3,
        4096,
        1,
        0.947,
    )
    cold = _rank(graph, "pr", {}, inv, layout_calls=2)
    assert cold.count == 1 and "first upload" in cold.reason
    pipeline = replace(graph, compact=True)
    kwargs = dict(layout_calls=2, preload_weights=True)
    scheduled = _rank(pipeline, "pr", {}, inv, **kwargs)
    assert scheduled.count == 2 and "byte weights" in scheduled.reason
    assert _rank(pipeline, "pr", {}, inv, layout_calls=2).count == 1
    assert _rank(pipeline, "pr", {"max_iter": 4}, inv, **kwargs).count == 1
    assert _rank(replace(pipeline, weight_bytes=8), "pr", {}, inv, **kwargs).count == 1
    assert _rank(pipeline, "pr", {}, inv, count=1, **kwargs).count == 1
    tuned = _rank(pipeline, "pr", {}, inv, measured={(0,): 2.0, (0, 1): 2.1}, **kwargs)
    assert tuned.devices == (0,)
    slower = _inventory(cards, (Link(0, 1, False, "SYS", transfer_gbs=4.0),))
    assert _rank(pipeline, "pr", {}, slower, **kwargs).count == 1
    unknown = _inventory(tuple(replace(d, l2_bytes=None) for d in cards), inv.links)
    assert _rank(pipeline, "pr", {}, unknown, **kwargs).count == 1
    assert _rank(graph, "pr", {}, inv, layout_calls=16).count == 2
    assert _rank(graph, "pr", {}, inv).count == 2
    assert _rank(graph, "pr", {}, inv, count=2, layout_calls=1).count == 2

    web = GraphProfile(
        18_500_000,
        292_000_000,
        292_000_000,
        True,
        15.78,
        2449,
        1.74,
        0.00013,
        7,
        4096,
        0,
        0.11,
        0.16,
    )
    # A byte-cost path can still share the upload when the FP64 vector
    # spills cache. Keep the full cold estimate outside the measured range.
    repeated = replace(web, weight_bytes=1, compact=True)
    assert _rank(repeated, "pr", {}, inv, **kwargs).count == 2
    assert _rank(repeated, "pr", {}, inv, layout_calls=2).count == 1
    assert _rank(repeated, "pr", {}, inv, count=1, **kwargs).devices == (0,)
    tiny = _inventory(tuple(replace(d, l2_bytes=8 << 20) for d in cards), inv.links)
    assert _rank(repeated, "pr", {}, tiny, **kwargs).count == 1
    assert _rank(repeated, "pr", {}, unknown, **kwargs).count == 1
    assert _rank(web, "pr", {}, inv, layout_calls=2).count == 1
    assert _rank(web, "pr", {}, inv).count == 2
    assert _rank(web, "wcc", {}, inv, layout_calls=2).count == 1
    assert _rank(web, "wcc", {}, inv, count=2, layout_calls=2).count == 2
    assert _rank(web, "wcc", {}, inv).count == 2
    assert (
        _rank(web, "pr", {}, inv, layout_calls=2, measured={(0, 1): 4, (0,): 7}).count
        == 2
    )
    assert _rank(web, "scc", {}, inv, layout_calls=1).count == 1
    plan = _rank(web, "scc", {}, inv, layout_calls=16)
    assert plan.count == 2 and "one label vector" in plan.reason
    slow = _inventory(cards, (Link(0, 1, False, "SYS", transfer_gbs=0.5),))
    assert _rank(web, "scc", {}, slow).count == 1


def test_workflow_assignment_requires_resident_and_peak_workspace():
    from itertools import permutations

    from easygraph.gpu._workflow_layout import _fit

    sizes, scratch = (5, 7, 4), (2, 3, 1)
    for order in permutations(range(3)):
        choices = [{0: 1.0, 1: 1.02}] * 3

        def solve(free):
            return _fit(
                [sizes[i] for i in order],
                choices,
                10,
                free,
                [scratch[i] for i in order],
            )

        # Only the 5 + 4 layouts can be grouped. Card 0 has insufficient
        # extra workspace for this pair despite its lower predicted cost.
        assert solve({0: 10, 1: 11}) == tuple((1, 0, 1)[i] for i in order)
        assert not solve({0: 10, 1: 10})
        choices[order.index(1)] = {1: 1.02}
        assert not solve({0: 10, 1: 11})


def test_recommendation_does_not_offer_unusable_compact_or_dense_operations():
    for name, kw in [
        ("mst", {}),
        ("sssp", {"sources": [0], "target": 1}),
        ("dijkstra", {"weight": "duration"}),
    ]:
        with pytest.raises(ValueError, match="Compact inputs"):
            eg.gpu.recommend(_csr(), name, **kw)
    with pytest.raises(ValueError, match="array output"):
        eg.gpu.recommend(eg.Graph(), "clustering", nodes=[0], output="array")


def test_nvlink_route_requires_matching_endpoints_or_bidirectional_pair_evidence():
    from types import SimpleNamespace

    from easygraph.gpu._inventory import _nv_route
    from easygraph.gpu._inventory import _nvlinks
    from easygraph.gpu._planner import _pair

    cards = tuple(replace(d, pci_bus=f"0000:0{d.id}:00.0") for d in _devices())
    statuses = {}
    widths = [12, 10, 8]
    nv = SimpleNamespace(
        NVMLError=OSError,
        NVML_NVLINK_MAX_LINKS=12,
        NVML_NVLINK_DEVICE_TYPE_SWITCH=2,
        NVML_P2P_CAPS_INDEX_NVLINK=4,
        nvmlDeviceGetNvLinkState=lambda d, k: k < widths[d],
        nvmlDeviceGetNvLinkRemoteDeviceType=lambda d, k: 2,
        nvmlDeviceGetP2PStatus=lambda a, b, key: statuses.get((a, b), 1),
        nvmlDeviceGetNvLinkRemotePciInfo=lambda d, k: SimpleNamespace(
            busId=cards[1 - d].pci_bus
        ),
    )

    def inspect():
        endpoints = tuple(_nvlinks(nv, i) for i in (0, 1))
        return _nv_route(nv, 0, 1, cards[0], cards[1], endpoints)

    statuses[0, 1] = 0
    assert inspect() == (None, None, None)
    statuses[1, 0] = 0
    assert inspect() == ("NVSwitch", None, 10)
    link = Link(0, 1, True, "NVSwitch", switch_ports=10)
    assert _pair(*cards[:2], link)[1] == pytest.approx(160 * 10 / 12)
    assert _pair(*cards[:2], replace(link, peer=False))[0] == "host staging"
    assert _pair(*cards[:2], replace(link, transfer_gbs=39))[1:] == (39, True)
    inv = _inventory(cards[:2], (link,))
    assert "up to 10" in str(inv) and "up to 10" in inv._repr_html_()
    assert inv.to_dict()["links"][0]["nvlinks"] is None
    nv.nvmlDeviceGetNvLinkRemoteDeviceType = lambda d, k: 0
    statuses.clear()
    assert inspect() == ("NV10", 10, None)
    widths[0] = 0
    assert inspect() == (None, None, None)


def test_mixed_rank_fabric_stages_only_messages_without_a_peer_route(monkeypatch):
    from types import SimpleNamespace

    from easygraph.gpu import _rank_exchange as exchange

    pairs = []

    def direct(pid, devices):
        pairs.append(devices)
        return devices == (0, 1)

    monkeypatch.setattr(exchange, "can_read_peers", direct)
    monkeypatch.setattr(
        exchange,
        "_Channel",
        lambda graph, src, dest, lo, hi, x, y, ids, peer, partition, *, capture: (
            src,
            dest,
            peer,
        ),
    )
    graph = SimpleNamespace(
        n=9, host_cache=lambda *args, **kw: {(1, 0): None, (0, 1): None, (2, 1): None}
    )
    shards = [(i, 3 * i, 3 * i + 3, None, None) for i in range(3)]
    out, inc = exchange.channels(graph, shards, layouts={}, masks={})
    assert out == {0: [], 1: [], 2: [(2, 1, False)]}
    assert inc == {0: [(1, 0, True)], 1: [(0, 1, True), (2, 1, False)], 2: []}
    assert set(pairs) == {(0, 1), (1, 2)}


def test_dry_run_validates_without_touching_cuda_graph_or_current_session(monkeypatch):
    from easygraph.gpu import _cooperative as engine

    g, h = _csr(), _csr()
    generation = g._mutation_generation
    version = g._weight.copy()
    snapshot = _inventory(_devices()[:2])
    reads = []

    def inspect():
        reads.append(1)
        return snapshot

    monkeypatch.setattr(engine, "mygpu", inspect)

    def forbidden(*args, **kwargs):
        pytest.fail(
            "dry run started a kernel, activated a context or mutated the graph"
        )

    monkeypatch.setattr(engine.Configuration, "probe", forbidden)
    monkeypatch.setattr(engine.Configuration, "state", forbidden)
    monkeypatch.setattr(type(g), "_apply_changes", forbidden)
    with eg.gpu.use(devices=[1]):
        token = engine._last.set({"previous": "untouched"})
        try:
            before = eg.gpu.cache_info()
            plan = eg.gpu.run(
                [g, h],
                "w2",
                updates=[[(0, 1, 5)], [(1, 2, 500.5)]],
                source=0,
                output="array",
                beta=0,
                dry_run=True,
            )
            assert eg.gpu.last_execution() == {"previous": "untouched"}
            assert before == eg.gpu.cache_info()
        finally:
            engine._last.reset(token)
    assert isinstance(plan, eg.gpu.WorkflowPlan)
    assert (
        len(reads) == 1
        and plan.devices == (1,)
        and len(plan.steps) == 4
        and plan.cycles == 2
    )
    assert plan.updates_per_cycle == (1, 1)
    assert plan.retained_array_bytes == 2 * len(g) * (4 + 8 + 4 + 8)
    assert plan.steps[1].memory_per_device > plan.steps[0].memory_per_device
    assert g._mutation_generation == generation and np.array_equal(g._weight, version)
    assert "estimate" in repr(plan) and not plan.offline
    assert json.loads(json.dumps(plan.to_dict()))["devices"] == [1]

    seq = [("sssp", dict(sources=[1, 0, 1])), "bfs"]
    assert (
        g.run(seq, source=0, cycles=3, dry_run=True).retained_array_bytes == len(g) * 60
    )
    assert (
        g.run(seq, source=0, keep="last", dry_run=True).retained_array_bytes
        == len(g) * 4
    )
    assert g.run(seq, source=0, keep="none", dry_run=True).retained_array_bytes == 0
    with pytest.raises(ValueError, match="Explicit GPU IDs"):
        g.run("wcc", devices=[2], dry_run=True)
    with pytest.raises(TypeError, match="dry_run"):
        g.run("wcc", dry_run="no")
    with pytest.raises(ValueError, match="Source node 999 for bfs is not in graph 0"):
        g.run("bfs", source=999, dry_run=True)


def test_dry_run_distinguishes_cpu_and_fixed_count(monkeypatch):
    from easygraph.gpu import _cooperative as engine

    g = eg.Graph()
    g.add_edge(1, 2)
    monkeypatch.setattr(engine, "mygpu", lambda: _inventory(()))
    plan = eg.gpu.run(g, source=1, dry_run=True)
    assert not plan.devices and plan.retained_array_bytes is None
    assert all(not s.devices and not s.memory_per_device for s in plan.steps)
    with pytest.raises(RuntimeError, match="Cannot fit"):
        eg.gpu.run(g, source=1, dry_run=True, count=1)
    monkeypatch.setattr(engine, "mygpu", lambda: _inventory(_devices()[:2]))
    with eg.gpu.use(count=2):
        plan = eg.gpu.run(g, source=1, dry_run=True)
        assert all(len(s.devices) == 2 for s in plan.steps)


def test_sparse_edits_across_rows_have_last_write_semantics(cpu):
    rng = np.random.default_rng(2104)
    n = 11003
    # One long row, short rows, and a final empty row. Exercise multiple
    # blocks of updates and a partially filled last block.
    degree = np.r_[n - 1, rng.integers(1, 67, n - 2), 0]
    ptr = np.r_[0, degree.cumsum()]
    columns = (np.arange(ptr[-1]) - np.repeat(ptr[:-1], degree)).astype(np.int32)
    costs = np.ones(len(columns), np.uint8)
    graph = eg.gpu.from_csr(ptr, columns, costs)
    chosen = rng.integers(0, len(columns), 16413)
    chosen[-511:] = chosen[:511]
    nodes = np.searchsorted(ptr, chosen, side="right") - 1
    values = rng.integers(0, 255, len(chosen))
    batch = list(zip(nodes.tolist(), columns[chosen].tolist(), values.tolist()))
    for u, v in ((n - 1, 0), (0, n - 1), (n - 2, n - 1)):
        with pytest.raises(ValueError):
            graph.update_weights(batch + [(u, v, 8)])
        np.testing.assert_array_equal(graph._weight, costs)
    graph.update_weights(batch)
    for i, w in zip(chosen, values):
        costs[i] = w
    np.testing.assert_array_equal(graph._weight, costs)


def test_host_probe_respects_scope_identity_affinity_and_measured_priority(monkeypatch):
    from easygraph.gpu import _inventory as module
    from easygraph.gpu import _link_probe as probe

    a, b = _devices()[:2]
    b = replace(a, id=1, uuid=b.uuid, pci_bus=b.pci_bus)
    inv = _inventory((a, b), (Link(0, 1, False, "SYS"),))
    monkeypatch.setattr(module, "mygpu", lambda: inv)
    monkeypatch.setattr(probe, "_samples", {})
    monkeypatch.setattr(probe, "_host_samples", {})
    monkeypatch.setattr(probe, "_affinity", lambda: frozenset({2, 3}))
    called = []
    monkeypatch.setattr(
        probe,
        "_host_rates",
        lambda d, *args: called.append(d) or ((8.0, 12.0) if d == 0 else (22.0, 21.0)),
    )
    monkeypatch.setattr(probe, "_rate", lambda *a: 10.0)
    with eg.gpu.use(devices=[1]):
        one = eg.gpu.benchmark_links(include_host=True)
        assert called == [1] and one.devices[1].upload_gbs == 22.0
        assert one.devices[0].upload_gbs is None
    both = eg.gpu.benchmark_links(include_host=True)
    assert called == [1, 0, 1]
    assert "GPU -> host" in str(both)
    assert both.to_dict()["devices"][0]["download_gbs"] == 12.0
    swapped = probe._attach_host((replace(b, id=0), replace(a, id=1)), inv.driver)
    assert swapped[0].upload_gbs == 22.0 and swapped[1].upload_gbs == 8.0
    p = GraphProfile(
        1_000_000, 12_000_000, 12_000_000, True, 12, 333, 2.0, 0.001, 5, 4096
    )
    assert _rank(p, "bfs", {}, one).devices == (0,)
    ranked = _rank(p, "bfs", {}, both)
    assert ranked.devices == (1,) and "host transfers" in ranked.reason
    assert _rank(p, "bfs", {}, both, measured={(0,): 1.0, (1,): 2.0}).devices == (0,)
    monkeypatch.setattr(probe, "_affinity", lambda: frozenset({1}))
    assert probe._attach_host((a, b), inv.driver) == (a, b)


def test_large_sparse_patches_preserve_last_value_and_atomicity():
    rng = np.random.default_rng(477)
    n = 16127
    offsets = np.arange(n + 1, dtype=np.int32)
    cols = (offsets[:-1] + 1) % n
    g = eg.gpu.from_csr(offsets, cols, np.ones(n, dtype="u1"))
    edits = [
        (u, (u + 1) % n, i % 10)
        for i, u in enumerate(rng.integers(0, n, 20000).tolist())
    ]
    # Iterate to force the ordinary Python validation path as the reference.
    positions, values = g._changes(iter(edits))
    actual = g._changes(edits)
    np.testing.assert_array_equal(actual[0], positions)
    np.testing.assert_array_equal(actual[1], values)
    for invalid in (
        (n - 1, 1, 11),
        (n, 0, 3),
        (11, 12, -2),
        (0, 1, np.inf),
        (1, 2, 1 << 53),
    ):
        with pytest.raises(ValueError):
            g.update_weights([*edits, invalid])
        assert g._mutation_generation == 0
        np.testing.assert_array_equal(g._weight, 1)
    g.update_weights(edits)
    assert g._mutation_generation == 1
    expected = np.ones(n, dtype="u1")
    expected[positions] = values
    np.testing.assert_array_equal(g._weight, expected)


def test_component_merge_root_uses_only_its_data_paths():
    cards = _devices()
    graph = GraphProfile(
        3_000_000,
        90_000_000,
        90_000_000,
        True,
        30,
        900,
        1,
        0.0003,
        4,
        4096,
        1,
        0.65,
        0.15,
    )
    links = (
        Link(0, 1, True, "NV12", 12, transfer_gbs=142),
        Link(1, 2, True, "NV12", 12, transfer_gbs=120),
        Link(0, 2, False, "SYS", transfer_gbs=6),
    )
    machine = _inventory(cards, links)
    wcc = _rank(graph, "wcc", {}, machine, count=3)
    assert wcc.devices == (1, 0, 2)
    assert wcc.candidates[0].transfer_gbs == 120
    assert "merge on GPU 1" in wcc.reason
    rank = _rank(graph, "pr", {}, machine, count=3)
    assert rank.candidates[0].transfer_gbs == 6
    # A slowdown between the two workers does not affect the WCC root.
    slower = _inventory(cards, (*links[:2], replace(links[2], transfer_gbs=0.1)))
    same = _rank(graph, "wcc", {}, slower, count=3)
    assert same.candidates == wcc.candidates
    assert (
        _rank(graph, "pr", {}, slower, count=3).candidates[0].score
        > rank.candidates[0].score
    )


def test_reject_small_cards_before_searching_nearby_devices(monkeypatch):
    from itertools import combinations

    from easygraph.gpu import _planner

    # More than 32 feasible devices are needed for a two-card neighborhood.
    cards = tuple(
        replace(
            _devices()[0],
            id=i,
            uuid=f"gpu-{i}",
            total_bytes=(128 << 20 if i == 0 else 40 << 30),
            free_bytes=(127 << 20 if i == 0 else 39 << 30),
        )
        for i in range(34)
    )
    links = [
        Link(i, j, True, "NV12", 12) if i == 0 else Link(i, j, True, "PIX")
        for i, j in combinations(range(len(cards)), 2)
    ]
    links[-1] = Link(32, 33, True, "NV4", 4)
    seen = []
    original = _planner._neighborhoods

    def observe(ordered, width, routes, wide):
        seen.append((width, sorted(ordered)))
        return original(ordered, width, routes, wide)

    monkeypatch.setattr(_planner, "_neighborhoods", observe)
    snapshot = _inventory(cards, tuple(links))
    plan = eg.gpu.recommend(_csr(), "pr", count=2, snapshot=snapshot)
    assert seen == [(2, list(range(1, 34)))]
    assert plan.count == 2 and set(plan.devices) == {32, 33}
    assert all(0 not in candidate.devices for candidate in plan.candidates)
    need = plan.candidates[0].memory_per_device
    assert cards[0].free_bytes < need <= min(cards[d].free_bytes for d in plan.devices)


def test_portable_link_rates_keep_physical_identity_and_live_load(
    tmp_path, monkeypatch
):
    from easygraph.gpu import _inventory as module
    from easygraph.gpu import _link_probe as probe

    a, b = [replace(d, uuid=f"physical-id-{d.id}") for d in _devices()[:2]]
    route = Link(0, 1, True, "NV12", 12)
    visible = _inventory((a, b), (route,))
    monkeypatch.setattr(module, "mygpu", lambda: visible)
    monkeypatch.setattr(probe, "_samples", {})
    monkeypatch.setattr(probe, "_host_samples", {})
    monkeypatch.setattr(probe, "_affinity", lambda: frozenset({3, 7}))
    monkeypatch.setattr(probe, "_host_rates", lambda d, *args: (10 + d, 19 - d))
    monkeypatch.setattr(probe, "_rate", lambda src, dst, *args: 141 + src)
    path = tmp_path / "links.json"
    measured = eg.gpu.benchmark_links(include_host=True, save=path)
    assert measured.links[0].transfer_gbs == 141
    data = path.read_text()
    assert "physical-id-" not in data and "utilization" not in data
    probe._samples.clear()
    probe._host_samples.clear()
    visible = _inventory((replace(b, id=0, utilization=97), replace(a, id=1)), (route,))
    imported = eg.gpu.load_links(path)
    assert imported.available == (1,)
    assert (
        imported.devices[0].upload_gbs == 11 and imported.devices[1].download_gbs == 19
    )
    assert imported.links[0].transfer_gbs == 141
    # A changed route may reuse host measurements, but never a link rate.
    visible = _inventory((a, b), (replace(route, peer=False),))
    partial = eg.gpu.load_links(path)
    assert partial.links[0].transfer_gbs is None
    assert partial.devices[1].upload_gbs == 11
    visible = replace(visible, driver="other")
    with pytest.raises(ValueError, match="No matching"):
        eg.gpu.load_links(path)
    visible = replace(visible, driver="test")
    monkeypatch.setattr(probe, "_affinity", lambda: frozenset({1}))
    with pytest.raises(ValueError, match="No matching"):
        eg.gpu.load_links(path)
    assert probe._attach((a, b), (route,), visible.driver)[0].transfer_gbs is None
    # A skipped probe must not write a new timestamp over old measurements.
    visible = replace(visible, devices=())
    with pytest.raises(RuntimeError, match="idle"):
        eg.gpu.benchmark_links(include_host=True, save=path)
    assert path.read_text() == data


@pytest.mark.parametrize("malformed", ["old", "nan", "type"])
def test_reject_stale_or_malformed_link_data(tmp_path, monkeypatch, malformed):
    import time

    from easygraph.gpu import _inventory as module
    from easygraph.gpu import _link_probe as probe

    visible = _inventory(_devices()[:2], (Link(0, 1, False, "SYS"),))
    monkeypatch.setattr(module, "mygpu", lambda: visible)
    monkeypatch.setattr(probe, "_samples", {})
    monkeypatch.setattr(probe, "_host_samples", {})
    data = {
        "format": "easygraph-links/1",
        "measured_at": time.time(),
        "pairs": {},
        "host": {},
    }
    if malformed == "old":
        data["measured_at"] -= 90000
    if malformed == "nan":
        data["pairs"]["abc"] = float("nan")
    if malformed == "type":
        data["host"]["abc"] = [True, 4]
    path = tmp_path / "file.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Expired" if malformed == "old" else "rates"):
        eg.gpu.load_links(path)
    assert not probe._samples and not probe._host_samples


def test_transfer_profile_read_limit_precedes_device_matching(tmp_path, monkeypatch):
    import io
    import time

    from easygraph.gpu import _inventory as module
    from easygraph.gpu import _link_probe as probe
    from easygraph.gpu import _link_profile

    visible = _inventory(_devices()[:2], (Link(0, 1, False, "SYS"),))
    monkeypatch.setattr(module, "mygpu", lambda: visible)
    monkeypatch.setattr(probe, "_samples", {})
    monkeypatch.setattr(probe, "_host_samples", {})
    data = {
        "format": "easygraph-links/1",
        "measured_at": time.time(),
        "bytes": 4096,
        "repeats": 3,
        "pairs": {"other": 2.5},
        "host": {"other": [8, 4]},
    }
    limit = 1 << 20
    payload = json.dumps(data).encode().ljust(limit, b" ")
    path = tmp_path / "links.json"

    class BoundedFile(io.FileIO):
        def read(self, size=-1):
            assert 0 < size <= limit + 1
            return super().read(size)

    monkeypatch.setattr(_link_profile, "open", BoundedFile, raising=False)
    for extra, reason in ((b"", "No matching"), (b" ", "1 MiB")):
        path.write_bytes(payload + extra)
        with pytest.raises(ValueError, match=reason):
            eg.gpu.load_links(path)
        assert not probe._samples and not probe._host_samples


def test_tune_all_compares_equal_width_candidates_and_honors_busy_changes(monkeypatch):
    from types import SimpleNamespace

    from easygraph.gpu import _cooperative
    from easygraph.gpu import _pipeline
    from easygraph.gpu import _planner
    from easygraph.gpu import _tuning

    graph = _csr()
    inventory = _inventory(_devices())
    elapsed = [0.0]
    observed = []

    def simulate(graph, jobs, **kwargs):
        placement = _cooperative.current().requested
        observed.append(placement)
        elapsed[0] += {
            (0,): 0.024,
            (1,): 0.009,
            (2,): 0.018,
            (0, 1): 0.014,
            (0, 2): 0.011,
            (1, 2): 0.006,
        }[placement]
        return SimpleNamespace(steps=[SimpleNamespace(backend="cooperative")])

    monkeypatch.setattr(_pipeline, "run", simulate)
    monkeypatch.setattr(_tuning, "perf_counter", lambda: elapsed[0])
    monkeypatch.setattr(_tuning, "mygpu", lambda: inventory)
    monkeypatch.setattr(_planner, "mygpu", lambda: inventory)
    with pytest.raises(ValueError, match="search"):
        eg.gpu.tune(graph, "wcc", search="unbounded")
    r = eg.gpu.tune(graph, "wcc", counts=[1, 2], search="all")
    assert r.devices == (1, 2) and len(set(observed)) == 6 and len(observed) == 30
    assert eg.gpu.recommend(graph, "wcc", count=1).devices == (1,)
    assert eg.gpu.recommend(graph, "wcc").devices == (1, 2)
    assert len([c for c in r.candidates if c.measured_ms is not None]) == 6
    busy = replace(inventory.devices[1], compute_processes=2, context_active=True)
    restricted = _inventory((inventory.devices[0], busy, inventory.devices[2]))
    assert all(
        1 not in p.devices
        for p in _planner._rank(r.graph, "wcc", {}, restricted).candidates
    )
    # An initially free device became busy between two trials.
    observed.clear()
    monkeypatch.setattr(_tuning, "mygpu", lambda: restricted if observed else inventory)
    r = eg.gpu.tune(graph, "wcc", counts=[1, 2], search="all")
    assert set(observed) == {(0,), (2,), (0, 2)}
    assert r.devices == (0, 2)
    observed.clear()
    with eg.gpu.use(devices=[2, 0]):
        assert eg.gpu.tune(graph, "wcc", counts=[1], search="all").devices == (2,)
        assert set(observed) == {(0,), (2,)}


def test_calibration_discards_partial_timings_when_hardware_changes(monkeypatch):
    from easygraph.gpu import _tuning

    a = _inventory(_devices())
    b = _inventory(tuple(replace(d, uuid="replaced") for d in a.devices))
    monkeypatch.setattr(_tuning, "mygpu", iter([a, b]).__next__)
    with pytest.raises(RuntimeError, match="hardware changed"):
        eg.gpu.tune(_csr(), "bfs", source=0, search="all")


@pytest.mark.parametrize("label", [0, "center", (0, "center")])
def test_clustering_single_label_preserves_scalar_result(label):
    g = eg.Graph()
    g.add_edges_from([(label, 6), (6, 7), (7, label)])
    assert eg.gpu.run(g, [("lcc", {"nodes": label})]).last("lcc") == pytest.approx(1.0)
    result = eg.gpu.run(g, [("lcc", {"nodes": iter([label])})]).last("lcc")
    assert result == {label: 1.0}
    if label == 0:
        csr = eg.gpu.from_csr([0, 2, 4, 6], [1, 2, 0, 2, 0, 1], directed=False)
        assert csr.run([("lcc", {"nodes": label})], output="python").last(
            "lcc"
        ) == pytest.approx(1.0)


def test_core_placement_amortizes_replication_only_with_degree_variation():
    assert eg.gpu.graph_profile(_csr()).low_degree_fraction == 2 / 5
    assert eg.gpu.graph_profile(_csr(), sample_edges=0).low_degree_fraction is None
    inventory = _inventory(
        _devices()[:2], (Link(0, 1, False, "SYS", transfer_gbs=9.0),)
    )
    p = GraphProfile(
        1_000_000,
        15_000_000,
        15_000_000,
        True,
        15.0,
        200,
        3.0,
        0.0002,
        5,
        4096,
        low_degree_fraction=0.31,
        sink_fraction=0.05,
    )
    assert _rank(p, "kcore", {}, inventory, layout_calls=1).count == 1
    assert _rank(p, "kcore", {}, inventory, layout_calls=20).count == 2
    for q in [replace(p, low_degree_fraction=0), replace(p, degree_cv=0)]:
        assert _rank(q, "kcore", {}, inventory).count == 1
        assert _rank(q, "kcore", {}, inventory, count=2).count == 2


@pytest.mark.parametrize(
    "directed,expected", [(True, [2, 2, 2, 0]), (False, [2, 1, 1, 0])]
)
def test_cpu_core_counts_loop_reciprocal_edges_and_isolate(
    cpu, monkeypatch, directed, expected
):
    from easygraph.gpu import _csr_metrics

    graph = eg.gpu.from_csr([0, 2, 4, 5, 5], [0, 1, 0, 2, 1], directed=directed)
    for native in [True, False]:
        if not native:
            monkeypatch.setattr(_csr_metrics, "_native", lambda: None)
        result = graph.run("kcore").last("kcore")
        assert result.dtype == np.int64
        np.testing.assert_array_equal(result, expected)
        assert eg.gpu.run(graph, ["kcore"]).last("kcore") == expected


def test_device_specs_follow_uuid_but_clock_load_and_memory_are_live(monkeypatch):
    from types import SimpleNamespace

    from easygraph.gpu import _inventory as devices

    sample = {
        "ClockInfo": 410,
        "NumGpuCores": 100,
        "MemoryInfo": SimpleNamespace(free=43),
    }
    reads = []

    def read(nv, name, *args):
        field = name[len("DeviceGet") :]
        reads.append(field)
        return sample.get(field)

    now = [1.0]
    monkeypatch.setattr(devices, "_nominal", {})
    monkeypatch.setattr(devices, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(devices, "_try", read)
    nv = SimpleNamespace()
    d = _devices()[0]
    first = devices._sample(nv, 7, d, True)
    assert first.cores == 100 and first.current_sm_mhz == 410
    sample.update(ClockInfo=550, NumGpuCores=200, MemoryInfo=SimpleNamespace(free=39))
    again = devices._sample(nv, 9, replace(d, id=1), True)
    assert again.cores == 100 and reads.count("NumGpuCores") == 1
    assert again.current_sm_mhz == 550 and again.free_bytes == 39
    assert devices._sample(nv, 7, replace(d, uuid="other"), True).cores == 200
    now[0] += 61
    assert devices._sample(nv, 7, d, True).cores == 200
    assert devices._spec("third", "abc", lambda: None) is None
    assert devices._spec("third", "abc", lambda: 12) == 12


def test_repeated_compact_queries_respect_warm_contexts_budget_and_busy_devices():
    from types import SimpleNamespace

    from easygraph.gpu._placement import PlacementHistory
    from easygraph.gpu._retained_views import DeviceViews

    cards = _devices()[:2]
    inv = _inventory(cards)
    p = GraphProfile(
        12000, 150000, 150000, True, 12.5, 500, 2, 0.04, 6, 4096, 1, 0.31, 0.1
    )
    graph = SimpleNamespace(
        original=_csr(), compact=True, profile=p, storage=DeviceViews(0), n=p.nodes
    )
    history = PlacementHistory()
    jobs = dict(sources=range(10), weight="weight")

    def request(snapshot, active=(0, 1), *, count=None):
        ids, row = history.choose(
            "bc",
            graph,
            jobs,
            (0, 1),
            inventory=snapshot,
            count=count,
            active=active,
            dense=True,
        )
        history.observe(row, ids, 0.003 if len(ids) == 1 else 0.001)
        return ids

    assert [request(inv) for _ in range(6)] == [(0,)] * 6
    graph.storage.capacity = 64 << 20
    assert request(inv, active=(0,)) == (0,)
    assert request(inv, count=1) == (0,)
    assert [request(inv) for _ in range(4)] == [(0, 1)] * 4
    assert request(inv) == (0, 1)
    assert "median" in history.reason
    assert request(inv, count=1) == (0,)
    busy = _inventory(
        (cards[0], replace(cards[1], context_active=True, compute_processes=2))
    )
    assert request(busy) == (0,)
    assert not history.reason.startswith("Recent median")

    # A fast second device can look slower if its initial warm calls
    # straddle a busy interval. Vary only real request latencies.
    history = PlacementHistory()
    for ms in (9, 2, 2, 2, 11, 1.5, 2.5, 2.6, 1.5, 1.5):
        ids, row = history.choose(
            "bc", graph, jobs, (0, 1), inventory=inv, active=(0, 1), dense=True
        )
        history.observe(row, ids, ms / 1000)
    assert ids == (0, 1)
    assert request(inv) == (0, 1)
    assert history.reason.startswith("Recent median")


def test_workflow_overlap_accounts_for_dependencies_cost_and_live_budgets():
    from easygraph.gpu._workflow_layout import _elapsed
    from easygraph.gpu._workflow_layout import _fit

    equal = {0: 1.0, 1: 1.0}
    blocks = [(0, equal), (1, equal)]
    together = (0, 0)
    apart = (0, 1)
    common = ([6, 4], [equal, equal], 10, {0: 15, 1: 15}, [2, 1])
    assert _elapsed(together, blocks) == 2
    assert _elapsed(apart, blocks) == 1
    assert _fit(*common) == together
    assert _fit(*common, blocks) == apart
    # Updates require collection and remove the opportunity to overlap.
    barrier = [blocks[0], None, blocks[1]]
    assert _elapsed(apart, barrier) == 2
    assert _fit(*common, barrier) == together
    assert _fit(*common, blocks, budgets={0: 6, 1: 3}) == ()
    assert _fit(*common, blocks, budgets={0: 4, 1: 6}) == (1, 0)
    # A small relative benefit is insufficient to justify another device.
    assert _fit(*common, [(0, {0: 12.0, 1: 12.0}), blocks[1]]) == together
    # The caller cannot reach graph 1 until the first graph 0 step is collected.
    assert _elapsed(apart, [blocks[0], blocks[0], blocks[1]]) == 2


def test_public_function_steps_and_identifiers(monkeypatch):
    from easygraph.gpu._operations import operation

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    G = eg.Graph()
    G.add_edges_from([("A", "B"), ("B", "C")])
    for key, name in eg.gpu.operators().items():
        assert operation(getattr(eg, name)) == operation(key)
    assert operation(eg.weakly_connected_components) == "wcc"
    assert operation(eg.gpu.ego_metrics) == "ego_metrics"
    assert operation(eg.pagerank) == "pr"
    assert eg.gpu.recommend(G, eg.pagerank).operation == "pr"

    single = eg.gpu.run(G, eg.bfs, source="A")
    assert single.last(eg.bfs) == {"A": 0, "B": 1, "C": 2}
    other = eg.gpu.run(
        G,
        [eg.pagerank, "bfs", (eg.single_source_dijkstra, {"source": "C"})],
        source="A",
    )
    assert other.last("bfs") == single.last(eg.bfs)
    assert other.last(eg.single_source_dijkstra)["A"] == 2
    assert other.last(eg.pagerank) is other.last("pr")
    pair = eg.gpu.run(
        (G, G.copy()), [(1, eg.bfs, {"source": "C"}), (0, eg.bfs)], source="A"
    )
    assert pair.last(eg.bfs, graph_index=1)["C"] == 0
    assert pair.last(eg.bfs, graph_index=0)["C"] == 2
    compact = eg.gpu.from_csr(
        np.array([0, 1, 3, 4]), np.array([1, 0, 2, 1]), directed=False
    )
    np.testing.assert_array_equal(compact.run(eg.bfs, source=0).last(eg.bfs), [0, 1, 2])

    def pagerank(graph):
        pytest.fail("an unregistered callable should not be executed")

    with pytest.raises(TypeError, match="supported easygraph function"):
        eg.gpu.run(G, [eg.pagerank, pagerank])
