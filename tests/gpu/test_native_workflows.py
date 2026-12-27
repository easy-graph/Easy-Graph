"""Native workflow planning is usable without initializing a GPU."""

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import Device
from easygraph.gpu import Inventory
from easygraph.gpu import _cooperative as engine
from easygraph.gpu._native import _rank_parameters
from easygraph.gpu._native_run import _patch
from easygraph.gpu._native_run import _prepare
from easygraph.gpu._native_run import _requests
from easygraph.gpu._pipeline import _compile
from easygraph.gpu._pipeline import _expand


def graph(directed=True):
    g = eg.DiGraph() if directed else eg.Graph()
    g.add_weighted_edges_from([("a", "b", 4), ("b", "c", 6), ("a", "c", 12)])
    g.add_node("solo")
    return g


def preview(g, sequence="w1", **kw):
    return eg.gpu.run(g, sequence, source="a", backend="native", dry_run=True, **kw)


def test_preview_preserves_scope_and_commits_nothing(monkeypatch):
    g, other = graph(), graph()
    monkeypatch.setattr(engine, "mygpu", lambda: pytest.fail("Explicit device queried"))
    with eg.gpu.use(devices=(7, 4), cache_bytes=1001, per_device_limit=401):
        plan = preview((g, other), "w2", updates=[[("a", "b", 9)], []], output="array")
        assert all(s.devices == (7, 4) for s in plan.steps)
        assert plan.per_device_limit == 401
        assert [(s.graph_index, s.operation) for s in plan.steps] == [
            (0, "bfs"),
            (0, "sssp"),
            (1, "bfs"),
            (0, "sssp"),
        ]
        assert plan.retained_array_bytes == 2 * 4 * (4 + 8 + 4 + 8)
        assert plan.updates_per_cycle == (1, 0)
        assert preview(g, output="array", keep="last").retained_array_bytes == 32
        assert preview(g, output="array", keep="none").retained_array_bytes == 0
        assert g["a"]["b"]["weight"] == 4
        assert preview((g, other, graph()), "w3").cycles == 2


def test_one_common_group_excludes_an_occupied_card(monkeypatch):
    cards = tuple(
        Device(
            i,
            "RTX",
            str(i),
            str(i),
            (8, 9),
            128,
            20 << 30,
            free_bytes=20 << 30,
            utilization=90 if i == 1 else 0,
            compute_processes=int(i == 1),
            supported=True,
        )
        for i in range(3)
    )
    snap = Inventory(cards, (), 3, "test", "test", True)
    monkeypatch.setattr(engine, "mygpu", lambda: snap)
    g = graph()
    plan = preview(g, count=2)
    assert plan.devices == (0, 2)
    assert all(s.devices == (0, 2) for s in plan.steps)
    plan = preview(g)
    assert len(plan.devices) == 1 and 1 not in plan.devices
    with pytest.raises(RuntimeError, match="common compatible"):
        preview(g, count=3)
    assert preview(g, devices=(2, 0)).steps[0].devices == (2, 0)


@pytest.mark.parametrize(
    "options",
    [
        {"devices": (0, 0)},
        {"devices": (0, 1, 2, 3, 4)},
        {"devices": (0,), "count": 1},
        {"devices": (0,), "cache_bytes": True},
        {"devices": (0,), "transfer_cache_bytes": True},
        {"devices": (0,), "transfer_cache_bytes": 2**63},
        {"devices": (0,), "transfer_cache_bytes": -1},
        {"devices": (0,), "beta": -0.1},
        {"devices": (0,), "beta": True},
        {"devices": (0,), "cache_bytes": 0, "beta": 0},
        {"devices": (0,), "retention": "typo"},
        {"devices": (0,), "output": "cupy"},
    ],
)
def test_invalid_plans(options):
    with pytest.raises(ValueError):
        preview(graph(), **options)


def test_transfer_cache_is_native_only_and_uses_a_distinct_host_limit():
    g = graph()
    with pytest.raises(ValueError, match="transfer_cache_bytes"):
        eg.gpu.run(g, "w1", devices=(0,), source="a", transfer_cache_bytes=1)
    plan = preview(g, devices=(0,), cache_bytes=0, transfer_cache_bytes=192 << 20)
    assert plan.devices == (0,) and plan.steps


@pytest.mark.parametrize(
    "options",
    [
        ["kcore"],
        [("pr", {"alpha": 1})],
        [("pr", {"max_iter": 0})],
        [("pr", {"tol": 0.5})],
        [("sssp", {"sources": ("a", "b")})],
        [("bfs", {"target": "b"})],
        [("sssp", {"weight": "cost"})],
    ],
)
def test_rejects_unrepresentable_parameters_before_launch(options):
    with pytest.raises(ValueError):
        preview(graph(), options, devices=(0,))


def test_w2_validates_all_updates_before_mutation():
    g = graph()
    with pytest.raises(ValueError, match="Unknown edge"):
        preview(
            (g, graph()),
            "w2",
            devices=(0,),
            updates=[[("a", "b", 9)], [("a", "solo", 2)]],
        )
    assert g["a"]["b"]["weight"] == 4
    with pytest.raises(ValueError, match="distinct"):
        preview((g, g), "w2", devices=(0,), updates=[[], []])


def test_validated_pagerank_parameters_are_not_overridden():
    opts = {"weight": "weight", "alpha": 0.7, "max_iter": 3500, "tol": 1e-10}
    g = graph()
    jobs = _compile(
        (g,),
        [(0, ("pr", opts)), (0, ("sssp", {"weight": None}))],
        None,
        "weight",
        ["a"],
        "python",
    )
    a, b = _requests(jobs, "weight")
    assert a[3] == "weighted_pr" and a[4] == {
        "alpha": 0.7,
        "max_iter": 3500,
        "tolerance_l1": 4e-10,
    }
    assert b[3] == "bfs"
    assert _rank_parameters({}) == {}
    for bad in (
        {"max_iter": True},
        {"max_iter": 1 << 31},
        {"alpha": float("nan")},
        {"tol": 1e-5},
        {"tolerance_l1": False},
    ):
        with pytest.raises((ValueError, TypeError)):
            _rank_parameters(bad)


@pytest.mark.parametrize(
    "directed, compact", [(True, True), (True, False), (False, False), (False, True)]
)
def test_updates_preserve_ordering_and_last_assignment(directed, compact):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_prepare_csr"):
        pytest.skip("requires native host preparation")
    if compact:
        g = eg.gpu.from_csr(
            [0, 1, 2, 2] if directed else [0, 1, 3, 4],
            [1, 2] if directed else [1, 0, 2, 1],
            directed=directed,
        )
        a, b, c = 0, 1, 2
    else:
        g = graph(directed)
        a, b, c = "a", "b", "c"
    name, steps, _ = _expand((g,), "w1", None)
    jobs = _compile((g,), steps, name, "weight", [a], "python")
    work = _requests(jobs, "weight")
    assert work[0][-1]["max_iter"] == 200
    inputs, pool, routes = _prepare((g,), work, (1, 0), "weight")
    # A build with replica-aware WCC reuses outgoing arcs. Older
    # extensions need a separate symmetric view for directed inputs.
    shared = not directed or getattr(cpp, "_eggpu_weak_replicas", False)
    topology = inputs[routes[0]["bfs"]]
    weak = inputs[routes[0]["wcc"]]
    assert len(inputs) == (2 if shared else 3)
    assert (weak is topology) == shared
    assert pool[0]._native.weighted
    assert not topology._native.weighted and not weak._native.weighted
    assert topology._native.directed == directed
    assert weak._native.directed == (directed and shared)
    updates = [(a, b, 13), (b, c, 2), (a, b, 1.25) if directed else (b, a, 1.25)]
    batch = g._changes(updates) if compact else updates
    converted = _patch(g, pool[0], batch)
    assert sorted(w for _, _, w in converted) == (
        [1.25, 2] if directed else [1.25, 1.25, 2, 2]
    )
    if compact:
        expected = pool[0].updates([(a, b, 1.25), (b, c, 2)])
    else:
        # Original weights identify both directions independently of updates().
        replacements = {4: 1.25, 6: 2}
        expected = [
            (rank, pos, replacements[old])
            for rank in range(len(pool[0].devices))
            for pos, old in enumerate(pool[0].partition_array(rank, "weights"))
            if old in replacements
        ]
    assert sorted(converted) == sorted(expected)
    assert _patch(g, pool[0], g._changes([]) if compact else []) == []


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("size", [0, 4, 20, 192])
@pytest.mark.parametrize("devices", [(2,), (4, 0, 3, 1, 2)])
def test_range_patch_translation_including_empty_ranks(directed, size, devices):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_prepare_csr"):
        pytest.skip("requires native host preparation")
    # Empty ranges at both ends and in the middle. The vertices in the two
    # active ranges have both local and halo destinations, including loops.
    nodes = [6, 7, 8, 17, 18, 19]
    arcs = [(u, v) for u in nodes for v in nodes if u == v or (u + v) % 3]
    offsets = np.r_[0, np.cumsum(np.bincount([u for u, v in arcs], minlength=25))]
    dest = [v for u, v in arcs]
    g = eg.gpu.from_csr(offsets, dest, np.ones(len(arcs)), directed=directed)
    p = g.prepare(devices=devices)
    updates = [(*arcs[i % len(arcs)], i + 0.25) for i in range(size)]
    last = {}
    for u, v, value in updates:
        key = (u, v) if directed else (min(u, v), max(u, v))
        last[key] = value
    expected = p.updates([(*edge, value) for edge, value in last.items()])
    patch = _patch(g, p, g._changes(updates))
    assert sorted(patch) == sorted(expected)
    if size:
        result = cpp.cpp_egmgpu_commit_weights_memory(p._native, "result", patch)
        ref = cpp.cpp_egmgpu_commit_weights_memory(p._native, "result", expected)
        assert result["view_signature"] == ref["view_signature"]


@pytest.mark.parametrize("replicas", [False, True])
def test_weighted_and_weak_share_one_snapshot(monkeypatch, replicas):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_prepare_csr"):
        pytest.skip("requires native host preparation")
    from easygraph.gpu._prepared_graph import PreparedGraph

    g = graph()
    monkeypatch.setattr(cpp, "_eggpu_weak_replicas", replicas, raising=False)
    ref = eg.gpu.prepare(g, devices=(1, 0), projection="weak", graph_id="graph-0-weak")
    calls = []
    original = PreparedGraph.csr

    def spy(self, *args, **kw):
        calls.append(args)
        return original(self, *args, **kw)

    monkeypatch.setattr(PreparedGraph, "csr", spy)
    name, steps, _ = _expand((g,), "w1", None)
    jobs = _compile((g,), steps, name, "weight", ["a"], "python")
    inputs, pool, routes = _prepare((g,), _requests(jobs, "weight"), (1, 0), "weight")
    weak = inputs[routes[0]["wcc"]]
    assert len(calls) == 1
    if replicas:
        assert weak is inputs[routes[0]["bfs"]]
        assert not weak.document["graph"]["weighted"]
        assert weak.document["view"]["orientation"] == "outgoing"
        assert (
            weak.document["graph"]["adjacency_count"]
            == pool[0].document["graph"]["adjacency_count"]
        )
    else:
        assert weak.document == ref.document
    assert weak.nodes is pool[0].nodes
    assert weak.index("solo") == pool[0].index("solo")


def test_public_weight_contract_stays_strict():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_prepare_csr"):
        pytest.skip("requires native host preparation")
    g = eg.gpu.from_csr([0, 1, 2], [1, 0])
    with pytest.raises(ValueError, match="no stored weights"):
        eg.gpu.prepare(g, weight="weight")
