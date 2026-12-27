"""Saved profiles must produce the same estimates without retaining the graph."""

import json

from dataclasses import replace

import numpy as np
import pytest

import easygraph as eg


def _inventory():
    card = eg.gpu.Device(
        0,
        "test",
        "u",
        "b",
        (8, 9),
        128,
        24 << 30,
        supported=True,
        free_bytes=24 << 30,
        utilization=0,
        compute_processes=0,
    )
    return eg.gpu.Inventory((card, replace(card, id=1)), (), 2, "test", "test", True)


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("shape", ["empty", "loop", "two", "sparse"])
def test_portable_graph_matches_live_graph(compact, directed, shape, tmp_path):
    rows = {
        "empty": [],
        "loop": [[0]],
        "two": [[0, 1], [0, 1]],
        "sparse": [[1], [0, 1], [], [4], [3]],
    }[shape]
    if directed and shape == "sparse":
        rows[0] = []
    if compact:
        col = np.array([v for row in rows for v in row], np.int32)
        indptr = np.cumsum([0] + [len(row) for row in rows])
        g = eg.gpu.from_csr(
            indptr, col, np.ones(len(col), dtype=np.uint8), directed=directed
        )
    else:
        g = eg.DiGraph() if directed else eg.Graph()
        labels = [f"secret-{i}" for i in range(len(rows))]
        g.add_nodes_from(labels)
        for i, row in enumerate(rows):
            for j in row:
                g.add_edge(labels[i], labels[j])
    p = eg.gpu.graph_profile(g)
    path = tmp_path / "graph.json"
    data = json.dumps(p.to_dict(), allow_nan=False)
    assert "secret-" not in data
    path.write_text(data)
    loaded = eg.gpu.read_profile(path)
    assert loaded == eg.gpu.read_profile(p.to_dict()) == p
    snapshot = _inventory()
    for name in ("pagerank", "wcc", "closeness", "kcore"):
        for cycles in (None, 1, 3):
            options = {"count": 2, "snapshot": snapshot, "cycles": cycles}
            plan = eg.gpu.recommend(loaded, name, **options)
            assert plan == eg.gpu.recommend(g, name, **options)
            assert all(c.measured_ms is None for c in plan.candidates)


def test_saved_profile_ignores_unrelated_tuning(monkeypatch):
    from easygraph.gpu import _planner
    from easygraph.gpu import _tuning

    def forbidden(*args, **kwargs):
        pytest.fail("tried to access a tuning record with no graph")

    p = eg.gpu.graph_profile(eg.path_graph(20))
    monkeypatch.setattr(_tuning, "_lookup", forbidden)
    monkeypatch.setattr(_planner, "mygpu", _inventory)
    assert eg.gpu.recommend(p, count=1).devices == (0,)
    with pytest.raises(ValueError, match="named nodes"):
        eg.gpu.recommend(p, "constraint", output="array", nodes=["x"])


def test_compact_profile_parameters():
    g = eg.gpu.from_csr([0, 1, 1], [1], directed=True)
    p = eg.gpu.graph_profile(g)
    assert p.weight_bytes == 0
    opts = {"snapshot": _inventory()}
    for key, options in [
        ("constraint", {"nodes": [2]}),
        ("mst", {}),
        ("sssp", {"target": 0}),
        ("pagerank", {"weight": "other"}),
    ]:
        with pytest.raises(ValueError):
            eg.gpu.recommend(p, key, **options, **opts)
    for view in (g, p):
        assert eg.gpu.recommend(view, "constraint", nodes=[1, 1], **opts).devices


@pytest.mark.parametrize(
    "bad",
    [
        {"nodes": True},
        {"nodes": 2**63},
        {"arcs": -1},
        {"arcs": 0},
        {"max_degree": 9},
        {"max_degree_centrality": 0.75},
        {"degree_cv": float("inf")},
        {"mean_degree": float("nan")},
        {"weight_bytes": 4},
        {"directed": 0},
        {"diameter_lower_bound": 8},
        {"sink_fraction": -0.1},
        {"remote_source_fraction": 1.01},
        {"low_degree_fraction": "0"},
        {"sampled_arcs": 1.25},
        {"sampled_arcs": 29},
        {"unit_weights": True, "weight_bytes": 0},
        {"directed": True},
    ],
)
def test_invalid_profile_never_probes_devices(bad, monkeypatch):
    from easygraph.gpu import _planner

    monkeypatch.setattr(_planner, "mygpu", lambda: pytest.fail("device probe"))
    p = eg.gpu.graph_profile(eg.path_graph(8))
    with pytest.raises(ValueError, match="profile"):
        eg.gpu.recommend(replace(p, **bad))


def test_input_files_and_scalars(tmp_path):
    p = eg.gpu.graph_profile(eg.path_graph(8), sample_edges=0)
    raw = replace(p, nodes=np.int64(8), compact=np.bool_(False)).to_dict()
    assert eg.gpu.read_profile(json.loads(json.dumps(raw))) == p
    f = tmp_path / "graph"
    for text in ['{"nodes":0,"nodes":1}', " " * 65537, "[]", "{}", "[" * 2000]:
        f.write_text(text)
        with pytest.raises(ValueError):
            eg.gpu.read_profile(f)
    with pytest.raises(ValueError):
        eg.gpu.read_profile(dict(raw, unknown=3))


def test_text_labels_and_weights_survive_offline_planning(tmp_path, monkeypatch):
    from easygraph.gpu import _planner

    monkeypatch.setattr(_planner, "mygpu", lambda: pytest.fail("unexpected GPU probe"))
    table = tmp_path / "table.csv"
    table.write_text("source,target,weight\nsecret2,secret01,2\nsecret1,secret2,3\n")
    graph, labels = eg.gpu.from_edgelist(table, relabel="text", directed=False)
    assert labels == ("secret01", "secret1", "secret2")
    assert graph[0][2]["weight"] == graph[2][0]["weight"] == 2
    assert graph[1][2]["weight"] == graph[2][1]["weight"] == 3
    with pytest.raises(ValueError, match="labels"):
        eg.gpu.from_edgelist(table, relabel="text", num_nodes=5)
    line = json.dumps(eg.gpu.graph_profile(graph).to_dict(), allow_nan=False)
    assert "secret" not in line
    saved = tmp_path / "graph.json"
    saved.write_text(line)
    p = eg.gpu.read_profile(saved)
    assert (p.nodes, p.edges, p.directed, p.arcs) == (3, 2, False, 4)
    assert p.compact and p.weight_bytes == 1 and not p.unit_weights
    machine = tmp_path / "gpu.json"
    machine.write_text(json.dumps(_inventory().to_dict()))
    options = dict(count=2, cycles=3, weight="weight")
    plan = eg.gpu.recommend(p, "pagerank", snapshot=machine, **options)
    assert plan == eg.gpu.recommend(graph, snapshot=_inventory(), **options)
    assert plan.offline and plan.devices == (0, 1)
    with pytest.raises(ValueError):
        eg.gpu.recommend(p, snapshot=machine, count=0)
    with pytest.raises(ValueError):
        eg.gpu.read_profile(machine)
    with pytest.raises((KeyError, ValueError)):
        eg.gpu.recommend(p, "unknown", snapshot=machine)


@pytest.mark.parametrize("available", [False, True])
def test_plan_uses_one_snapshot(available, tmp_path, monkeypatch):
    from easygraph.gpu import _planner

    monkeypatch.chdir(tmp_path)
    snapshot = _inventory()
    if not available:
        snapshot = replace(
            snapshot,
            devices=tuple(
                replace(d, compute_processes=2, utilization=100)
                for d in snapshot.devices
            ),
        )
    profile = eg.gpu.graph_profile(eg.path_graph(32))
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile.to_dict()))
    probes = []

    def probe():
        probes.append(1)
        return snapshot

    monkeypatch.setattr(_planner, "mygpu", probe)
    plan = eg.gpu.recommend(eg.gpu.read_profile(path))
    got = json.loads(json.dumps(plan.to_dict(), allow_nan=False))
    assert probes == [1]
    assert bool(got["devices"]) is available
    assert got["graph"] == profile.to_dict()
    assert list(tmp_path.iterdir()) == [path]


def test_recorded_groups_are_independent_without_requerying_devices(monkeypatch):
    from dataclasses import asdict

    from easygraph.gpu import _planner

    g = eg.Graph()
    g.add_edge("sensitive-a", "sensitive-b")
    inv = _inventory()
    inv = replace(
        inv,
        devices=tuple(
            replace(d, uuid=f"device-secret-{d.id}", pci_bus=f"bus-secret-{d.id}")
            for d in inv.devices
        ),
    )
    plan = eg.gpu.recommend(g, snapshot=inv)
    monkeypatch.setattr(_planner, "mygpu", lambda: pytest.fail("reprobed devices"))
    plan = replace(
        plan,
        candidates=tuple(replace(c, measured_ms=0.125) for c in plan.candidates),
    )
    values = plan.to_dict()
    assert values == asdict(plan)
    raw = json.dumps(values, allow_nan=False)
    for secret in ("device-secret", "bus-secret", "sensitive-"):
        assert secret not in raw
    values["graph"]["nodes"] = 123
    values["candidates"][0]["score"] = -1
    assert plan.graph.nodes == 2 and plan.candidates[0].score >= 0


@pytest.mark.parametrize(
    "signal,reason,zh",
    [
        ({"compute_processes": 1}, "compute process", "计算进程"),
        ({"utilization": 20}, "idle threshold", "活动率"),
        ({"memory_utilization": 8}, "idle threshold", "活动率"),
        ({"free_bytes": 11 << 30}, "95%", "空闲比例"),
        ({"utilization": None}, "unknown", "空闲状态未知"),
        ({"supported": False}, "support and availability", "运行要求"),
        ({"verified": False}, "support and availability", "运行要求"),
        ({"free_bytes": 8, "total_bytes": 8}, "enough free VRAM", "所需的显存"),
    ],
)
def test_plan_explains_failed_admission(signal, reason, zh):
    from easygraph.gpu._placement_reasons import localized

    inv = _inventory()
    source = replace(inv, devices=tuple(replace(d, **signal) for d in inv.devices))
    graph = eg.path_graph(32)
    plan = eg.gpu.recommend(graph, snapshot=source)
    assert not plan.devices and not plan.candidates and reason in plan.reason
    with pytest.raises(RuntimeError, match="Cannot fit") as err:
        eg.gpu.recommend(graph, snapshot=source, count=2)
    assert reason in str(err.value)
    assert plan.to_dict()["reason"] == plan.reason
    assert zh in localized(plan.reason)[1]


def test_plan_rechecks_busy_and_empty_inventories(monkeypatch):
    from easygraph.gpu import _planner

    graph = eg.path_graph(12)
    base = _inventory()
    busy = replace(base.devices[0], compute_processes=1)
    blocked = replace(base, devices=(busy, base.devices[1]))
    monkeypatch.setattr(_planner, "mygpu", lambda: blocked)
    assert eg.gpu.recommend(graph).devices == (1,)
    with pytest.raises(RuntimeError, match="Only 1 GPU"):
        eg.gpu.recommend(graph, count=2)
    profile = eg.gpu.recommend(graph).graph
    assert (
        "current selection"
        in _planner._rank(profile, "pr", {}, base, allowed=()).reason
    )
    for snapshot, text in (
        (replace(base, devices=()), "No GPUs are visible"),
        (replace(base, cupy=False), "CuPy"),
        (replace(base, devices=(busy, replace(busy, id=1))), "compute process"),
        (
            replace(base, devices=(busy, replace(base.devices[1], utilization=None))),
            "missing device",
        ),
    ):
        assert text in eg.gpu.recommend(graph, snapshot=snapshot).reason
    assert eg.gpu.recommend(graph, snapshot=base).devices
