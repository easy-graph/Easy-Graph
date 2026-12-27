"""Frozen native layouts retain their devices and node order across requests."""

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative as engine
from easygraph.gpu import _native_run as native
from easygraph.gpu._frozen_run import bind
from easygraph.gpu._pipeline import _compile
from easygraph.gpu._pipeline import _expand
from easygraph.gpu._pipeline import _validate_updates


cpp = pytest.importorskip("cpp_easygraph")
pytestmark = pytest.mark.skipif(
    not hasattr(cpp, "cpp_egmgpu_prepare_csr"), reason="native CSR support required"
)


def freeze(directed=True, devices=(1, 0), partition="vertices", *, weighted=True):
    graph = eg.DiGraph() if directed else eg.Graph()
    graph.add_weighted_edges_from([("a", "b", 4), ("b", "c", 6), ("a", "c", 12)])
    graph.add_node("isolate")
    snap = eg.gpu.prepare(
        graph,
        devices=devices,
        weight="weight" if weighted else None,
        partition=partition,
    )
    graph.remove_node("b")
    return snap


def preview(inputs, sequence="w1", **options):
    return eg.gpu.run(
        inputs, sequence, dry_run=True, output="array", source="b", **options
    )


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("partition", ["vertices", "work"])
def test_ready_layout_skips_rebuild(monkeypatch, directed, partition):
    snaps = [freeze(directed, partition=partition) for _ in range(3)]
    monkeypatch.setattr(engine, "mygpu", lambda: pytest.fail("fixed device queried"))
    monkeypatch.setattr(
        native, "_prepare_projections", lambda *a, **kw: pytest.fail("rebuild")
    )
    single = preview(snaps[0])
    assert single.retained_array_bytes == 48 * 4
    assert [t.operation for t in single.steps] == ["pr", "wcc", "bfs", "sssp"]
    plan = preview(snaps, "w3", graph_sources=["a", "b", "c"])
    assert len(plan.steps) == 12 and all(t.devices == (1, 0) for t in plan.steps)
    views, policy = bind(snaps, "vertices")
    name, steps, _ = _expand(views, "w3", 2)
    jobs = _compile(views, steps, name, "weight", ["a", "b", "c"], "array")
    work = native._requests(jobs, "weight", read_only=True)
    inputs, pool, routes = native._prepare(views, work, (1, 0), "weight", policy)
    for i, snap in enumerate(snaps):
        assert pool[i] is inputs[routes[i]["sssp"]] is snap
        assert inputs[routes[i]["bfs"]]._native.weighted is False
        assert tuple(snap.nodes) == ("a", "b", "c", "isolate")
        assert views[i].profile().max_degree == 2


@pytest.mark.parametrize("directed", [True, False])
def test_update_previews_keep_the_supplied_snapshot(directed):
    first, second = freeze(directed), freeze(directed)
    original = first.document
    updates = [[("a", "b", 5), ("a", "b", 2)], []]
    assert len(preview([first, second], "w2", updates=updates).steps) == 4
    assert len(preview(first, "q3", updates=updates).steps) == 4
    graphs, _ = bind((first, second), "vertices")
    patch = _validate_updates("w2", graphs, updates, 2, "weight")
    assert patch[0] == first.updates([("a", "b", 2)]) and not patch[1]
    assert len(patch[0]) == (1 if directed else 2)
    assert first.document == original
    with pytest.raises(ValueError, match="distinct"):
        preview([first, first], "w2", updates=updates)


@pytest.mark.gpu
@pytest.mark.parametrize("directed,source", [(True, "a"), (False, "a"), (False, "b")])
def test_private_commits_keep_the_supplied_snapshot(directed, source):
    probe = getattr(cpp, "cpp_egmgpu_probe_topology", None)
    if probe is None or not hasattr(cpp, "cpp_egmgpu_single_execute"):
        pytest.skip("requires a native CUDA build")
    if engine.cuda_devices_hidden():
        pytest.skip("CUDA devices are hidden")
    devices = tuple(
        d["device_id"]
        for d in probe()["devices"]
        if int(d["compute_capability"].split(".")[0]) >= 6
    )[:1]
    if not devices:
        pytest.skip("requires a supported CUDA device")

    snap = freeze(directed, devices=devices)
    original = snap.document
    updates = [[("a", "b", 5), ("a", "b", 2)], []]
    edited = eg.gpu.run(snap, "q3", updates=updates, source=source, output="array")
    paths = [s for s in edited.steps if s.operation == "sssp"]
    assert [(s.cycle, s.generation) for s in paths] == [(0, 1), (1, 1)]
    changed = [0, 2, 8, np.inf] if source == "a" else [2, 0, 6, np.inf]
    for step in paths:
        np.testing.assert_array_equal(step.value, [changed])

    fresh = snap.run("sssp", source=source, output="array")
    assert fresh.steps[0].generation == 0
    baseline = [0, 4, 10, np.inf] if source == "a" else [4, 0, 6, np.inf]
    np.testing.assert_array_equal(fresh.last("sssp"), [baseline])
    for step in edited.steps + fresh.steps:
        assert step.backend == "native" and step.devices == devices
    assert tuple(snap.nodes) == ("a", "b", "c", "isolate")
    assert snap.document == original


def test_invalid_layout_and_option_combinations():
    g = freeze()
    for options in [dict(devices=(0, 1)), dict(count=1), dict(partition="work")]:
        with pytest.raises(ValueError, match="prepared"):
            preview(g, **options)
    with eg.gpu.use(devices=(0,)):
        with pytest.raises(ValueError, match="prepared"):
            preview(g)
    with pytest.raises(ValueError, match="same ordered"):
        preview([g, freeze(devices=(0,)), g], "w3")
    with pytest.raises(TypeError, match="prepared"):
        preview([g, eg.Graph(), g], "w3")
    assert len(preview(g.topology()).steps) == 4
    with pytest.raises(ValueError, match="weighted"):
        preview(freeze(weighted=False), "q3", updates=[[("a", "b", 4)]])
    with pytest.raises(ValueError, match="weight column"):
        preview(g, weight="other")
    with pytest.raises(ValueError, match="sources"):
        eg.gpu.run(g, "bfs", dry_run=True, source="removed")


def test_prepared_changes_validate_even_superseded_values():
    g = freeze(directed=False)
    for value in (False, -1, float("nan"), float("inf"), "1", 10**400):
        with pytest.raises(ValueError, match="finite"):
            preview(g, "q3", updates=[[("a", "b", value), ("b", "a", 1)]])
    for missing in ("absent", "isolate"):
        with pytest.raises(ValueError, match="Unknown edge"):
            preview(g, "q3", updates=[[("a", missing, 2)]])
    (cursor,), _ = bind((g,), "vertices")
    assert cursor.patch([("a", "b", 3), ("b", "a", 2)]) == g.updates([("b", "a", 2)])


@pytest.mark.parametrize("directed", [True, False])
def test_prepared_numeric_batches_match_iterators(directed):
    n = 256
    vertices = np.arange(n, dtype=np.int32)
    neighbors = np.column_stack(((vertices - 1) % n, (vertices + 1) % n))
    graph = eg.gpu.from_csr(
        2 * np.arange(n + 1),
        np.sort(neighbors).ravel(),
        np.ones(n * 2),
        directed=directed,
    )
    snap = graph.prepare(devices=(1, 0))
    (cursor,), _ = bind((snap,), "vertices")
    limit = (1 << 53) // n
    rows = [(i, i + 1, limit if i else -0.0) for i in range(128)]
    patch = cursor.patch(rows)
    assert patch == cursor.patch(iter(rows))
    assert np.signbit(patch[0][2])
    repeat = (0, 1, 7) if directed else (1, 0, 7)
    assert cursor.patch(rows + [repeat]) == cursor.patch(iter(rows + [repeat]))
    for invalid in (limit + 1, False, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            cursor.patch([(0, 1, invalid)] + rows)
    with pytest.raises(ValueError, match="Unknown edge"):
        cursor.patch(rows + [(0, 3, 2)])


def test_snapshots_preserve_custom_costs_and_weak_projection():
    g = eg.DiGraph()
    g.add_edge("a", "b", length=11)
    g.add_edge("b", "c", length=5)
    weighted = eg.gpu.prepare(g, weight="length")
    weak = eg.gpu.prepare(g, projection="weak")
    assert len(preview(weighted, weight="length").steps) == 4
    assert len(preview(weighted).steps) == 4
    (cursor,), _ = bind((weak,), "vertices")
    assert not cursor.is_directed() and not cursor.weighted
    assert cursor.profile().arcs == 4
    assert len(preview(weak, "wcc").steps) == 1
    single = weighted.run(source="b", dry_run=True, output="array")
    assert single == preview(weighted)
