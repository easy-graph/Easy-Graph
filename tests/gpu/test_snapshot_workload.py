"""Offline sequence plans must stay independent of the reader's GPUs."""
import json

from dataclasses import replace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import Device
from easygraph.gpu import Inventory
from easygraph.gpu import Link
from easygraph.gpu import _cooperative as engine


def inventory():
    a = Device(
        2,
        "Example",
        "a",
        "",
        (8, 0),
        108,
        40 << 30,
        free_bytes=39 << 30,
        supported=True,
        utilization=0,
        compute_processes=0,
        memory_mhz=1215,
        memory_bus_bits=5120,
        clock_mhz=1410,
    )
    return Inventory(
        (a, replace(a, id=7, uuid="b")),
        (Link(2, 7, False, "SYS"),),
        2,
        "fixture",
        "test",
        True,
    )


def forbidden(*args, **kwargs):
    raise AssertionError("offline planning tried to access a live resource")


@pytest.fixture
def isolate(monkeypatch):
    from easygraph.gpu import _discovery
    from easygraph.gpu import _parallel_w1
    from easygraph.gpu import _planner
    from easygraph.gpu import _preview
    from easygraph.gpu import _tuning
    from easygraph.gpu import _workflow_layout

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for m, k in (
        (engine, "mygpu"),
        (engine, "dispatch"),
        (_discovery, "_placement_inventory"),
        (_planner, "mygpu"),
        (_parallel_w1, "_default_context"),
        (_tuning, "_lookup"),
        (_preview, "_lookup"),
        (_workflow_layout, "_lookup"),
    ):
        monkeypatch.setattr(m, k, forbidden)


@pytest.mark.usefixtures("isolate")
def test_offline_workflow_isolated_from_caller_and_never_executes(tmp_path):
    inv = inventory()
    path = tmp_path / "remote.json"
    path.write_text(json.dumps(inv.to_dict()))
    row = np.array([0, 1, 2], dtype=np.int32)
    col = np.array([1, 0], dtype=np.int32)
    g = eg.gpu.from_csr(row, col)
    with eg.gpu.use(devices=[13]):
        outer = engine.current()
        reservation = engine._reservation.get()
        for x in (inv, inv.to_dict(), path):
            plan = g.run("w1", source=0, dry_run=True, snapshot=x, count=2)
            assert plan.devices == (2, 7) and plan.cycles == 2
            assert plan.offline and plan.to_dict()["offline"] is True
            assert "Offline snapshot" in repr(plan)
            assert len(plan.steps) == 4
            assert all(
                s.memory_per_device > 0 and len(s.devices) == 2 for s in plan.steps
            )
            assert plan == eg.gpu.run_csr(
                row, col, "w1", source=0, dry_run=True, snapshot=x, count=2
            )
        with pytest.raises(ValueError):
            g.run("pr", snapshot=inv, dry_run=True, devices=[13])
        with pytest.raises(ValueError, match="snapshot"):
            g.run("pr", snapshot=inv)
        plan = g.run("pr", snapshot=inv, dry_run=True, backend="native", count=2)
        assert plan.offline and plan.devices == (2, 7)
        with pytest.raises(ValueError, match="snapshot"):
            g.run("pr", snapshot=inv, backend="native")
        with pytest.raises(ValueError, match="snapshot"):
            eg.gpu.run_csr(row, col, snapshot=inv)
        assert engine.current() is outer
        assert engine._reservation.get() is reservation


@pytest.mark.usefixtures("isolate")
def test_offline_excludes_busy_missing_and_insufficient_even_when_pinned():
    g = eg.gpu.from_edgelist([(0, 1), (1, 0)])
    inv = inventory()
    for fields in (
        {"context_active": True, "compute_processes": 1},
        {"compute_processes": None},
        {"free_bytes": None},
        {"total_bytes": 1 << 20, "free_bytes": 1 << 20},
        {"verified": False},
    ):
        bad = replace(inv.devices[0], **fields)
        snap = replace(inv, devices=(bad, inv.devices[1]))
        assert g.run("w1", source=0, dry_run=True, snapshot=snap).devices == (7,)
        with pytest.raises(ValueError, match="snapshot"):
            g.run("pr", snapshot=snap, dry_run=True, devices=[2])
        with pytest.raises((ValueError, RuntimeError)):
            g.run("pr", snapshot=snap, dry_run=True, count=2)
        with pytest.raises(ValueError, match="snapshot"):
            g.run(
                "sssp",
                snapshot=snap,
                dry_run=True,
                source=0,
                backend="native",
                devices=[2],
            )
        chosen = g.run("w1", snapshot=snap, dry_run=True, source=0, backend="native")
        assert chosen.devices == (7,) and chosen.offline
    empty = replace(inv, cupy=False)
    plan = g.run("pr", dry_run=True, snapshot=empty)
    assert plan.offline and not plan.devices


@pytest.mark.usefixtures("isolate")
def test_remote_parallel_preview_needs_no_local_device(monkeypatch):
    from easygraph.gpu import _parallel_w1

    monkeypatch.setattr(_parallel_w1, "_MIN_VERTICES", 100)
    g = eg.gpu.from_edgelist([(i, i + 1) for i in range(400)], directed=False)
    plan = g.run("w1", source=0, snapshot=inventory(), dry_run=True, output="array")
    assert plan.offline and [s.devices for s in plan.steps] == [(2,), (7,), (7,), (7,)]
    peer = replace(inventory(), links=(Link(2, 7, True, "NV4", nvlinks=4),))
    plan = g.run("w1", source=0, snapshot=peer, dry_run=True, output="array")
    assert not any("Independent PageRank" in s.reason for s in plan.steps)


@pytest.mark.usefixtures("isolate")
def test_named_data_offline_count_order_busy_and_invalid(tmp_path):
    inv = inventory()
    path = tmp_path / "remote.json"
    path.write_text(json.dumps(inv.to_dict()))
    table = tmp_path / "nodes.csv"
    table.write_text("001,1,3\n1,站,2\n", encoding="utf-8")
    graph, names = eg.gpu.from_edgelist(table, relabel="text")
    source = names.index("001")
    with pytest.raises(ValueError, match="snapshot requires dry_run"):
        graph.run("w1", source=source, snapshot=path)
    assert set(tmp_path.iterdir()) == {path, table}
    capture = eg.gpu.read_snapshot(path)
    assert capture.available == (2, 7) and capture.links == inv.links

    def preview(**options):
        plan = graph.run("w1", source=source, snapshot=path, dry_run=True, **options)
        assert plan.offline and plan.cycles == 2
        assert [s.operation for s in plan.steps] == ["pr", "wcc", "bfs", "sssp"]
        return [s.devices for s in plan.steps]

    assert all(ids and set(ids) <= {2, 7} for ids in preview())
    for width in (1, 2):
        groups = preview(count=width)
        assert len(groups[0]) == width and groups == [groups[0]] * 4
    assert preview(devices=(7, 2)) == [(7, 2)] * 4
    snap = inv.to_dict()
    snap["devices"][0]["compute_processes"] = 1
    path.write_text(json.dumps(snap))
    assert preview() == [(7,)] * 4
    with pytest.raises(RuntimeError, match="2 compatible"):
        preview(count=2)
    with pytest.raises(ValueError, match="snapshot"):
        preview(devices=(2,))


@pytest.mark.usefixtures("isolate")
@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("preset", ["w2", "q3"])
def test_native_preview_quotes_the_weight_column_used_for_placement(
    monkeypatch, stored, preset
):
    from easygraph.gpu import _native_run

    inv = inventory()
    rows = [(i, (i + 1) % 400) for i in range(400)]
    g = eg.gpu.from_edgelist([(i, j, 2) for i, j in rows] if stored else rows)
    h = eg.gpu.from_edgelist([(0, 1), (1, 0)])
    before = g._mutation_generation
    changes = [[(0, 1, 350.5)], [(0, 1, 1)]]
    graphs = (g, h) if preset == "w2" else g
    calls = []
    original = _native_run._profile

    def measured(value):
        calls.append(id(value))
        return original(value)

    monkeypatch.setattr(_native_run, "_profile", measured)
    options = dict(
        snapshot=inv,
        backend="native",
        dry_run=True,
        source=0,
        output="array",
        updates=changes,
        cycles=2,
    )
    plan = eg.gpu.run(graphs, preset, count=1, **options)
    assert plan.offline and plan.updates_per_cycle == (1, 1)
    assert calls.count(id(g)) == 1 and calls.count(id(h)) == int(preset == "w2")
    costs = [p.memory_per_device for p in plan.steps if p.operation == "sssp"]
    widened = replace(original(g), weight_bytes=8, unit_weights=False)
    expected = _native_run._memory(widened, "sssp", 1, True)
    assert costs and all(cost == expected for cost in costs)
    small = replace(inv.devices[0], free_bytes=expected - 1, total_bytes=expected - 1)
    options["snapshot"] = replace(inv, devices=(small, inv.devices[1]))
    with pytest.raises(ValueError, match="Insufficient"):
        eg.gpu.run(graphs, preset, devices=[2], **options)
    assert g._mutation_generation == before
    assert g._weight is None if not stored else np.all(g._weight == 2)
