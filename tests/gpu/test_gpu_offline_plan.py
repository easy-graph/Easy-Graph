"""Placement on a captured machine must be independent of the reader's GPUs."""

import json

from dataclasses import replace

import pytest

import easygraph as eg

from easygraph.gpu import Device
from easygraph.gpu import Inventory
from easygraph.gpu import Link
from easygraph.gpu import _planner


def pair():
    a = Device(
        2,
        "A100",
        "private-uuid",
        "private-pci-bus",
        (8, 0),
        108,
        40 << 30,
        supported=True,
        free_bytes=39 << 30,
        utilization=0,
        compute_processes=0,
        memory_mhz=1215,
        memory_bus_bits=5120,
        clock_mhz=1410,
        fp32_per_fp64=2,
        cores=6912,
        l2_bytes=40 << 20,
    )
    return Inventory(
        (a, replace(a, id=7)),
        (Link(2, 7, True, "NV4", nvlinks=4),),
        2,
        "fixture",
        "test",
        True,
    )


def test_snapshot_roundtrip_does_not_leak_local_state(tmp_path, monkeypatch):
    from easygraph.gpu import _cooperative
    from easygraph.gpu import _tuning

    def forbid(*args, **kwargs):
        raise AssertionError("offline planning touched live state")

    g = eg.path_graph(120)
    inv = pair()
    monkeypatch.setattr(_planner, "mygpu", lambda: inv)
    live = eg.gpu.recommend(g, count=2)
    assert not live.offline
    for mod, name in (
        (_planner, "mygpu"),
        (_cooperative, "current"),
        (_tuning, "_lookup"),
    ):
        monkeypatch.setattr(mod, name, forbid)
    file = tmp_path / "snapshot.json"
    file.write_text(json.dumps(inv.to_dict()))
    for value in (inv, inv.to_dict(), file, str(file)):
        plan = eg.gpu.recommend(g, eg.pagerank, snapshot=value, count=2)
        assert plan.offline and plan.to_dict()["offline"]
        assert plan.devices == (2, 7) and plan.candidates == live.candidates
        assert plan.candidates[0].path == "NVLink"
        assert plan.candidates[0].measured_ms is None
        assert "private-" not in json.dumps(plan.to_dict())


@pytest.mark.parametrize(
    "bad",
    [
        {"verified": False},
        {"supported": False},
        {"capability": [5, 9]},
        {"context_active": True, "compute_processes": 1},
        {"free_bytes": None},
        {"compute_processes": None},
        {"process_memory_bytes": [None]},
        {"memory_utilization": 20},
        {"utilization": 6},
        {"total_bytes": 1024, "free_bytes": 1024},
    ],
)
def test_snapshot_does_not_claim_a_remote_context_or_assume_idle(bad):
    value = pair().to_dict()
    value["devices"][0].update(bad, idle=True)
    graph = eg.path_graph(15)
    assert eg.gpu.recommend(graph, snapshot=value).devices == (7,)
    with pytest.raises(RuntimeError, match="Offline snapshot"):
        eg.gpu.recommend(graph, snapshot=value, count=2)


def test_public_snapshot_reads_a_saved_inventory_once(tmp_path, monkeypatch):
    from easygraph.gpu import _cooperative

    def no_hardware(*args, **kwargs):
        raise AssertionError("a saved device snapshot must be portable")

    monkeypatch.setattr(_planner, "mygpu", no_hardware)
    monkeypatch.setattr(_cooperative, "mygpu", no_hardware)
    path = tmp_path / "node.json"
    saved = pair().to_dict()
    path.write_text(json.dumps(saved))
    state = eg.gpu.read_snapshot(path)
    assert state == eg.gpu.read_snapshot(pair()) == eg.gpu.read_snapshot(saved)
    assert state.telemetry == "snapshot"
    assert all(
        d.pci_bus == d.uuid == "" and not d.context_active for d in state.devices
    )
    assert state.available == (2, 7)
    graph = eg.path_graph(120)
    for op in ("bfs", "pagerank"):
        plan = eg.gpu.recommend(graph, op, snapshot=state, count=2)
        assert plan.offline and plan.devices == (2, 7)
    # A frozen in-memory reading is distinct from a fresh read of the same file.
    saved["devices"][0]["compute_processes"] = 1
    path.write_text(json.dumps(saved))
    assert eg.gpu.read_snapshot(path).available == (7,)
    path.unlink()
    assert eg.gpu.recommend(graph, "pagerank", snapshot=state, count=2).devices == (
        2,
        7,
    )
    with pytest.raises(ValueError, match="snapshot"):
        eg.gpu.run(graph, "w1", source=0, snapshot=state)
    assert eg.gpu.run(graph, "w1", source=0, snapshot=state, dry_run=True).offline


def test_replay_rechecks_load_and_rebuilds_only_public_fields():
    from easygraph.gpu._offline import read_snapshot

    original = read_snapshot(pair())
    primary, backup = original.devices
    link = original.links[0]
    changed = replace(primary, free_bytes=primary.free_bytes - 1)
    record = replace(original, devices=(changed, backup))
    assert read_snapshot(record).devices[0].free_bytes == primary.free_bytes - 1
    for args in (
        dict(process_memory_bytes=(None,)),
        dict(context_active=True, compute_processes=1),
        dict(free_bytes=primary.total_bytes // 2),
        dict(utilization=6),
        dict(verified=False),
        dict(memory_utilization=6),
    ):
        updated = replace(record, devices=(replace(primary, **args), backup))
        assert read_snapshot(updated).available == (7,)
        assert read_snapshot(updated) == read_snapshot(updated.to_dict())
    assert read_snapshot(replace(record, cupy=False)).available == ()
    assert read_snapshot(original).available == (2, 7)

    annotated = replace(
        primary,
        uuid="private-id",
        pci_bus="private-bus",
        context_active=True,
        reason="local",
        temperature_c=66,
        energy_mj=1,
        host_numa_nodes=(3,),
    )
    local = replace(original, devices=(annotated, backup), driver="unrelated")
    assert read_snapshot(local) == original
    normalized = read_snapshot(
        replace(
            original,
            links=(replace(link, transfer_gbs=3),),
            devices=(
                replace(primary, capability=list(primary.capability), upload_gbs=4),
                backup,
            ),
        )
    )
    assert type(normalized.devices[0].capability) is tuple
    assert type(normalized.devices[0].upload_gbs) is float
    assert type(normalized.links[0].transfer_gbs) is float


def test_replay_validates_new_links_and_preserves_direction():
    from easygraph.gpu._offline import read_snapshot

    original = read_snapshot(pair())
    original_link = original.links[0]
    reversed_link = replace(original_link, source=7, target=2, peer=False)
    assert read_snapshot(replace(original, links=(reversed_link,))).links == (
        reversed_link,
    )
    for patch in (dict(peer=1), dict(nvlinks=True), dict(path="NV2"), dict(target=4)):
        with pytest.raises(ValueError, match="snapshot"):
            read_snapshot(replace(original, links=(replace(original_link, **patch),)))
    with pytest.raises(ValueError, match="snapshot"):
        read_snapshot(replace(original, devices=(original.devices[1],) * 2))


def test_link_support_and_captured_rates():
    graph = eg.gpu.from_csr([0, 1, 2], [1, 0])
    inv = pair()
    for link, expected in [
        (Link(2, 7, True, "NVSwitch", switch_ports=12), "NVSwitch"),
        (Link(2, 7, False, "NV4", nvlinks=4), "host staging"),
        (Link(7, 2, True, "PIX", transfer_gbs=9.25), "PCIe peer"),
        (Link(7, 2, None, "PHB"), "host staging"),
    ]:
        plan = eg.gpu.recommend(graph, snapshot=replace(inv, links=(link,)), count=2)
        assert plan.candidates[0].path == expected
        assert plan.candidates[0].transfer_gbs == link.transfer_gbs
    assert not eg.gpu.recommend(graph, snapshot=replace(inv, cupy=False)).devices


@pytest.mark.parametrize(
    "key,bad",
    [
        ("devices", {"id": 7}),
        ("devices", {"id": True}),
        ("devices", {"free_bytes": -1}),
        ("devices", {"reserved_bytes": 4 << 30}),
        ("devices", {"supported": "yes"}),
        ("devices", {"upload_gbs": float("nan")}),
        ("devices", {"pcie_gen": 1000000}),
        ("devices", {"name": "forged\nheader"}),
        ("links", {"target": 4}),
        ("links", {"target": 2}),
        ("links", {"peer": 1}),
        ("links", {"transfer_gbs": float("inf")}),
        ("links", {"nvlinks": 2}),
        ("links", {"path": "NV0"}),
    ],
)
def test_invalid_snapshot_telemetry(key, bad):
    snap = pair().to_dict()
    snap[key][0].update(bad)
    with pytest.raises(ValueError, match="snapshot"):
        eg.gpu.recommend(eg.path_graph(4), snapshot=snap)


def test_snapshot_rejects_duplicate_keys_and_endpoints(tmp_path):
    path = tmp_path / "node.json"
    graph = eg.path_graph(10)
    path.write_text('{"devices": [], "devices": []}')
    with pytest.raises(ValueError, match="duplicate"):
        eg.gpu.recommend(graph, snapshot=path)
    path.write_bytes(b" " * ((4 << 20) + 1))
    with pytest.raises(ValueError, match="4 MiB"):
        eg.gpu.recommend(graph, snapshot=path)
    inv = pair()
    cards = inv.devices + (replace(inv.devices[0], id=8),)
    links = inv.links + (Link(7, 2, False, "SYS"),)
    with pytest.raises(ValueError, match="duplicate"):
        eg.gpu.recommend(graph, snapshot=replace(inv, devices=cards, links=links))


def test_preview_compact_repetitions_uses_the_runtime_layout_cost(monkeypatch):
    import numpy as np

    from easygraph.gpu import _pipeline

    data = eg.gpu.from_csr(
        np.asarray([0, 1, 2, 2], dtype="i4"),
        np.asarray([1, 2], dtype="i4"),
        directed=True,
    )
    profile = replace(
        _planner.graph_profile(data),
        nodes=18_500_000,
        edges=292_000_000,
        arcs=292_000_000,
        mean_degree=15.78,
        degree_cv=1.74,
        max_degree=2449,
        max_degree_centrality=0.00013,
        diameter_lower_bound=7,
        remote_source_fraction=0.11,
    )
    inv = replace(pair(), links=(Link(2, 7, False, "SYS"),))
    monkeypatch.setattr(_planner, "graph_profile", lambda g: profile)
    monkeypatch.setattr(_planner, "mygpu", lambda: inv)
    op = "pr"
    for repetitions in (1, 3, 32):
        planned = _pipeline._layout_calls([(0, data, op, None, {})], repetitions)
        expected = _planner._rank(
            profile, op, {}, inv, dense=True, layout_calls=planned[id(data), op]
        )
        live = eg.gpu.recommend(data, eg.pagerank, cycles=repetitions)
        offline = eg.gpu.recommend(data, op, cycles=repetitions, snapshot=inv)
        assert live.candidates == expected.candidates == offline.candidates
        assert live.devices == offline.devices == expected.devices
    assert eg.gpu.recommend(data, op, cycles=1, count=2).count == 2
    once = eg.gpu.recommend(data, op, cycles=1)
    many = eg.gpu.recommend(data, op, cycles=32)
    assert once.candidates != many.candidates
    for invalid in (False, np.bool_(True), 0, -1, 1.25):
        with pytest.raises((ValueError, TypeError)):
            eg.gpu.recommend(data, cycles=invalid)


def test_live_planning_and_calibration_cannot_expand_a_reservation(monkeypatch):
    from easygraph.gpu import _cooperative
    from easygraph.gpu import _tuning

    graph = eg.path_graph(12)
    live = pair()
    held = replace(live, devices=(live.devices[-1],), links=())
    monkeypatch.setattr(_planner, "mygpu", lambda: live)
    monkeypatch.setattr(_tuning, "mygpu", lambda: live)
    token = _cooperative._reservation.set((held, None))
    try:
        assert eg.gpu.recommend(graph).devices == (7,)
        with _cooperative.use():
            assert eg.gpu.recommend(graph).devices == (7,)
            with pytest.raises(RuntimeError, match="Cannot fit"):
                eg.gpu.recommend(graph, count=2)
            with pytest.raises(RuntimeError, match="Cannot fit"):
                eg.gpu.tune(graph, counts=(2,))
            # Planning another host remains passive and independent.
            assert eg.gpu.recommend(graph, count=2, snapshot=live).count == 2
    finally:
        _cooperative._reservation.reset(token)
    assert eg.gpu.recommend(graph, count=2).count == 2
