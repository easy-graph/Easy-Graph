"""Explicit timing files survive a restart while retaining live admission rules."""

import hashlib
import json
import subprocess
import sys

from dataclasses import replace
from textwrap import dedent
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative
from easygraph.gpu import _pipeline
from easygraph.gpu import _planner
from easygraph.gpu import _tuning
from easygraph.gpu import _tuning_file


def compact(last=3):
    return eg.gpu.from_csr(
        [0, 2, 3, 4, 4, 4], [1, 2, 2, 3], np.array([1, 4, 1, last], dtype=np.uint8)
    )


def named():
    graph = eg.DiGraph()
    graph.add_edge("node-0007", "node-0008", weight=4)
    graph.add_edge("node-0007", "node-0009", weight=5)
    return graph


@pytest.fixture
def live(monkeypatch):
    inventory = _fake_host()
    return _install(monkeypatch, inventory)


def _fake_host():
    devices = tuple(
        eg.gpu.Device(
            k,
            "A100",
            f"private-card-{k}",
            str(k),
            (8, 0),
            108,
            40 << 30,
            clock_mhz=1410,
            free_bytes=39 << 30,
            utilization=0,
            compute_processes=0,
            supported=True,
        )
        for k in range(2)
    )
    inventory = eg.gpu.Inventory(devices, (), 2, "mock", "test-driver", True)
    return inventory


def _install(monkeypatch, inventory):
    elapsed = [0.0]
    launches = []

    def simulate(*args, **kwargs):
        ids = _cooperative.current().requested
        launches.append(ids)
        elapsed[0] += {(0,): 0.025, (1,): 0.012, (0, 1): 0.004}[ids]
        return SimpleNamespace(steps=[SimpleNamespace(backend="cooperative")])

    monkeypatch.setattr(_pipeline, "run", simulate)
    monkeypatch.setattr(_tuning, "perf_counter", lambda: elapsed[0])
    monkeypatch.setattr(_tuning, "mygpu", lambda: inventory)
    monkeypatch.setattr(_planner, "mygpu", lambda: inventory)
    return inventory, launches


@pytest.mark.parametrize("make", [compact, named])
def test_reload_without_replaying_queries(tmp_path, live, make, monkeypatch):
    inventory, launches = live
    path = tmp_path / "choices.json"
    first = eg.gpu.tune(make(), "wcc", search="all", counts=[1, 2], save=path)
    assert first.devices == (0, 1) and len(launches) == 15
    assert (
        "node-0007" not in path.read_text() and "private-card" not in path.read_text()
    )
    other = make()
    assert eg.gpu.load_tuning(other, path, max_age=60) == 3
    chosen = eg.gpu.recommend(other, "wcc")
    assert chosen.devices == (0, 1)
    assert sorted(round(v.measured_ms) for v in chosen.candidates) == [4, 12, 25]
    assert eg.gpu.recommend(other, "wcc", count=1).devices == (1,)
    assert all(c.measured_ms is None for c in eg.gpu.recommend(other, "pr").candidates)
    # The fast card is now busy or too small. A saved pair does not reserve it.
    for device in (
        replace(inventory.devices[1], compute_processes=2),
        replace(inventory.devices[1], free_bytes=1),
    ):
        changed = replace(inventory, devices=(inventory.devices[0], device))
        monkeypatch.setattr(_planner, "mygpu", lambda row=changed: row)
        fallback = eg.gpu.recommend(other, "wcc")
        assert fallback.devices == (0,)
        assert round(fallback.candidates[0].measured_ms) == 25
    assert len(launches) == 15


def test_request_binding_and_invalidation(tmp_path, live, monkeypatch):
    inventory, _ = live
    path = tmp_path / "scores.json"
    eg.gpu.tune(
        named(), "bfs", source="node-0007", counts=(1,), search="all", save=path
    )
    graph = named()
    assert eg.gpu.load_tuning(graph, path) == 2
    query = {"source": "node-0007"}
    assert _tuning._lookup(graph, "bfs", query, False, inventory)
    assert not _tuning._lookup(graph, "bfs", {"source": "node-0009"}, False, inventory)
    assert not _tuning._lookup(graph, "bfs", query, True, inventory)
    graph["node-0007"]["node-0008"]["weight"] = 99
    assert not _tuning._lookup(graph, "bfs", query, False, inventory)
    with pytest.raises(ValueError, match="graph"):
        eg.gpu.load_tuning(graph, path)
    reordered = eg.DiGraph()
    reordered.add_edge("node-0007", "node-0009", weight=5)
    reordered.add_edge("node-0007", "node-0008", weight=4)
    with pytest.raises(ValueError, match="graph"):
        eg.gpu.load_tuning(reordered, path)
    for alt in (
        replace(inventory, driver="new"),
        replace(inventory, devices=tuple(reversed(inventory.devices))),
        replace(
            inventory,
            devices=(replace(inventory.devices[0], uuid="other"), inventory.devices[1]),
        ),
        replace(inventory, links=(eg.gpu.Link(0, 1, True, "NV4"),)),
    ):
        monkeypatch.setattr(_tuning, "mygpu", lambda row=alt: row)
        with pytest.raises(ValueError, match="hardware"):
            eg.gpu.load_tuning(named(), path)


def test_atomic_archive_and_bounded_json(tmp_path, live, monkeypatch):
    path = tmp_path / "curve.json"
    eg.gpu.tune(compact(), "wcc", counts=[1, 2], save=path)
    with pytest.raises(ValueError, match="graph"):
        eg.gpu.load_tuning(compact(7), path)
    original = json.loads(path.read_bytes())
    with pytest.raises(ValueError, match="expired"):
        eg.gpu.load_tuning(compact(), path, max_age=1e-20)
    with pytest.raises(ValueError, match="max_age"):
        eg.gpu.load_tuning(compact(), path, max_age=False)
    for raw in (
        b"[]",
        b'{"format":1,"format":2}',
        b'{"x":NaN}',
        b"[" * 1200 + b"]" * 1200,
        b"0" * (4 * 1024 * 1024 + 1),
    ):
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            eg.gpu.load_tuning(compact(), path)
    good = original["placements"][0]
    for bad in (
        [],
        [good, good],
        [dict(good, devices=[True])],
        [dict(good, devices=[2])],
        [dict(good, devices=[1, 1])],
        [dict(good, median_ms=-1)],
        [dict(good, median_ms=False)],
        [dict(good, median_ms=10**400)],
    ):
        data = dict(original, placements=bad)
        del data["sha256"]
        data["sha256"] = hashlib.sha256(_tuning_file._encode(data)).hexdigest()
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            eg.gpu.load_tuning(compact(), path)
    original["placements"][0]["median_ms"] = 123
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="Corrupt"):
        eg.gpu.load_tuning(compact(), path)
    before = path.read_bytes()

    def fail(*args):
        raise OSError("No space")

    monkeypatch.setattr(_tuning_file.os, "replace", fail)
    with pytest.raises(OSError, match="No space"):
        eg.gpu.tune(compact(), "wcc", counts=(1,), save=path)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


def test_explicit_restart_uses_only_local_file(live, tmp_path):
    graph = named()
    graph.add_edge("节点一", "node-0007", weight=2.5)
    path = tmp_path / "图.json"
    eg.gpu.tune(graph, "bfs", source="节点一", counts=[1, 2], search="all", save=path)
    # Re-import without inheriting the weak key cache. The child cannot launch
    # a solver and gets an independent, reproducible snapshot of the hardware.
    body = dedent(
        """
        import runpy, sys
        sys.path[:] = __paths__
        mod=runpy.run_path(sys.argv[1])
        graph=mod["named"]()
        graph.add_edge("节点一","node-0007",weight=2.5)
        from easygraph.gpu import _tuning, _planner, _pipeline
        from easygraph import gpu
        _planner.mygpu=_tuning.mygpu=mod["_fake_host"]
        def deny(*args,**kwargs):
            raise AssertionError("unexpected GPU call")
        _pipeline.run=deny
        assert not _tuning._has_profiles()
        assert gpu.load_tuning(graph,sys.argv[2])==3
        chosen=gpu.recommend(graph,"bfs",source="节点一")
        assert chosen.devices==(0,1)
        assert sorted(round(c.measured_ms) for c in chosen.candidates)==[4,12,25]
        assert not any(c.measured_ms for c in gpu.recommend(graph,"bfs",source="node-0007").candidates)
    """
    ).replace("__paths__", repr(sys.path))
    subprocess.run(
        [sys.executable, "-B", "-c", body, __file__, str(path)], check=True, timeout=90
    )


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("exceptional", [False, True])
def test_bounded_multiblock_digest_matches_python(kind, exceptional, monkeypatch):
    from easygraph.gpu import _prepared_graph as views

    graph = kind()
    # One row extends across multiple 64 KiB blocks. Ordinary text includes
    # control characters, astral code points and quotes that JSON must escape.
    label = '中\u0000 \b\f\n\r\t\x7f \\ " \U0001f333'
    graph.add_nodes_from([("node", label), label])
    graph.add_weighted_edges_from([(0, i, np.int64(i % 16)) for i in range(1, 5800)])
    graph.remove_edge(0, 77)
    graph.add_edge(0, 77, cost=1.25)
    graph.add_edge(label, ("node", label), weight=-0.0, active=True, key=None)
    for i, value in enumerate(
        (
            1.0e20,
            1.0e-6,
            5.0e-324,
            np.float32(0.1),
            np.uint32(9),
            -(2**63),
            np.int32(-8),
            np.uint64(5),
        )
    ):
        graph.add_edge(i + 1, label, weight=value)
    if exceptional:
        # Decline a row after previous blocks were processed and retry the
        # complete traversal, including any earlier rows, once.
        graph.add_edge(
            1 << 90, -1, time={"windows": [1, 7]}, weight=np.uint64(2**64 - 1)
        )
    blocks = []
    native = views._native()
    if hasattr(native, "_graph_tuning_block"):
        original = native._graph_tuning_block

        def capture(*args):
            block = original(*args)
            blocks.append(len(block[0]) if block is not None else None)
            return block

        monkeypatch.setattr(native, "_graph_tuning_block", capture)
    got = _tuning_file.graph_key(graph)
    if hasattr(native, "_graph_tuning_block"):
        assert len(blocks) >= 3
        assert (blocks[-1] is None) == exceptional
    monkeypatch.setattr(views, "_native", lambda: None)
    assert got == _tuning_file.graph_key(graph)
    graph[0][4]["weight"] = 91
    assert got != _tuning_file.graph_key(graph)


def test_digest_rejects_change_between_blocks(monkeypatch):
    from easygraph.gpu import _prepared_graph as views

    g = named()

    def block(*args):
        g.add_edge("a", "b")
        return b"", -1, 0

    fake = SimpleNamespace(_graph_tuning_block=block)
    monkeypatch.setattr(views, "_native", lambda: fake)
    with pytest.raises(RuntimeError, match="changed"):
        _tuning_file.graph_key(g)
