"""Single-operation calibration and link admission without a CUDA runtime."""

import hashlib
import json
import os
import sys

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from easygraph import Graph
from easygraph import gpu
from easygraph.gpu import _cooperative
from easygraph.gpu import _cooperative_cuda
from easygraph.gpu import _inventory
from easygraph.gpu import _link_probe
from easygraph.gpu import _pipeline
from easygraph.gpu import _planner
from easygraph.gpu import _tuning


def inventory(count=2, links=()):
    cards = tuple(
        gpu.Device(
            i,
            "GPU",
            str(i),
            str(i),
            (8, 0),
            200,
            8 << 30,
            supported=True,
            clock_mhz=1500,
            free_bytes=8 << 30,
            utilization=0,
            compute_processes=0,
        )
        for i in range(count)
    )
    return gpu.Inventory(cards, links, count, "test", "driver", True)


@pytest.fixture
def calibrate(monkeypatch):
    cards = inventory()
    clock = [0.0]
    for module in (_planner, _cooperative, _tuning):
        monkeypatch.setattr(module, "mygpu", lambda: cards)
    monkeypatch.setattr(_tuning, "perf_counter", lambda: clock[0])

    def timed(*args, **kwargs):
        clock[0] += 0.003 if _cooperative._rank_precision.get() == "auto" else 0.011
        return SimpleNamespace(steps=[SimpleNamespace(backend="cooperative")])

    def measure(graph, op, path, width=2, **params):
        with monkeypatch.context() as m:
            m.setattr(_pipeline, "run", timed)
            gpu.tune(
                graph, op, counts=[width], warmup=1, repeats=1, save=path, **params
            )

    return measure


def timings(graph, op, **params):
    plan = gpu.recommend(graph, op, **params)
    return {c.devices: round(c.measured_ms) for c in plan.candidates if c.measured_ms}


def test_precision_follows_nested_policy_and_reloaded_timings(tmp_path, calibrate):
    graph = gpu.from_csr([0, 1, 2, 2], [1, 2])
    auto, strict = tmp_path / "auto.json", tmp_path / "strict.json"
    with gpu.use(rank_precision="fp64"):
        with gpu.use(rank_precision="auto"):
            calibrate(graph, "pagerank", auto)
        assert not timings(graph, "pr")
        calibrate(graph, "pr", strict, width=1)
        other = gpu.from_csr([0, 1, 2, 2], [1, 2])
        assert gpu.load_tuning(other, strict) == gpu.load_tuning(other, auto) == 1
        for g in (graph, other):
            state = _cooperative.PreparedGraph(g, SimpleNamespace(policy="demand"))
            cards = inventory()

            def choose():
                return state.placement.choose(
                    "pr", state, {}, (0, 1), inventory=cards, dense=True
                )[0]

            assert timings(g, "pr") == {(0,): 11}
            assert choose() == (0,)
            with gpu.use(rank_precision="auto"):
                assert timings(g, "pr") == {(0, 1): 3}
                assert choose() == (0, 1)
            assert choose() == (0,)
            for mode, ids in [(None, (0,)), ("auto", (0, 1)), (None, (0,))]:
                assert g.run("pr", dry_run=True, rank_precision=mode).devices == ids

    data = json.loads(auto.read_bytes())
    del data["rank_precision"], data["sha256"]
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    data["sha256"] = hashlib.sha256(payload).hexdigest()
    auto.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="precision"):
        gpu.load_tuning(graph, auto)


def test_ego_metric_order_and_default_survive_reload(tmp_path, calibrate):
    graph = gpu.from_csr([0, 1, 2, 2], [1, 2])
    path = tmp_path / "ego.json"
    calibrate(graph, "ego_metrics", path)
    other = gpu.from_csr([0, 1, 2, 2], [1, 2])
    gpu.load_tuning(other, path)
    names = ("effective_size", "efficiency", "constraint", "hierarchy")
    for g in (graph, other):
        assert timings(g, "ego_metrics") == {(0, 1): 3}
        for metrics in (names, list(names), [names[0], *names]):
            assert timings(g, "ego_metrics", metrics=metrics) == {(0, 1): 3}
        assert not timings(g, "ego_metrics", metrics=names[::-1])
        once = iter(names)
        assert not _tuning._lookup(
            g, "ego_metrics", {"metrics": once}, True, inventory()
        )
        assert tuple(once) == names
        assert timings(g, "ego_metrics", metrics=iter(names)) == {(0, 1): 3}


def test_long_selections_preserve_order_and_skip_unrelated_inputs(tmp_path, calibrate):
    class Unread(list):
        def __iter__(self):
            pytest.fail("unrelated calibration traversed the source labels")

    row = np.zeros(5001, dtype=np.int32)
    graph = gpu.from_csr(row, [])
    other = gpu.from_csr(row, [])
    path = tmp_path / "timings.json"
    calibrate(graph, "pr", path)
    gpu.load_tuning(other, path)
    for g in (graph, other):
        assert not _tuning._lookup(
            g, "closeness", {"sources": Unread([1, 2])}, True, inventory()
        )
    sources = range(4999, 0, -2)
    calibrate(graph, "closeness", path, sources=sources)
    gpu.load_tuning(other, path)
    changed = list(sources)
    changed[1023], changed[1024] = changed[1024], changed[1023]
    for g in (graph, other):
        assert not _tuning._lookup(
            g, "closeness", {"sources": Unread([1, 2])}, "cupy", inventory()
        )
        for labels in (range(4999, -1, -2), list(sources), tuple(sources)):
            assert timings(g, "closeness", sources=labels) == {(0, 1): 3}
        assert not timings(g, "closeness", sources=changed)
    changed[-1] = changed[1]
    calibrate(graph, "closeness", path, width=1, sources=changed)
    gpu.load_tuning(other, path)
    for g in (graph, other):
        assert timings(g, "closeness", sources=tuple(changed)) == {(0,): 3}
        assert not timings(g, "closeness", sources=changed[::-1])
        assert not timings(g, "closeness", sources=changed[:-1])


def test_local_calibration_accepts_long_opaque_label_lists(calibrate):
    graph = Graph()
    labels = [frozenset([i]) for i in range(300)]
    graph.add_nodes_from(labels)
    calibrate(graph, "closeness", None, sources=labels)
    equal = [frozenset([i]) for i in range(300)]
    assert timings(graph, "closeness", sources=equal) == {(0, 1): 3}
    assert not timings(graph, "closeness", sources=labels[::-1])
    graph.add_edge(labels[0], labels[1])
    assert not timings(graph, "closeness", sources=equal)


@pytest.fixture
def link_runtime(monkeypatch):
    links = (
        gpu.Link(0, 1, True, "PIX"),
        gpu.Link(1, 2, True, "PIX"),
        gpu.Link(0, 2, False, "SYS"),
    )
    cards = inventory(3, links)

    def live():
        devices = _link_probe._attach_host(cards.devices, cards.driver)
        return replace(
            cards,
            devices=devices,
            links=_link_probe._attach(devices, links, cards.driver),
        )

    monkeypatch.setattr(_inventory, "mygpu", live)
    monkeypatch.setattr(_planner, "mygpu", live)
    monkeypatch.setattr(_link_probe, "_samples", {})
    monkeypatch.setattr(_link_probe, "_host_samples", {})
    monkeypatch.setattr(_link_probe, "_failed_peers", set())
    clock = [0.0]
    monkeypatch.setattr(_link_probe, "perf_counter", lambda: clock[0])

    class Error(Exception):
        def __init__(self, status):
            self.status = status

    class Stream(nullcontext):
        ptr = 0

        def __enter__(self):
            return self

        def synchronize(self):
            clock[0] += 1e-6

    class Buffer(np.ndarray):
        @property
        def data(self):
            return SimpleNamespace(ptr=self)

        def get(self, out, **kwargs):
            out[:] = self

        def set(self, values, **kwargs):
            self[:] = values

    def enable(other):
        raise Error(711 if runtime.blocked and other == 0 else 704)

    def copy(target, dst, source, src, size, stream):
        assert size == source.nbytes == target.nbytes
        target[:] = source

    runtime = SimpleNamespace(
        blocked=False,
        deviceCanAccessPeer=lambda a, b: True,
        deviceEnablePeerAccess=enable,
        CUDARuntimeError=Error,
        memcpyPeerAsync=copy,
    )
    cuda = SimpleNamespace(
        Device=nullcontext,
        Stream=lambda **kw: Stream(),
        runtime=runtime,
        alloc_pinned_memory=bytearray,
    )
    cp = SimpleNamespace(
        cuda=cuda,
        uint8=np.uint8,
        empty=Buffer,
        full=lambda *a, **kw: np.full(*a, **kw).view(Buffer),
    )
    monkeypatch.setitem(sys.modules, "cupy", cp)
    _cooperative_cuda.can_read_peers.cache_clear()
    yield runtime, live
    _cooperative_cuda.can_read_peers.cache_clear()


def test_peer_limit_does_not_price_staging_as_direct(tmp_path, link_runtime):
    runtime, live = link_runtime
    old = tmp_path / "old.json"
    gpu.benchmark_links(devices=[0, 1], size=2000, repeats=2, save=old)
    assert live().links[0].transfer_gbs == pytest.approx(2.0)
    runtime.blocked = True
    path = tmp_path / "links.json"
    measured = gpu.benchmark_links(size=2000, repeats=2, save=path)
    assert "0-1" in measured.message
    assert measured.links[0].peer is True and measured.links[0].transfer_gbs is None
    with pytest.raises(ValueError, match="peer access"):
        gpu.load_links(old)
    runtime.blocked = False
    assert not _cooperative_cuda.can_read_peers(os.getpid(), (0, 1))
    n = 1_000_000
    profile = gpu.GraphProfile(n, n, n, True, 1.0, 1, 0.0, 1 / (n - 1), 1, 1)
    immediate = gpu.recommend(profile, "wcc", count=2)
    _link_probe._samples.clear()
    loaded = gpu.load_links(path)
    assert loaded.links[0].peer is True
    for plan in (immediate, gpu.recommend(profile, "wcc", count=2, snapshot=loaded)):
        options = {c.devices: c for c in plan.candidates}
        assert options[0, 1].transfer_gbs is None
        assert options[1, 2].transfer_gbs == pytest.approx(2.0)
        assert options[0, 2].transfer_gbs == pytest.approx(1.0)
        # A full parent costs four bytes per node, the staged mask only one.
        assert options[1, 2].exchange_score == pytest.approx(0.02 + 4 / 2)
        assert options[0, 2].exchange_score == pytest.approx(0.02 + 1 / 1)

    recovered = gpu.benchmark_links(devices=[0, 1], size=3000, repeats=2)
    assert recovered.links[0].transfer_gbs == pytest.approx(3.0)
    runtime.blocked = True
    assert _cooperative_cuda.can_read_peers(os.getpid(), (0, 1))

    data = json.loads(path.read_bytes())
    for bad in (dict(bytes=2000.0), dict(bytes=1023), dict(repeats=True)):
        path.write_text(json.dumps(dict(data, **bad)))
        with pytest.raises(ValueError):
            gpu.load_links(path)
    for flag in (True, np.bool_(True)):
        with pytest.raises(ValueError):
            gpu.benchmark_links(repeats=flag)


def test_wcc_peer_failure_blocks_direct_profile_without_probing(
    tmp_path, link_runtime, monkeypatch
):
    from easygraph.gpu import _components

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    runtime, _ = link_runtime
    path = tmp_path / "direct.json"
    saved = gpu.benchmark_links(devices=[0, 1], size=2000, repeats=1, save=path)
    # A saved measurement does not imply that this process has enabled access.
    _cooperative_cuda.can_read_peers.cache_clear()
    runtime.blocked = True
    graph = gpu.from_csr([0, 1, 2], [1, 0])
    with gpu.use(devices=(0, 1)):
        _cooperative.current().record_inventory(saved)
        assert not _components.can_read_peers(os.getpid(), (0, 1))
        # Another operation can use the opposite order while WCC still stages.
        runtime.blocked = False
        assert _cooperative_cuda.can_read_peers(os.getpid(), (1, 0))
        assert not _components.can_read_peers(os.getpid(), (0, 1))
        monkeypatch.setitem(sys.modules, "cupy", None)
        live = gpu.recommend(graph, "wcc", count=2)
        assert live.candidates[0].transfer_gbs is None
        remote = gpu.recommend(graph, "wcc", count=2, snapshot=saved)
        peer = next(c for c in remote.candidates if c.devices == (0, 1))
        assert peer.transfer_gbs == pytest.approx(2.0)
    _link_probe._samples.clear()
    with pytest.raises(ValueError, match="peer access"):
        gpu.load_links(path)


def test_link_profile_uses_snapshot_bandwidth_limits(tmp_path, link_runtime):
    _, live = link_runtime
    path = tmp_path / "rates.json"
    gpu.benchmark_links(
        devices=[0, 1], size=2000, repeats=1, include_host=True, save=path
    )
    data = json.loads(path.read_bytes())
    pair = next(iter(data["pairs"]))
    host = next(iter(data["host"]))
    original = live()
    for direct, rates in (
        (1e-7, [3, 4]),
        (5e-324, [3, 4]),
        (3, [1e-7, 4]),
        (3, [4, 5e-324]),
    ):
        data["pairs"][pair] = direct
        data["host"][host] = rates
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="Invalid transfer rates"):
            gpu.load_links(path)
        assert live() == original

    data["pairs"][pair] = 1e-6
    data["host"][host] = [1e-6, 1e6]
    path.write_text(json.dumps(data))
    loaded = gpu.load_links(path)
    assert (loaded.devices[0].upload_gbs, loaded.devices[0].download_gbs) == (1e-6, 1e6)
    graph = gpu.from_csr([0, 1, 2], [1, 0])
    plan = gpu.recommend(graph, "wcc", count=2, snapshot=loaded)
    assert next(c for c in plan.candidates if c.devices == (0, 1)).transfer_gbs == 1e-6
