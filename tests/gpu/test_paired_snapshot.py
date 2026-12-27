"""Two cards share one request. No user data or CUDA state is retained."""

import importlib.util
import sys

from contextlib import nullcontext
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative
from easygraph.gpu import _prepared_graph
from easygraph.gpu._upload import _Upload


@pytest.fixture
def columns():
    return (
        np.array([0, 2, 3, 3, 3], dtype=np.int32),
        np.array([1, 2, 2], dtype=np.int32),
        np.array([0, 8, 0], dtype=np.uint8),
    )


@pytest.fixture
def staged(monkeypatch):
    log = []
    room = [1 << 30]
    original = importlib.util.find_spec

    def available(name, *args, **kwargs):
        return object() if name == "cupy" else original(name, *args, **kwargs)

    class Pair:
        _device_allocation = (None, 8192)

        def __init__(self, first, second, r, c, w, reverse, directed):
            assert not reverse
            self.costs = None if w is None else tuple(w)
            log.append(("upload", first, second, directed, self.costs))

        def query(self, op, **params):
            log.append(("call", op, params["source"]))
            if op == "sssp":
                assert params["weighted"]
                first, direct, second = map(int, self.costs)
                return np.array([0, first, min(direct, first + second), np.inf]), 0
            assert op == "bfs"
            return np.array([0, 1, 1, -1], dtype="i4"), 0

    def reserve(a, b):
        log.append(("free", a, b))
        return room[0]

    native = SimpleNamespace(
        _CompactPair=Pair,
        _CompactWorkflow=object,
        _compact_snapshot=object,
        _compact_pair_bytes=reserve,
        _compact_cooperative=lambda d: True,
    )
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", available)
    monkeypatch.setattr(_cooperative, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    return log, room, native


def _idle_board(i, busy=0):
    return eg.gpu.Device(
        i,
        "GPU",
        str(i),
        str(i),
        (8, 9),
        128,
        8 << 30,
        supported=True,
        free_bytes=8 << 30,
        compute_processes=busy,
        utilization=0,
        memory_utilization=0,
    )


def _sample_pair(monkeypatch, staged, boards):
    _, _, native = staged
    native._graph_row_summary = lambda row: (2, 5, 0)
    inv = eg.gpu.Inventory(tuple(boards), (), len(boards), "test", "test", True)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: inv)
    return inv


@pytest.mark.parametrize(
    "readings,checks,chosen",
    [
        ((9, 0), 1, True),
        ((9, 6, 5), 2, True),
        ((9, 9, 9, 9), 3, False),
        ((9, 9, 9, 0), 3, True),
        ((9, "process"), 1, False),
        ((9, "unknown"), 1, False),
        ((9, "changed"), 1, False),
        ((9, "smi"), 1, False),
        (("memory", 0), 1, True),
    ],
)
def test_large_placement_uses_confirmed_readings_only(
    staged, monkeypatch, readings, checks, chosen
):
    from dataclasses import replace

    from easygraph.gpu import _compact_workflow as impl

    log, _, _ = staged
    n = 1 << 19
    row = np.ones(n + 1, dtype="i4")
    row[0] = 0
    graph = eg.gpu.from_csr(row, np.array([1], "i4"))
    job = (0, graph, "bfs", None, {"source": 0})
    active = _cooperative.Configuration(None, None)
    waits = []
    samples = iter(readings)

    def observe():
        signal = next(samples)
        card = replace(
            _idle_board(0, int(signal == "process")),
            uuid="different" if signal == "changed" else "0",
            utilization=signal
            if type(signal) is int
            else None
            if signal == "unknown"
            else 0,
            memory_utilization=15 if signal == "memory" else 1,
        )
        return eg.gpu.Inventory(
            (card,), (), 1, "nvidia-smi" if signal == "smi" else "NVML", "test", True
        )

    monkeypatch.setattr(_cooperative, "mygpu", observe)
    monkeypatch.setattr(impl, "sleep", waits.append)

    def recommend():
        if active.inventory.available:
            return (0,), ["auto"]
        return (), ()

    pick = impl._compact_choice(_cooperative, active, None, [job], recommend)
    assert waits == [0.12, 0.20, 0.32][:checks]
    assert next(samples, None) is None and not log
    if chosen:
        assert pick[0] == (0,) and active.inventory.devices[0].idle is True
        assert "Rechecked" in pick[1][0]
    else:
        assert pick is None and active.inventory.devices[0].idle is False


@pytest.mark.parametrize(
    "case",
    [
        "small",
        "explicit",
        "busy",
        "low",
        "unknown",
        "free",
        "smi",
        "io_missing",
        "own",
        "rejected",
        "no telemetry",
        "enough",
        "unsupported",
        "width",
        "other",
    ],
)
def test_immediate_placements_do_not_wait(staged, monkeypatch, case):
    from dataclasses import replace

    from easygraph.gpu import _compact_workflow as impl

    n = 100 if case == "small" else 1 << 19
    row = np.ones(n + 1, dtype="i4")
    row[0] = 0
    graph = eg.gpu.from_csr(row, np.array([1], "i4"))
    job = (0, graph if case != "other" else object(), "bfs", None, {"source": 0})
    active = _cooperative.Configuration(
        (0,) if case == "explicit" else None, None, count=2 if case == "width" else None
    )
    if case == "rejected":
        active.rejected.add(0)
    base = _idle_board(0, int(case == "busy"))
    d = replace(
        base,
        utilization=5 if case == "free" else 8,
        free_bytes=(1 << 30) if case == "low" else base.free_bytes,
        compute_processes=None if case == "unknown" else base.compute_processes,
        context_active=case == "own",
        supported=case != "unsupported",
        memory_utilization=None if case == "io_missing" else 0,
    )
    cards = (d, _idle_board(1)) if case == "enough" else (d,)
    report = eg.gpu.Inventory(
        cards,
        (),
        len(cards),
        "nvidia-smi"
        if case == "smi"
        else "no telemetry"
        if case == "no telemetry"
        else "NVML",
        "test",
        True,
    )
    monkeypatch.setattr(_cooperative, "mygpu", lambda: report)
    monkeypatch.setattr(impl, "sleep", lambda t: pytest.fail("unexpected wait"))
    inventory, checks = impl._placement_sample(_cooperative, active, [job])
    assert inventory is report and not checks


@pytest.mark.parametrize(
    "op,params,waits",
    [
        ("ego_metrics", {}, 1),
        ("constraint", {}, 1),
        ("hierarchy", {"nodes": None}, 1),
        ("constraint", {"nodes": [1, 2]}, 0),
        ("bfs", {"source": 1}, 0),
    ],
)
def test_hub_workload_rechecks_activity_only_for_full_ego_jobs(
    monkeypatch, op, params, waits
):
    from dataclasses import replace

    from easygraph.gpu import _compact_workflow as impl

    # One hub has over 2**26 two-hop walks. The graph itself is small.
    leaves = (1 << 13) + 1
    row = np.r_[0, leaves + np.arange(leaves + 1)].astype("i4")
    col = np.r_[np.arange(1, leaves + 1), np.zeros(leaves, "i4")].astype("i4")
    graph = eg.gpu.from_csr(row, col, directed=False)
    active = _cooperative.Configuration(None, None)
    card = _idle_board(0)
    samples = iter((replace(card, utilization=12), card))
    delays = []

    def observe():
        return eg.gpu.Inventory((next(samples),), (), 1, "NVML", "test", True)

    monkeypatch.setattr(_cooperative, "mygpu", observe)
    monkeypatch.setattr(impl, "sleep", delays.append)
    inventory, count = impl._placement_sample(
        _cooperative, active, [(0, graph, op, None, params)]
    )
    assert len(delays) == count == waits
    assert inventory.devices[0].idle is bool(waits)


def test_planned_pair_excludes_busy_ordinal(staged, columns, monkeypatch):
    log, _, _ = staged
    _sample_pair(
        monkeypatch, staged, [_idle_board(0), _idle_board(1, 1), _idle_board(2)]
    )
    r, c, w = columns
    result = eg.gpu.run_csr(r, c, "bfs", source=0, weights=w, count=2)
    step = result.steps[0]
    assert step.devices == (0, 2)
    assert step.placement == "fixed_count" and step.solver == "paired_device_csr"
    np.testing.assert_array_equal(step.value, [0, 1, 1, -1])
    assert result.cache["transient_csr_bytes"] == 8192 and not result.cache["bytes"]
    assert log == [("free", 0, 2), ("upload", 0, 2, True, None), ("call", "bfs", 0)]


def test_automatic_pair_respects_order_and_shared_choice(staged, columns, monkeypatch):
    from easygraph.gpu import _planner

    log, _, _ = staged
    _sample_pair(monkeypatch, staged, [_idle_board(i) for i in range(2)])
    choices = [(1, 0), (0, 1), (1, 0)]

    def choose(*args, **kwargs):
        return SimpleNamespace(count=2, devices=choices.pop(), reason="measured pair")

    monkeypatch.setattr(_planner, "_rank", choose)
    graph = _Upload(*columns, True)
    job = (0, graph, "bfs", None, {"source": 0})
    active = _cooperative.Configuration(None, None)
    assert graph.execution(_cooperative, active, [job, job], True, 1) is None
    assert not log
    r, c, w = columns
    result = eg.gpu.run_csr(r, c, "bfs", source=0, weights=w)
    step = result.steps[0]
    assert step.devices == (1, 0)
    assert step.placement == "automatic" and step.reason == "measured pair"
    np.testing.assert_array_equal(step.value, [0, 1, 1, -1])
    assert log == [("free", 1, 0), ("upload", 1, 0, True, None), ("call", "bfs", 0)]


@pytest.mark.parametrize(
    "case", ["busy", "unknown", "small", "stale", "context", "probe"]
)
def test_both_planned_replicas_must_fit_before_upload(
    case, staged, columns, monkeypatch
):
    from dataclasses import replace
    from time import perf_counter

    log, room, native = staged
    card = _idle_board(1, int(case == "busy"))
    if case == "unknown":
        card = replace(card, compute_processes=None)
    if case == "small":
        card = replace(card, total_bytes=256 << 20, free_bytes=256 << 20)
    if case == "context":
        room[0] = 256 << 20
    if case == "probe":
        del native._compact_pair_bytes
    inv = _sample_pair(monkeypatch, staged, [_idle_board(0), card])
    graph = _Upload(*columns, True)
    job = (0, graph, "bfs", None, {"source": 0})
    active = _cooperative.Configuration(None, None, count=2)
    if case == "stale":
        active.inventory = inv
        active.updated = perf_counter()
    assert graph.execution(_cooperative, active, [job], True, 1) is None
    assert log == ([("free", 0, 1)] if case == "context" else [])


def test_count_pair_preserves_borrowed_graph_and_does_not_extend_session(
    staged, columns, monkeypatch
):
    from easygraph.gpu import _compact_workflow

    log, _, native = staged
    _sample_pair(monkeypatch, staged, [_idle_board(i) for i in range(2)])
    graph = eg.gpu.from_csr(*columns)
    job = (0, graph, "bfs", None, {"source": 0})
    active = _cooperative.Configuration(None, None, count=2)
    assert _compact_workflow.select(_cooperative, active, graph, [job]) is None
    assert not log
    selected = _compact_workflow.select(
        _cooperative, active, graph, [job], single_use=True
    )
    assert selected.devices == (0, 1)
    assert selected.build is native._CompactPair and selected.single_use
    assert log == [("free", 0, 1)]


def test_csr_dry_run_prices_a_fresh_graph_without_a_cuda_probe(
    staged, columns, monkeypatch
):
    log, _, _ = staged
    _sample_pair(monkeypatch, staged, [_idle_board(0), _idle_board(1)])
    r, c, w = columns
    plan = eg.gpu.run_csr(r, c, "wcc", weights=w, cycles=4, dry_run=True)
    assert len(plan.devices) == 1
    assert "extra startup" in plan.steps[0].reason
    ordinary = eg.gpu.from_csr(r, c, w).run("wcc", cycles=4, dry_run=True)
    assert "extra startup" not in ordinary.steps[0].reason
    forced = eg.gpu.run_csr(r, c, "wcc", weights=w, cycles=4, dry_run=True, count=2)
    assert forced.devices == (0, 1)
    assert "extra startup" not in forced.steps[0].reason
    with pytest.raises(ValueError):
        eg.gpu.run_csr(r, c[::-1].copy(), "wcc", weights=w, cycles=4, dry_run=True)
    assert not log


@pytest.mark.parametrize("op", ["pr", "wcc"])
def test_startup_is_separate_from_existing_placements_and_full_links(op):
    from dataclasses import replace

    from easygraph.gpu import _planner

    cards = tuple(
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
        for i in range(2)
    )
    host = eg.gpu.Inventory(cards, (), 2, "test", "test", True)
    link = eg.gpu.Link(0, 1, True, "NVSwitch", transfer_gbs=100.0)
    fast = replace(host, links=(link,))
    p = eg.gpu.GraphProfile(
        1 << 23,
        1 << 28,
        1 << 28,
        True,
        32.0,
        100,
        1.2,
        0.01,
        8,
        4096,
        weight_bytes=1,
        compact=True,
        remote_source_fraction=0.05,
        sink_fraction=0.22,
    )

    def pick(inv, calls, fresh=True, **kwargs):
        return _planner._rank(
            p, op, {}, inv, layout_calls=calls, transient_csr=fresh, **kwargs
        )

    middle = 20 if op == "pr" else 256
    resident = pick(host, middle, False)
    assert resident.count == 2
    assert pick(host, middle).count == 1
    assert pick(fast, middle).count == 2
    assert pick(host, 4096).count == 2
    assert pick(host, 1, count=2) == pick(host, 1, False, count=2)
    times = {(0,): 4.0, (0, 1): 3.0}
    assert pick(host, 1, measured=times) == pick(host, 1, False, measured=times)
    assert pick(host, 1, measured=times).count == 2
    assert pick(host, middle, False) == resident


@pytest.mark.parametrize("directed", [True, False])
def test_explicit_order_and_transient_bytes(staged, columns, directed):
    log, _, _ = staged
    r, c, w = columns
    if not directed:
        # Reverse weights must be verified even for an unweighted traversal.
        r = np.array([0, 2, 3, 4, 4], "i4")
        c = np.array([1, 2, 0, 0], "i4")
        w = np.array([0, 8, 0, 8], "u1")
    with eg.gpu.use(devices=[2, 0]):
        a = eg.gpu.run_csr(
            r, c, "bfs", source=0, weights=w, directed=directed, cycles=3
        )
        for step in a.steps:
            assert tuple(step.devices) == (2, 0) and step.solver == "paired_device_csr"
            np.testing.assert_array_equal(step.value, [0, 1, 1, -1])
        assert a.cache["transient_csr_bytes"] == 8192 and a.cache["bytes"] == 0
        costs = None if directed else (0, 8, 0, 8)
        assert (
            log
            == [("free", 2, 0), ("upload", 2, 0, directed, costs)]
            + [("call", "bfs", 0)] * 3
        )
        size = 2 * (r.nbytes + c.nbytes + (0 if directed else w.nbytes))
        assert [step.new_input_bytes for step in a.steps] == [size, 0, 0]
        assert [step.reused_input_bytes for step in a.steps] == [0, size, size]
        assert (
            a.cache["new_input_bytes"] == size
            and a.cache["reused_input_bytes"] == 2 * size
        )
        w[0] = 1
        if not directed:
            w[2] = 1
        b = eg.gpu.run_csr(
            r, c, "bfs", source=0, weights=w, directed=directed, output="python"
        )
        costs = None if directed else (1, 8, 1, 8)
        assert log[-3:] == [
            ("free", 2, 0),
            ("upload", 2, 0, directed, costs),
            ("call", "bfs", 0),
        ]
        assert b.steps[0].new_input_bytes == size and not b.steps[0].reused_input_bytes
        assert dict(b.last("bfs")) == {0: 0, 1: 1, 2: 1}
        assert not eg.gpu.cache_info()["bytes"]


def test_directed_raw_pair_shares_costs_with_a_later_weighted_step(staged, columns):
    log, _, _ = staged
    r, c, w = columns
    w[:] = (2, 8, 1)
    run = eg.gpu.run_csr(r, c, ["bfs", "sssp"], source=0, weights=w, devices=(2, 0))
    assert log == [
        ("free", 2, 0),
        ("upload", 2, 0, True, (2, 8, 1)),
        ("call", "bfs", 0),
        ("call", "sssp", 0),
    ]
    size = 2 * (r.nbytes + c.nbytes + w.nbytes)
    assert [s.new_input_bytes for s in run.steps] == [size, 0]
    assert [s.reused_input_bytes for s in run.steps] == [0, size]
    np.testing.assert_array_equal(run.last("bfs"), [0, 1, 1, -1])
    np.testing.assert_array_equal(run.last("sssp"), [[0, 2, 3, np.inf]])


@pytest.mark.parametrize(
    "linked,bfs_bytes,sssp_bytes", [(False, (16, 0), (48, 0)), (True, (0, 8), (0, 24))]
)
def test_paired_paths_publish_measured_bytes_including_zero(
    staged, columns, linked, bfs_bytes, sssp_bytes
):
    _, _, native = staged
    row, col, weights = columns
    weights[:] = (2, 8, 1)
    traffic = {"bfs": bfs_bytes, "sssp": sssp_bytes}

    class Pair(native._CompactPair):
        _linked = linked
        _device_allocations = ((4096, 4096), (8192, 4096))

        def __init__(self, *args, exchange):
            assert exchange is True
            super().__init__(*args)

        def query(self, op, *, transport, **params):
            assert transport is True and params["source"] == 0
            value, sweeps = super().query(op, **params)
            host, peer = traffic[op]
            return value, sweeps, host, peer, 0, 0, 0

    native._CompactPair = Pair
    for ops in (["bfs"], ["bfs", "sssp"]):
        run = eg.gpu.run_csr(row, col, ops, source=0, weights=weights, devices=(2, 0))
        assert [step.operation for step in run.steps] == ops
        for step in run.steps:
            assert step.solver == "paired_device_csr" and step.devices == (2, 0)
            assert (step.staged_payload_bytes, step.peer_payload_bytes) == traffic[
                step.operation
            ]
        np.testing.assert_array_equal(run.last("bfs"), [0, 1, 1, -1])
        if "sssp" in ops:
            np.testing.assert_array_equal(run.last("sssp"), [[0, 2, 3, np.inf]])
        last = eg.gpu.last_execution()
        assert last["operation"] == ops[-1]
        assert (last["staged_payload_bytes"], last["peer_payload_bytes"]) == traffic[
            ops[-1]
        ]


def test_pair_constraints_fall_back_before_any_upload(staged, columns):
    log, room, native = staged
    graph = _Upload(*columns, True)
    jobs = [(0, graph, "bfs", None, {"source": 0})]

    def fast(active, steps=jobs):
        return graph.execution(_cooperative, active, steps, True, 1)

    with eg.gpu.use(devices=[2, 0]):
        active = _cooperative._local.get()
        assert fast(active) is not None
        for free in [0, 256 << 20]:
            room[0] = free
            assert fast(active) is None
        assert log == [("free", 2, 0)] * 3
        room[0] = 1 << 30
        assert fast(active, [(0, graph, "kcore", None, {})]) is None
        assert fast(active, [(0, graph, "pr", None, {"weight": "weight"})]) is None
        active.inventory = object()
        assert fast(active) is None
        active.inventory = None
        del native._CompactPair
        assert fast(active) is None
    assert log == [("free", 2, 0)] * 3


def test_private_graph_query_reuses_the_paired_kernel_only_for_one_request(
    staged, columns
):
    log, _, _ = staged
    # The host has already validated these double weights. An unweighted
    # traversal should not try to transfer them as opaque byte costs.
    r, c, w = columns
    g = eg.gpu.from_csr(r, c, w.astype("f8") * 1.5)
    result = g.run("bfs", source=0, devices=[1, 0])
    assert log == [("free", 1, 0), ("upload", 1, 0, True, None), ("call", "bfs", 0)]
    assert result.steps[0].solver == "paired_device_csr"
    np.testing.assert_array_equal(result.last("bfs"), [0, 1, 1, -1])
    assert result.cache["transient_csr_bytes"] == 8192
    assert result.steps[0].new_input_bytes == 2 * (r.nbytes + c.nbytes)
    assert not result.steps[0].reused_input_bytes


def test_large_owned_csr_reuses_layout_only_in_its_session(staged, monkeypatch):
    log, _, native = staged
    n = (1 << 22) + 1
    row = np.full(n + 1, 3, dtype="i4")
    row[:2] = [0, 2]
    graph = eg.gpu.from_csr(row, np.array([1, 2, 2], "i4"))
    _sample_pair(monkeypatch, staged, [_idle_board(0)])

    class Layout:
        _device_allocation = (5336, 128 << 20)

        def __init__(self, device, offsets, targets, costs, incoming, directed):
            assert device == 0 and costs is None and not incoming and directed
            log.append("upload")

        def query(self, op, source):
            assert op == "bfs"
            result = np.full(n, -1, dtype="i4")
            result[source:3] = 1
            result[source] = 0
            return result, 0

    native._compact_snapshot = Layout
    with eg.gpu.use(devices=[0]):
        first = graph.run("bfs", source=0)
        second = graph.run("bfs", source=1)
        assert first.steps[0].solver == "verified_device_csr"
        assert second.steps[0].reused_input_bytes == first.steps[0].new_input_bytes > 0
        assert not second.steps[0].new_input_bytes
        assert second.cache["bytes"] == 128 << 20
    assert log == ["upload"]
    np.testing.assert_array_equal(first.last("bfs")[:4], [0, 1, 1, -1])
    np.testing.assert_array_equal(second.last("bfs")[:4], [-1, 0, 1, -1])
    graph.run("bfs", source=0, devices=[0])
    assert log == ["upload", "upload"]


def test_large_editable_graph_keeps_byte_costs_fresh(staged):
    log, _, native = staged
    n = (1 << 19) + 1
    row = np.ones(n + 1, dtype="i4")
    row[0] = 0
    graph = eg.gpu.from_csr(row, np.array([1], "i4"), np.array([9], "u1"))

    class Layout:
        _device_allocation = (5376, 16 << 20)

        def __init__(self, ordinal, row, col, costs, incoming, directed):
            assert ordinal == 0 and not incoming and directed
            self.cost = costs.item()
            log.append(("upload", self.cost))

        def query(self, op, **params):
            assert op == "sssp" and params["weighted"] and params["source"] == 0
            out = np.full(n, np.inf)
            out[0], out[1] = 0.0, self.cost
            return out, 0

    native._compact_free_bytes = lambda d: 1 << 30
    native._compact_snapshot = Layout
    a = graph.run("sssp", devices=[0], source=0)
    graph.update_weights([(0, 1, 7)])
    b = graph.run("sssp", devices=[0], source=0)
    assert [result.last("sssp")[0, 1] for result in (a, b)] == [9, 7]
    assert log == [("upload", 9), ("upload", 7)]
    for result in (a, b):
        assert not result.cache["bytes"]
        assert result.cache["transient_csr_bytes"] == 16 << 20


@pytest.mark.parametrize("cycles", [1, 2, 4])
def test_private_csr_reuses_columns_within_a_call_only(staged, cycles):
    log, _, native = staged
    n = 1 << 19
    row = np.ones(n + 1, dtype="i4")
    row[0] = 0
    col = np.array([1], dtype="i4")
    cost = np.array([7], dtype="u1")
    graph = eg.gpu.from_csr(row, col, cost)
    size = row.nbytes + col.nbytes + cost.nbytes

    class Layout:
        _device_allocation = (4096, 16 << 20)

        def __init__(self, device, r, c, w, reverse, directed):
            assert device == 0 and not reverse and directed
            assert r.size == n + 1 and c.item() == 1
            self.first = w.item()
            log.append(("upload", self.first))

        def query(self, op, **kw):
            assert kw["source"] == 0
            log.append(op)
            if op == "bfs":
                x = np.full(n, -1, dtype="i4")
                x[:2] = (0, 1)
                return x, 0
            assert op == "sssp" and kw["weighted"]
            x = np.full(n, np.inf)
            x[:2] = (0, self.first)
            return x, 0

    native._compact_free_bytes = lambda d: 1 << 31
    native._compact_snapshot = Layout

    def run():
        return graph.run(
            ["bfs", "sssp"],
            source=0,
            devices=[0],
            cycles=cycles,
            keep="last",
        )

    a = run()
    graph.update_weights([(0, 1, 13)])
    b = run()
    queries = ["bfs", "sssp"] * cycles
    assert log == [("upload", 7)] + queries + [("upload", 13)] + queries
    for attempt, value in ((a, 7), (b, 13)):
        distances = attempt.last("sssp")
        assert distances.shape == (1, n)
        np.testing.assert_array_equal(distances[0, :2], [0, value])
        assert np.isposinf(distances[0, 2:]).all()
        assert [step.operation for step in attempt.steps] == queries
        assert all(step.value is None for step in attempt.steps[:-1])
        for i, step in enumerate(attempt.steps):
            assert step.solver == "verified_device_csr" and step.devices == (0,)
            assert step.cycle == i // 2
            assert step.new_input_bytes == (0 if i else size)
            assert step.reused_input_bytes == (size if i else 0)
        assert attempt.cache["transient_csr_bytes"] == 16 << 20
        assert not attempt.cache["bytes"]
        assert attempt.cache["new_input_bytes"] == size
        assert attempt.cache["reused_input_bytes"] == size * (cycles * 2 - 1)
    last = eg.gpu.last_execution()
    assert last["operation"] == "sssp" and last["devices"] == (0,)
    assert last["reused_input_bytes"] == size and last["new_input_bytes"] == 0


def test_private_sequences_defer_to_ordinary_placement(staged, monkeypatch):
    from easygraph.gpu import _compact_dispatch as dispatch

    # Observe the same call a compiled build receives without initializing a driver.
    seen = []
    width = 1 << 19
    row = np.ones(width + 1, dtype="i4")
    row[0] = 0
    g = eg.gpu.from_csr(row, np.array([1], "i4"), np.array([5], "u1"))

    class Stop(Exception):
        pass

    def inspect(engine, active, graph, jobs, dense, *, single_use=False, paired=()):
        seen.append(
            (single_use, dispatch.eligible(engine, active, allow_pair=single_use))
        )
        raise Stop

    monkeypatch.setattr(dispatch, "select", inspect)
    sequence = ["bfs", "sssp"]
    for settings in (
        {"cycles": 5},
        {"devices": [1, 0]},
        {"count": 2},
        {"on_step": lambda step: None},
    ):
        with pytest.raises(Stop):
            g.run(sequence, source=0, **settings)
        assert not seen[-1][0]
    with eg.gpu.use(devices=[0]):
        with pytest.raises(Stop):
            g.run(sequence, source=0)
        assert not seen[-1][0]
    for settings in ({"cache_bytes": 0}, {"beta": 0.5}):
        with pytest.raises(Stop):
            g.run(sequence, source=0, **settings)
        assert not seen[-1][1]
    monkeypatch.setitem(sys.modules, "cupy", object())
    with pytest.raises(Stop):
        g.run(sequence, source=0)
    assert not seen[-1][1]


def test_pair_binding_rejects_mixed_or_invalid_inputs(columns):
    native = _prepared_graph._native()
    if not hasattr(native, "_CompactPair"):
        pytest.skip("requires a native CUDA build")
    row, col, cost = columns
    for args in (
        (0, 0, row, col, cost),
        (-1, 1, row, col, cost),
        (0, 1, row.astype("i8"), col, cost),
        (0, 1, row, col, cost[:-1]),
    ):
        with pytest.raises(ValueError):
            native._CompactPair(*args, False, True)
    assert not native._compact_pair_bytes(0, 0)
    assert not native._compact_pair_bytes(-1, 0)


def _cuda_pair(native, minimum=256 << 20):
    # The native probe checks both devices, including the current ordinal.
    # Device.supported additionally requires CuPy, which direct queries don't.
    ids = (d.id for d in eg.gpu.info().devices)
    for pair in combinations(ids, 2):
        if native._compact_pair_bytes(*pair) >= minimum:
            return pair
    pytest.skip("requires two compatible CUDA devices with enough free memory")


def test_native_pair_uses_later_visible_device_without_cupy(monkeypatch):
    cards = tuple(SimpleNamespace(id=i, supported=False) for i in range(3))
    monkeypatch.setattr(
        eg.gpu, "info", lambda: SimpleNamespace(devices=cards, cupy=False)
    )
    native = SimpleNamespace(
        _compact_pair_bytes=lambda a, b: (512 if (a, b) == (0, 2) else 128) << 20
    )
    try:
        assert _cuda_pair(native, 512 << 20) == (0, 2)
    except pytest.skip.Exception as exc:
        pytest.fail(f"Skipped a usable native pair: {exc}")


@pytest.mark.gpu
@pytest.mark.parametrize("reverse", [False, True])
def test_pair_outputs_match_global_cpu_targets(reverse):
    native = _prepared_graph._native()
    if not hasattr(native, "_CompactPair"):
        pytest.skip("requires a native CUDA build")
    order = _cuda_pair(native)
    if reverse:
        order = order[::-1]
    # The first source edge leads through a zero-weight cycle. The two
    # edge shards share a vertex, with an extra isolated sink.
    row = np.array([0, 2, 3, 5, 6, 7, 7, 7], "i4")
    col = np.array([1, 3, 2, 1, 4, 4, 5], "i4")
    cost = np.array([0, 7, 0, 0, 9, 1, 255], "u1")
    pair = native._CompactPair(*order, row, col, cost, True, True)
    with pytest.raises(ValueError):
        pair.query("bfs", source=len(row))
    with pytest.raises(ValueError):
        pair.query("pr", alpha=1.0)
    with pytest.raises(ValueError):
        native._CompactPair(*order, row, col, cost, False, False)
    for _ in range(2):
        a, _ = pair.query("sssp", weighted=True)
        np.testing.assert_array_equal(a, [0, 0, 0, 7, 8, 263, np.inf])
        b, _ = pair.query("bfs")
        np.testing.assert_array_equal(b, [0, 1, 2, 1, 2, 3, -1])
        labels, _ = pair.query("wcc")
        np.testing.assert_array_equal(labels, [0, 0, 0, 0, 0, 0, 6])
        rank, steps = pair.query("pr", threshold=1e-14, limit=500)
        x = np.full(7, 1.0 / 7)
        sweeps = 0
        for _ in range(500):
            sweeps += 1
            y = np.full(7, (0.15 + 0.85 * x[5:].sum()) / 7)
            for j in range(5):
                out = col[row[j] : row[j + 1]]
                y[out] += 0.85 * x[j] / len(out)
            err = np.linalg.norm(x - y, 1)
            x = y
            if err < 1e-14:
                break
        assert abs(steps - sweeps) <= 1
        np.testing.assert_allclose(rank, x, atol=1e-14, rtol=0.0)


@pytest.mark.gpu
@pytest.mark.parametrize("flow", ["disjoint", "one", "dense", "mixed"])
def test_paired_rank_boundary_traffic(flow):
    """The global stopping rule also holds when one side has no outbox."""
    native = _prepared_graph._native()
    if not hasattr(getattr(native, "_CompactPair", None), "_rank_exchange"):
        pytest.skip("requires a native CUDA build with boundary exchange")
    devices = _cuda_pair(native)[::-1]
    n = (1 << 18) + 7
    cut = n // 2
    rows = np.arange(n + 1, dtype="i4")
    targets = rows[:-1].copy()
    count = 0
    if flow == "one":
        targets[0] = cut
        count = 1
    elif flow in ("dense", "mixed"):
        targets[:cut] = np.arange(cut, 2 * cut, dtype="i4")
        count = cut
        if flow == "dense":
            targets[cut:] = np.arange(n - cut, dtype="i4") % cut
            count = n
    pair = native._CompactPair(*devices, rows, targets, None, True, True)
    expected = np.full(n, 1.0 / n)
    for _ in range(4):
        expected = 0.15 / n + 0.85 * np.bincount(targets, weights=expected, minlength=n)
    values, sweeps, transferred = pair._rank_exchange(0.85, 0.0, 4)
    np.testing.assert_allclose(values, expected, rtol=1e-13, atol=0.0)
    assert sweeps == 4 and transferred == 16 * count * 3
    _, sweeps, transferred = pair._rank_exchange(0.85, 2.0, 4)
    assert sweeps == 1 and transferred == 8 * count
    _, sweeps, transferred = pair._rank_exchange(0.85, 0.0, 1)
    assert sweeps == 1 and transferred == 0


def test_precision_applies_to_each_paired_step(staged, columns):
    log, _, native = staged
    rows, col, _ = columns

    class Pair:
        _device_allocation = (None, 8192)

        def __init__(self, first, second, r, c, w, reverse, directed):
            assert reverse and (first, second) == (2, 0)

        def _rank_feedback(self, **kw):
            log.append("feedback")
            return np.full(4, 0.25), 18, 100, 5, 54, 90

        def _rank_exchange(self, **kw):
            log.append("double")
            return np.full(4, 0.25), 17, 160

    native._CompactPair = Pair
    with eg.gpu.use(devices=[2, 0], rank_precision="fp64"):
        exact = eg.gpu.run_csr(rows, col, "pr").steps[0]
        mixed = eg.gpu.run_csr(rows, col, "pr", rank_precision="auto").steps[0]
        again = eg.gpu.run_csr(rows, col, "pr").steps[0]
    assert [s for s in log if type(s) is str] == ["double", "feedback", "double"]
    assert exact.rank_sweeps == again.rank_sweeps == 17
    assert exact.rank_delta_steps is None and again.rank_saved_bytes is None
    assert mixed.rank_sweeps == 18 and mixed.rank_delta_steps == 5
    assert (
        mixed.staged_payload_bytes,
        mixed.rank_staged_bytes,
        mixed.rank_saved_bytes,
    ) == (100, 54, 90)


@pytest.mark.gpu
@pytest.mark.parametrize("eps,limit", [(1e-6, 200), (1e-13, 250)])
def test_paired_feedback_restarts_and_proves_a_complete_sweep(eps, limit):
    native = _prepared_graph._native()
    if not hasattr(getattr(native, "_CompactPair", None), "_rank_feedback"):
        pytest.skip("requires a native CUDA build with paired rank transport")
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("paired run_csr requires a discoverable CuPy package")
    devices = _cuda_pair(native, 512 << 20)[::-1]
    # A prior test can import CuPy. With an existing CuPy runtime the library
    # intentionally uses the regular engine. Exercise the paired transport in
    # a fresh interpreter without removing or replacing anyone's CUDA modules.
    import os
    import subprocess

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    env.pop("PYTHONOPTIMIZE", None)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            __file__,
            str(eps),
            str(limit),
            eg.__file__,
            native.__file__,
            *map(str, devices),
        ],
        env=env,
        timeout=120,
    )
    if result.returncode == 77:
        pytest.skip("selected CUDA pair unavailable in the fresh interpreter")
    result.check_returncode()


def _check_paired_feedback(eps, limit, devices):
    assert "cupy" not in sys.modules
    assert importlib.util.find_spec("cupy") is not None
    n = (1 << 19) + 57
    cut = n // 2
    u = np.arange(n, dtype="i4")
    active = (u < cut) | (u % 7 != 2)
    # A dense first half plus a small return boundary and dangling nodes.
    col = np.where(
        u < cut,
        cut + (3 * u + 5) % (n - cut),
        np.where(u % 23 == 3, u % cut, cut + (u + 71) % (n - cut)),
    )[active].astype("i4")
    row = np.zeros(n + 1, dtype="i4")
    np.cumsum(active, out=row[1:])
    options = [("pr", dict(alpha=0.85, max_iter=limit, tol=eps / n))]
    with eg.gpu.use(devices=devices):
        run = eg.gpu.run_csr(row, col, options, rank_precision="auto")
        ref = eg.gpu.run_csr(row, col, options, rank_precision="fp64")
    step = run.steps[0]
    for result in (run, ref):
        assert result.steps[0].solver == "paired_device_csr"
        assert result.steps[0].devices == devices
    assert 0 < step.rank_delta_steps <= step.rank_sweeps - 2
    messages = int(cut + np.count_nonzero(active & (u >= cut) & (u % 23 == 3)))
    assert step.rank_saved_bytes == messages * 6 * step.rank_delta_steps
    if step.peer_payload_bytes is not None:
        assert step.staged_payload_bytes == step.rank_staged_bytes == 0
        assert step.peer_payload_bytes + step.rank_saved_bytes == (
            8 * messages * (step.rank_sweeps - 1)
        )
    else:
        # The first, dense side crosses the 2 MiB tile boundary. The
        # reverse packet is sparse. Neither side uploads the final tile.
        tail = 8 * (min(cut, 1 << 18) + min(messages - cut, 1 << 18))
        logical = 8 * messages * (step.rank_sweeps - 1) - step.rank_saved_bytes
        assert step.rank_sweeps < limit
        assert step.rank_staged_bytes == logical + tail
        assert step.staged_payload_bytes == 2 * logical + tail
    x = run.last("pr")
    assert x.min() >= 0 and abs(x.sum() - 1) < 1e-12
    y = (0.15 + 0.85 * x[~active].sum()) / n + 0.85 * np.bincount(
        col, weights=x[active], minlength=n
    )
    assert np.linalg.norm(y - x, 1) <= eps
    assert np.linalg.norm(ref.last("pr") - x, 1) <= 2 * eps / (1 - 0.85)


if __name__ == "__main__":
    from pathlib import Path

    _, eps, limit, library, extension, first, second = sys.argv
    assert Path(eg.__file__).samefile(library)
    native = _prepared_graph._native()
    assert Path(native.__file__).samefile(extension)
    devices = int(first), int(second)
    # The fresh interpreter can start on a different current CUDA ordinal.
    if native._compact_pair_bytes(*devices) < 512 << 20:
        sys.exit(77)
    _check_paired_feedback(float(eps), int(limit), devices)


def test_snapshot_headroom_has_the_same_boundary_as_execution(columns):
    from easygraph.gpu._upload import _fits_snapshot
    from easygraph.gpu._upload import _snapshot_floor

    g = _Upload(*columns, True)
    plan = [("bfs", {"source": 0})]
    wanted = _snapshot_floor(g, g._weight, plan)
    assert _fits_snapshot(g, g._weight, plan, wanted)
    assert not _fits_snapshot(g, g._weight, plan, wanted - 1)
    # Exercise both sides of the 1/8 reserve crossover without allocating GB.
    for gap in range(-17, 18):
        need = (7 * (256 << 20)) + gap
        # The simulated column reports the same element count but a wide payload.
        g._weight = SimpleNamespace(
            nbytes=need
            - g._row.nbytes
            - g._col.nbytes
            - 28 * len(g)
            - len(g._col) // 8
            - 1024
        )
        minimum = _snapshot_floor(g, g._weight, plan)
        for free in range(minimum - 2, minimum + 3):
            ok = free >= need + max(256 << 20, free // 8)
            assert _fits_snapshot(g, g._weight, plan, free) == ok


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("large", [True, False])
def test_owned_preview_prices_each_replica_without_upload(
    staged, columns, monkeypatch, named, large
):
    from easygraph.gpu._upload import _snapshot_floor

    log, _, native = staged
    boards = (_idle_board(0), _idle_board(1, 1), _idle_board(2))
    inv = eg.gpu.Inventory(boards, (), 3, "test", "fixture", True)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: inv)
    r, c, w = columns
    if large:
        r = np.pad(r, (0, (1 << 19) - 4), mode="edge")
    g = eg.gpu.from_csr(r, c, w)
    args = {"devices": (2, 0)} if named else {"count": 2}
    expected = (2, 0) if named else (0, 2)
    for name in ("bfs", "sssp"):
        weighted = name == "sssp"
        floor = _snapshot_floor(
            g, w if weighted else None, [(name, {"weighted": weighted})]
        )
        result = g.run(name, source=0, dry_run=True, **args)
        step = result.steps[0]
        assert step.devices == expected
        assert step.memory_per_device == floor
        assert "snapshot" in step.reason
    assert not log
    # Explicit memory limits prevent the private layout.
    capped = g.run("bfs", source=0, dry_run=True, cache_bytes=0, **args)
    assert "private snapshot" not in capped.steps[0].reason
    del native._CompactPair
    plain = g.run("bfs", source=0, dry_run=True, **args)
    assert "private snapshot" not in plain.steps[0].reason
    assert not log


@pytest.mark.parametrize("n", [(1 << 18) + 1, 1 << 19])
def test_owned_preview_prices_a_shared_input_for_every_step(staged, monkeypatch, n):
    from easygraph.gpu._upload import _snapshot_floor

    log, _, _ = staged
    inv = eg.gpu.Inventory((_idle_board(0),), (), 1, "test", "fixture", True)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: inv)
    r = np.ones(n + 1, dtype="i4")
    r[0] = 0
    g = eg.gpu.from_csr(r, np.array([1], "i4"), np.array([9], "u1"))
    jobs = [("bfs", {}), ("sssp", {"weighted": True})]
    need = _snapshot_floor(g, g._weight, jobs)
    plan = g.run(["bfs", "sssp"], source=0, devices=[0], dry_run=True)
    assert [step.memory_per_device for step in plan.steps] == [need, need]
    assert all("snapshot" in step.reason for step in plan.steps)
    assert not log


def test_owned_preview_follows_the_same_free_memory_boundary(
    staged, columns, monkeypatch
):
    from dataclasses import replace

    from easygraph.gpu._upload import _snapshot_floor

    log, _, native = staged
    r, c, w = columns
    g = eg.gpu.from_csr(r, c, w)
    need = _snapshot_floor(g, None, [("bfs", {"source": 0})])
    devices = [_idle_board(0), _idle_board(1)]
    seen = []

    def sample():
        seen.append(True)
        return eg.gpu.Inventory(tuple(devices), (), 2, "test", "fixture", True)

    def no_probe(*args):
        pytest.fail("planning must not invoke a device probe or allocate")

    monkeypatch.setattr(_cooperative, "mygpu", sample)
    native._compact_cooperative = native._compact_pair_bytes = no_probe
    for margin in (-1, 0, 1):
        devices[1] = replace(devices[1], free_bytes=need + margin)
        step = g.run("bfs", source=0, dry_run=True, devices=[1, 0]).steps[0]
        assert ("private snapshot" in step.reason) == (margin >= 0)
        if margin >= 0:
            assert step.memory_per_device == need
    assert len(seen) == 3 and not log
    monkeypatch.setitem(sys.modules, "cupy", object())
    step = g.run("bfs", source=0, dry_run=True, devices=[1, 0]).steps[0]
    assert "private snapshot" not in step.reason and not log


def test_paired_preview_reserves_a_replica_on_each_card(staged, columns, monkeypatch):
    log, _, _ = staged
    _sample_pair(monkeypatch, staged, [_idle_board(0), _idle_board(1)])
    r, c, w = columns
    plan = eg.gpu.run_csr(r, c, "wcc", weights=w, dry_run=True, count=2)
    assert plan.steps[0].memory_per_device > (256 << 20)
    assert "private snapshot" in plan.steps[0].reason
    fixed = eg.gpu.run_csr(r, c, "wcc", weights=w, dry_run=True, devices=(1, 0))
    assert fixed.steps[0].memory_per_device == plan.steps[0].memory_per_device
    assert fixed.steps[0].devices == (1, 0)
    assert not log


@pytest.mark.gpu
@pytest.mark.parametrize("incoming", [False, True])
@pytest.mark.parametrize("both", [False, True])
def test_weak_components_transfer_only_changed_roots(incoming, both):
    native = _prepared_graph._native()
    if not hasattr(getattr(native, "_CompactPair", None), "_component_exchange"):
        pytest.skip("requires paired CUDA forest exchange")
    devices = _cuda_pair(native)
    n = 1 << 16
    # Every group has a self-loop, two sampled edges and a middle edge.
    # The middle edge must merge a former root even in the group at zero.
    rows = np.zeros(n + 1, "i4")
    groups = np.arange(0, n if both else n // 2, 4)
    rows[groups + 1] = 4
    np.cumsum(rows, out=rows)
    col = np.arange(len(groups) * 4, dtype="i4")
    expected = np.arange(n, dtype="i4")
    expected[: len(col)] &= -4
    reader = native._CompactPair(*devices, rows, col, None, incoming, True)
    labels, _, sent = reader._component_exchange()
    # 2 * sizeof(int2) per moved root from the smaller list. The group
    # on each side of the split lies entirely in that half, even with CSC.
    assert sent == (16 * (n // 8) if both else 0)
    np.testing.assert_array_equal(labels, expected)
    labels.fill(-1)
    reader.query("bfs")
    again, _, traffic = reader._component_exchange()
    assert sent == traffic
    assert np.all(labels == -1)
    np.testing.assert_array_equal(again, expected)


@pytest.mark.parametrize("amount", [0, 16])
def test_paired_wcc_publishes_both_transfer_legs(columns, staged, monkeypatch, amount):
    log, _, native = staged

    def exchange(self):
        log.append("exchange")
        return np.array([0, 0, 0, 3], "i4"), 0, amount

    monkeypatch.setattr(
        native._CompactPair, "_component_exchange", exchange, raising=False
    )
    r, c, w = columns
    with eg.gpu.use(devices=[1, 0]):
        result = eg.gpu.run_csr(r, c, "wcc", weights=w, cycles=2)
    assert len(result.steps) == 2
    for step in result.steps:
        assert step.solver == "paired_device_csr" and step.devices == (1, 0)
        assert step.staged_payload_bytes == amount
        assert step.peer_payload_bytes is None
        assert step.rank_sweeps is None
        np.testing.assert_array_equal(step.value, [0, 0, 0, 3])
    assert log == [("free", 1, 0), ("upload", 1, 0, True, None), "exchange", "exchange"]
    size = 2 * (r.nbytes + c.nbytes)
    assert [s.new_input_bytes for s in result.steps] == [size, 0]
    assert [s.reused_input_bytes for s in result.steps] == [0, size]


def _check_partitioned_bfs(devices, host, peer):
    graph = eg.gpu.from_csr([0, 1, 2, 3, 3], [1, 2, 3], directed=True)
    run = graph.run("bfs", source=0, devices=devices, backend="native")
    (step,) = run.steps
    np.testing.assert_array_equal(step.value, [0, 1, 2, 3])
    assert step.backend == "native" and step.placement == "partitioned"
    assert step.devices == devices and step.solver == "bfs"
    assert (step.staged_payload_bytes, step.peer_payload_bytes) == (host, peer)
    last = eg.gpu.last_execution()
    assert last["backend"] == "native" and last["placement"] == "partitioned"
    assert last["operation"] == "bfs" and last["devices"] == devices
    for report in (last, run.cache):
        assert report.get("staged_payload_bytes") == host
        assert report.get("peer_payload_bytes") == peer


@pytest.mark.parametrize(
    "devices,route,host,peer",
    [
        ((0, 2), "host_staging", 16, None),
        ((0, 2), "peer_to_peer", None, 8),
        ((0,), "host_staging", None, None),
    ],
)
def test_partitioned_bfs_excludes_control_bytes(
    monkeypatch, devices, route, host, peer
):
    from easygraph.gpu import _native_run

    def prepare(graph, **options):
        assert options["devices"] == devices
        return graph.nodes, None

    def query(name, method, args):
        assert method == "bfs" and args == {"source": 0}
        # Even a reported route cannot imply inter-device traffic on one GPU.
        payload = 16 if route == "host_staging" else 8
        metrics = dict(
            communication_backend=route,
            payload_transfer_bytes=payload,
            control_transfer_bytes=4,
            physical_transfer_bytes=payload + 4,
            resource_management=dict(
                new_input_bytes=0,
                reused_input_bytes=0,
                actions=(),
                after_retention={"managed_resident_bytes": 0},
            ),
        )
        return SimpleNamespace(values=np.arange(4, dtype="f8"), backend_metrics=metrics)

    def session(inputs, **options):
        assert options["devices"] == devices
        rows = [dict(device_id=d, managed_resident_bytes=0) for d in devices]
        inventory = dict(managed_resident_bytes=0, per_device=rows)
        return nullcontext(SimpleNamespace(query=query, inventory=lambda: inventory))

    monkeypatch.setattr(_native_run, "_prepare_projections", prepare)
    monkeypatch.setattr(eg.gpu.Session, "native", session)
    _check_partitioned_bfs(devices, host, peer)


@pytest.mark.gpu
def test_partitioned_bfs_stages_only_frontier_payload():
    native = _prepared_graph._native()
    if (
        not hasattr(native, "cpp_egmgpu_partitioned_bfs")
        or getattr(native, "_eggpu_result_abi", None) != 1
    ):
        pytest.skip("requires a native CUDA build with owned BFS results")
    inventory = eg.gpu.info()
    ids = {d.id for d in inventory.devices if d.capability >= (6, 0)}
    for link in inventory.links:
        if link.peer is False and link.source in ids and link.target in ids:
            # Two active levels on the sending partition, one 4-byte bitmap
            # per level, each copied to the host and then to the other GPU.
            _check_partitioned_bfs((link.source, link.target), 16, None)
            return
    pytest.skip("requires two compatible CUDA devices without bidirectional P2P")


@pytest.mark.gpu
def test_full_forest_message_includes_a_disconnected_vertex():
    native = _prepared_graph._native()
    if not hasattr(getattr(native, "_CompactPair", None), "_component_exchange"):
        pytest.skip("requires paired CUDA forest exchange")
    devices = _cuda_pair(native)[::-1]
    n = (1 << 16) + 39
    # Each shard has one long row with all destinations except vertex 2.
    # A dense transfer must not turn the missing vertex into part of tree 0.
    live = np.delete(np.arange(n, dtype="i4"), 2)
    ptr = np.zeros(n + 1, dtype="i4")
    ptr[1 : 1 + n // 2] = n - 1
    ptr[1 + n // 2 :] = 2 * (n - 1)
    pair = native._CompactPair(*devices, ptr, np.tile(live, 2), None, False, True)
    result, _, staged = pair._component_exchange()
    del pair
    assert staged == 8 * n
    assert result[2] == 2 and np.count_nonzero(result) == 1


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1, 6])
def test_paired_rank_after_components_and_paths(width):
    native = _prepared_graph._native()
    if not hasattr(getattr(native, "_CompactPair", None), "_component_exchange"):
        pytest.skip("requires paired CUDA forest and rank exchange")
    devices = _cuda_pair(native)
    n = (1 << 16) + 31
    u = np.arange(n, dtype="i4")
    # The initial ring ensures full reachability. Use exact incoming
    # degrees across both sides of the split and partial tile boundaries.
    src = [np.tile(u, width)]
    dst = [np.concatenate([(u + i + 1) % n for i in range(width)])]
    for v, degree in (
        (0, 2047),
        (11, 2048),
        (n // 2 - 1, 2049),
        (n // 2, 4095),
        (n // 2 + 1, 4096),
        (n - 1, 4097),
    ):
        src.append((u[: degree - width] + v) % n)
        dst.append(np.full(degree - width, v, dtype="i4"))
    src, dst = map(np.concatenate, (src, dst))
    order = np.lexsort((dst, src))
    src, dst = src[order], dst[order]
    ptr = np.zeros(n + 1, dtype="i4")
    np.cumsum(np.bincount(src, minlength=n), out=ptr[1:])
    costs = np.ones(len(dst), "u1")
    pair = native._CompactPair(*devices, ptr, dst, costs, True, True)
    expected = np.full(n, 1.0 / n)
    degrees = np.diff(ptr)
    for _ in range(5):
        expected = 0.15 / n + 0.85 * np.bincount(
            dst, weights=(expected / degrees)[src], minlength=n
        )
    del ptr, dst, costs
    first, steps, sent = pair._rank_exchange(0.85, 0.0, 5)
    assert steps == 5 and sent == 4 * n * 16
    labels, _, payload = pair._component_exchange()
    assert payload == 0
    hops, _ = pair.query("bfs", source=0)
    paths, _ = pair.query("sssp", source=0, weighted=True)
    final, _, again = pair._rank_exchange(0.85, 0.0, 5)
    del pair
    assert again == sent
    assert not np.shares_memory(first, final)
    assert not labels.any() and hops.min() == 0
    np.testing.assert_array_equal(paths, hops)
    np.testing.assert_allclose(first, expected, rtol=1.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(final, expected, rtol=1.0e-12, atol=1.0e-14)


@pytest.mark.parametrize("direct", [True, False])
def test_paired_exchange_reports_one_route_without_changing_request_precision(
    staged, columns, direct
):
    log, _, native = staged
    row, col, w = columns

    class Pair:
        _device_allocation = (None, 8192)

        def __init__(self, first, second, r, c, weight, reverse, directed, *, exchange):
            assert (first, second) == (1, 0) and directed
            log.append(
                ("exchange", exchange, None if weight is None else tuple(weight))
            )
            self.mapped = exchange and direct

        @property
        def _linked(self):
            return self.mapped

        def query(self, op, *, feedback=False, transport=False, **kwargs):
            if op == "bfs":
                assert not transport
                return np.array([0, 1, 1, -1], "i4"), 0
            assert transport and self._linked
            if op == "wcc":
                assert not feedback
                return np.array([0, 0, 0, 3], "i4"), 0, 0, 0, 0, 0, 0
            assert op == "pr"
            return np.full(4, 0.25), 4, 0, 72 if feedback else 96, 1, 0, 24

        def _component_exchange(self):
            assert not self._linked
            return np.array([0, 0, 0, 3], "i4"), 0, 0

        def _rank_feedback(self, **kw):
            assert not self._linked
            return np.full(4, 0.25), 4, 144, 1, 72, 24

        def _rank_exchange(self, **kw):
            assert not self._linked
            return np.full(4, 0.25), 4, 192

    native._CompactPair = Pair
    with eg.gpu.use(devices=[1, 0]):
        a = eg.gpu.run_csr(row, col, ["pr", "wcc", "bfs"], weights=w, source=0)
        b = eg.gpu.run_csr(row, col, "pr", weights=w, rank_precision="fp64").steps[0]
        last = eg.gpu.run_csr(row, col, "bfs", source=0).steps[0]

    pr, wcc, bfs = a.steps
    for step in (pr, wcc, bfs, b, last):
        assert step.devices == (1, 0) and step.solver == "paired_device_csr"
    assert (pr.rank_delta_steps, pr.rank_saved_bytes) == (1, 24)
    assert pr.rank_staged_bytes == (0 if direct else 72)
    assert b.rank_delta_steps is None and b.rank_staged_bytes is None
    assert (pr.staged_payload_bytes, pr.peer_payload_bytes) == (
        (0, 72) if direct else (144, None)
    )
    assert (b.staged_payload_bytes, b.peer_payload_bytes) == (
        (0, 96) if direct else (192, None)
    )
    assert wcc.staged_payload_bytes == 0
    assert wcc.peer_payload_bytes == (0 if direct else None)
    assert bfs.peer_payload_bytes is None and bfs.staged_payload_bytes is None
    np.testing.assert_array_equal(pr.value, np.full(4, 0.25))
    np.testing.assert_array_equal(b.value, pr.value)
    np.testing.assert_array_equal(wcc.value, [0, 0, 0, 3])
    np.testing.assert_array_equal(bfs.value, [0, 1, 1, -1])
    np.testing.assert_array_equal(last.value, bfs.value)
    assert [x[1:] for x in log if x[0] == "exchange"] == [
        (True, None),
        (True, None),
        (False, None),
    ]
    size = 2 * (row.nbytes + col.nbytes)
    assert [s.new_input_bytes for s in a.steps] == [size, 0, 0]
    assert [s.reused_input_bytes for s in a.steps] == [0, size, size]


@pytest.mark.parametrize("case", ["tree", "bridge", "separate", "no_probe"])
def test_transient_component_certificate(staged, monkeypatch, case):
    from easygraph.gpu import _compact_workflow

    # A small graph is sufficient to exercise the same one-shot contract.
    monkeypatch.setattr(_compact_workflow, "snapshot_storage", lambda *_: (True, True))
    log, _, native = staged
    native._compact_free_bytes = lambda d: 1 << 30
    n = 2048
    row = np.arange(n + 1, dtype="i4") * 32
    nodes = np.arange(n, dtype="i4")
    matrix = nodes[:, None] % 64 + np.arange(32, dtype="i4") * 64
    if case == "bridge":
        # The third edge connects every otherwise separate group.
        matrix[:, 2] = 128
    if case == "tree":
        matrix[:, 0] = 0
    col = matrix.reshape(-1)
    labels = nodes % 64 if case in ("separate", "no_probe") else np.zeros(n, "i4")
    g = eg.gpu.from_csr(row, col)

    class Layout:
        _device_allocation = (8240, 16 << 20)

        def __init__(self, device, offsets, targets, costs, incoming, directed):
            assert device == 0 and not incoming and directed and costs is None
            log.append("full")

        def query(self, op, **kw):
            assert op == "wcc"
            return labels.copy(), 0

    def certify(device, pairs):
        assert device == 0
        np.testing.assert_array_equal(pairs, matrix[:, :2].ravel())
        log.append("sample")
        return case == "tree"

    native._compact_snapshot = Layout
    native._graph_first_neighbors = lambda r, c: c.reshape(n, 32)[:, :2].copy().ravel()
    if case != "no_probe":
        native._compact_connected = certify
    public = g.run("wcc", devices=[0])
    step = public.steps[0]
    np.testing.assert_array_equal(step.value, labels)
    assert step.devices == (0,) and not public.cache["bytes"]
    full = row.nbytes + col.nbytes
    sample = 8 * n
    if case == "tree":
        assert log == ["sample"] and step.solver == "sampled_spanning_tree"
        assert public.cache["transient_csr_bytes"] == 12 * n + 4
        assert step.new_input_bytes == sample
    else:
        assert log == (["full"] if case == "no_probe" else ["sample", "full"])
        assert step.solver == "verified_device_csr"
        assert public.cache["transient_csr_bytes"] == 16 << 20
        assert step.new_input_bytes == full + (0 if case == "no_probe" else sample)
    assert public.cache["new_input_bytes"] == step.new_input_bytes
    assert not public.cache["reused_input_bytes"]
    # A borrowed input has not passed full validation. Even an apparent
    # spanning sample cannot bypass the original snapshot verification.
    log.clear()
    borrowed = eg.gpu.run_csr(row, col, "wcc", devices=[0])
    assert log == ["full"] and borrowed.steps[0].solver == "verified_device_csr"
    assert borrowed.cache["new_input_bytes"] == full
    np.testing.assert_array_equal(borrowed.steps[0].value, labels)


@pytest.mark.parametrize(
    "signal, reason",
    [
        ({"compute_processes": 1}, "compute process"),
        ({"utilization": 6}, "activity"),
        ({"memory_utilization": 6}, "activity"),
        ({"free_bytes": 2 << 30}, "95%"),
    ],
)
def test_busy_automatic_request_returns_valid_cpu_data_without_importing_cupy(
    staged, columns, monkeypatch, signal, reason
):
    from dataclasses import replace

    from easygraph.gpu import _discovery

    card = replace(_idle_board(0), **signal)
    observed = replace(_sample_pair(monkeypatch, staged, [card]), telemetry="NVML")
    monkeypatch.setattr(_cooperative, "mygpu", lambda: observed)

    def forbidden():
        raise AssertionError("A busy snapshot cannot select the first CUDA device")

    monkeypatch.setattr(_discovery, "load_backend", forbidden)
    row, col, weight = columns
    step = eg.gpu.run_csr(row, col, "bfs", source=0, weights=weight).steps[0]
    np.testing.assert_equal(step.value, np.array([0, 1, 1, -1], dtype="i4"))
    assert step.devices == () and step.backend == "default"
    assert reason in step.reason and not staged[0]


def test_busy_reading_cannot_disable_later_gpu_work(staged, columns, monkeypatch):
    from dataclasses import replace
    from time import perf_counter

    cards = [_idle_board(0, 1), _idle_board(1, 1)]
    blocked = replace(_sample_pair(monkeypatch, staged, cards), telemetry="NVML")
    graph = eg.gpu.from_csr(*columns)
    calls = []

    class Available:
        _device_allocation = (8192, 1 << 20)

        def __init__(self, device, *args):
            calls.append(device)

        def query(self, op, **kw):
            assert op == "bfs" and kw["source"] == 0
            return np.array([0, 1, 1, -1], dtype="i4"), 0

    monkeypatch.setattr(staged[2], "_CompactWorkflow", Available)
    with eg.gpu.use():
        config = _cooperative.current()
        config.inventory, config.updated = blocked, perf_counter()
        with monkeypatch.context() as patch:
            patch.setattr(_cooperative, "mygpu", lambda: blocked)
            step = graph.run("bfs", source=0).steps[0]
        assert not calls and config.devices is None
        assert "compute process" in step.reason
        # A prior job can leave NVML busy for one sample. A new call
        # rechecks the device after that window without sleeping or
        # treating an old timestamp as permission to start work.
        available = replace(blocked, devices=(cards[0], _idle_board(1)))
        readings = iter((blocked, available))
        monkeypatch.setattr(_cooperative, "mygpu", lambda: next(readings))
        config.updated = perf_counter() - 0.25
        again = graph.run("bfs", source=0).steps[0]
        assert again.devices == () and not calls and config.devices is None
        config.updated = perf_counter() - 0.25
        fresh = graph.run("bfs", source=0).steps[0]
        assert config.inventory is available
        assert fresh.backend == "cooperative" and fresh.devices == (1,)
        assert calls == [1]
        np.testing.assert_equal(fresh.value, step.value)


@pytest.mark.parametrize(
    "case",
    ["explicit", "count", "snapshot", "stale", "own", "partial", "missing", "other"],
)
def test_busy_shortcut_never_replaces_a_required_runtime_probe(
    staged, columns, monkeypatch, case
):
    from dataclasses import replace
    from time import perf_counter

    graph = eg.gpu.from_csr(*columns)
    board = _idle_board(0, 1)
    if case == "own":
        board = replace(board, context_active=True)
    if case == "missing":
        board = replace(board, compute_processes=None)
    cards = (board, _idle_board(1)) if case == "partial" else (board,)
    status = eg.gpu.Inventory(
        cards, (), len(cards), "nvidia-smi" if case == "other" else "NVML", "test", True
    )
    with eg.gpu.use(
        devices=[0] if case == "explicit" else None,
        count=1 if case == "count" else None,
    ):
        config = _cooperative.current()
        config.inventory = status
        config.updated = perf_counter() - (5 if case == "stale" else 0)
        if case == "snapshot":
            config.pool = (0,)

        class Probed(Exception):
            pass

        def runtime():
            raise Probed

        monkeypatch.setattr(config, "probe", runtime)
        token = _cooperative._array_output.set(True)
        try:
            with pytest.raises(Probed):
                _cooperative.dispatch(
                    "bfs", lambda args, kw: (graph, {"source": 0}), (graph,), {}
                )
        finally:
            _cooperative._array_output.reset(token)
