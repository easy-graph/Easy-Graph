"""Unit distances can reuse hops without aliasing output or hiding work."""

import sys

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from easygraph import gpu
from easygraph.gpu import _cooperative as engine
from easygraph.gpu import _native_run
from easygraph.gpu import _prepared_graph
from easygraph.gpu import _sequence
from easygraph.gpu import _unit_paths
from easygraph.gpu.session import Session


def sample(costs=None):
    return gpu.from_csr([0, 2, 3, 4, 4, 4], [1, 2, 2, 3], costs)


@pytest.mark.parametrize("output", ["array", "python"])
@pytest.mark.parametrize("dtype", [None, "u1", "f8"])
def test_one_physical_traversal_per_pair(monkeypatch, output, dtype):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = sample(None if dtype is None else np.ones(4, dtype=dtype))
    seq = ["bfs", "sssp", "bfs", "dijkstra", "bfs", "bellman_ford"]
    reference = g.run(seq, source=0, output=output, fuse=False)
    assert "shared_traversals" not in reference.cache
    calls = []
    cpu = type(g)._cpu

    def count(graph, op, params, dense):
        calls.append(op)
        return cpu(graph, op, params, dense)

    monkeypatch.setattr(type(g), "_cpu", count)
    result = g.run(seq, cycles=2, source=0, output=output)
    assert calls == ["bfs"] * 6
    assert result.cache["shared_traversals"] == 6
    assert [(s.operation, s.cycle) for s in result.steps] == [
        (op, cycle) for cycle in range(2) for op in seq
    ]
    for step, normal in zip(result.steps, reference.steps * 2):
        assert step.shared_with == (None if step.operation == "bfs" else "bfs")
        if output == "array":
            assert step.value.dtype == normal.value.dtype
            np.testing.assert_array_equal(step.value, normal.value)
        else:
            assert step.value == normal.value
    hops = result.last("bfs")
    costs = result.last("bellman_ford")[0]
    hops[0] = 11
    assert costs[0] == 0 and type(costs[0]) is (
        float if output == "python" else np.float64
    )
    if output == "array":
        assert not np.shares_memory(hops, costs)
        assert hops[4] == -1 and np.isposinf(costs[4])
    else:
        assert 4 not in hops and 4 not in costs


def test_commit_changes_eligibility_per_cycle(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = sample(np.ones(4, "u1"))
    changes = [[], [(0, 1, 0)], [(0, 1, 0.25)], [(0, 1, 5), (0, 1, 1)]]
    result = g.run("q3", source=0, output="array", updates=changes)
    paths = [s for s in result.steps if s.operation == "sssp"]
    assert [s.shared_with for s in paths] == ["bfs", None, None, "bfs"]
    assert [s.value[0, 1] for s in paths] == [1, 0, 0.25, 1]
    assert result.cache["shared_traversals"] == 2


def test_callback_can_edit_hops_or_change_edge_costs(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = sample()
    visits = []

    def consume(step):
        if step.operation == "bfs":
            step.value[:] = -1
            if step.cycle == 1:
                g.update_weights([(0, 1, 0)])
        else:
            visits.append((step.shared_with, step.value[0, 1]))

    run = g.run(
        ["bfs", "sssp"],
        source=0,
        cycles=2,
        on_step=consume,
        keep="none",
        output="array",
    )
    assert all(s.value is None for s in run.steps)
    assert visits == [("bfs", 1), (None, 0)]


def test_boundaries_do_not_substitute_requests(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = sample()
    for seq in (
        ["bfs", ("sssp", {"sources": [1]})],
        ["bfs", ("sssp", {"sources": [0, 1]})],
        ["bfs", ("dijkstra", {"source": 2})],
        ["bfs", "wcc", "sssp"],
        ["sssp", "bfs"],
        ["bfs", ("sssp", {"target": None})],
    ):
        assert "shared_traversals" not in g.run(seq, source=0).cache
    pair = gpu.run((g, sample()), [(0, "bfs"), (1, "sssp")], source=0)
    assert "shared_traversals" not in pair.cache
    g.update_weights([(0, 1, 0)])
    seq = ["bfs", ("sssp", {"weight": None, "sources": [0, 0]})]
    assert g.run(seq, source=0).last("sssp")[0][1] == 1
    assert g.run(["bfs", "sssp"], source=0).last("sssp")[0][1] == 0


def test_streamed_unit_paths_from_file(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    edges = tmp_path / "list.csv"
    edges.write_text("0,1\n1,2\n")
    seen = []
    run = gpu.from_edgelist(edges).run(
        ["bfs", "sssp"], source=0, output="array", on_step=seen.append, keep="none"
    )
    assert [(s.operation, s.shared_with) for s in seen] == [
        ("bfs", None),
        ("sssp", "bfs"),
    ]
    np.testing.assert_array_equal(seen[1].value, [[0, 1, 2]])
    assert [s.value for s in run.steps] == [None, None]


def test_hidden_devices_run_both_steps_on_cpu(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(engine, "mygpu", lambda: pytest.fail("unexpected device probe"))
    g = gpu.from_csr([0, 1, 1], [1])
    run = g.run(["bfs", "sssp"], source=0, output="array")
    assert [(s.operation, s.backend, s.devices) for s in run.steps] == [
        ("bfs", "default", ()),
        ("sssp", "default", ()),
    ]
    np.testing.assert_array_equal(run.last("bfs"), [0, 1])
    np.testing.assert_array_equal(run.last("sssp"), [[0, 1]])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("backend", ["auto", "native"])
def test_plan_keeps_logical_arrays_but_quotes_one_bfs(backend, monkeypatch):
    device = SimpleNamespace(id=1, supported=True, free_bytes=1 << 30)
    monkeypatch.setattr(engine, "mygpu", lambda: SimpleNamespace(devices=[device]))
    g = sample()
    options = {
        "source": 0,
        "backend": backend,
        "devices": (1,),
        "output": "array",
        "dry_run": True,
    }
    plan = g.run(["bfs", "sssp"], cycles=2, **options)
    assert plan.retained_array_bytes == 120 and "BFS" in plan.steps[1].reason
    assert plan.steps[0].memory_per_device == plan.steps[1].memory_per_device
    assert "share" not in g.run(["bfs", "sssp"], fuse=False, **options).steps[1].reason
    g.update_weights([(0, 1, 0.25)])
    assert "share" not in g.run(["bfs", "sssp"], **options).steps[1].reason


def test_compiled_layout_omits_unit_weights(monkeypatch):
    calls = []

    class Layout:
        def __init__(self, device, row, col, weight, reverse):
            assert device == 1 and weight is None
            self._device_allocation = (8192, 1024)

        def query(self, name, **kw):
            calls.append((name, kw))
            return np.array([0, 1, 1, 2, -1], "i4"), 0

    device = SimpleNamespace(id=1, supported=True, free_bytes=1 << 30)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(engine, "mygpu", lambda: SimpleNamespace(devices=[device]))
    native = SimpleNamespace(
        _CompactWorkflow=Layout, _compact_cooperative=lambda d: d == 1
    )
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    g = sample(np.ones(4, "u1"))
    result = g.run(["bfs", "sssp"], source=0, output="array", devices=(1,))
    assert calls == [("bfs", {"source": 0})]
    double = g.run(
        ["bfs", "sssp", ("bfs", {"source": 1}), ("sssp", {"sources": [1]})],
        source=0,
        devices=(1,),
    )
    assert calls[1:] == [("bfs", {"source": 0}), ("bfs", {"source": 1})]
    assert double.cache["shared_traversals"] == 2
    assert result.steps[1].devices == (1,) and result.steps[1].shared_with == "bfs"
    np.testing.assert_array_equal(result.last("sssp"), [[0, 1, 1, 2, np.inf]])


@pytest.mark.parametrize("output", ["array", "python"])
def test_native_owned_results_and_physical_lookahead(monkeypatch, output):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    calls = []
    base = SimpleNamespace(nodes=range(5), index=int)
    pool = {0: base}
    routes = {0: {"bfs": "g"}}
    monkeypatch.setattr(_native_run, "_prepare", lambda *a: ({"g": base}, pool, routes))
    session = SimpleNamespace(
        inventory=lambda: {"managed_resident_bytes": 21, "per_device": []}
    )
    monkeypatch.setattr(Session, "native", lambda *a, **kw: nullcontext(session))

    def query(s, handle, method, args, future, *, version=None):
        assert version is None
        assert s is session and handle == "g" and method == "bfs"
        assert args == {"source": 0}
        future = list(future)
        calls.append(future)
        managed = {
            "after_retention": {"managed_resident_bytes": 21},
            "actions": [],
            "history_stats": {"declared_lookahead": len(future)},
            "new_input_bytes": 21,
            "reused_input_bytes": 4,
        }
        metrics = {
            "resource_management": managed,
            "communication_backend": "host_staging",
            "payload_transfer_bytes": 15,
        }
        return SimpleNamespace(
            values=np.array([0.0, 1.0, 1.0, 2.0, np.inf]), backend_metrics=metrics
        )

    monkeypatch.setattr(_sequence, "planned_query", query)

    def edit(step):
        if step.operation == "bfs":
            step.value[1] = 42

    run = sample().run(
        ["bfs", "sssp"],
        source=0,
        cycles=2,
        devices=(1, 0),
        output=output,
        retention="planned",
        backend="native",
        on_step=edit,
    )
    assert calls == [[("g", "bfs")], []]
    assert run.last("sssp")[0][1] == 1
    assert run.cache["shared_traversals"] == 2 and run.cache["new_input_bytes"] == 42
    assert (
        run.cache["staged_payload_bytes"] == 30 and run.cache["reused_input_bytes"] == 8
    )
    assert (
        run.steps[-1].staged_payload_bytes is None
        and run.steps[-1].new_input_bytes == 0
    )
    assert [(s.operation, s.shared_with) for s in run.steps] == [
        ("bfs", None),
        ("sssp", "bfs"),
    ] * 2
    independent = sample().run(
        ["bfs", "sssp"],
        source=0,
        cycles=2,
        devices=(1, 0),
        output=output,
        retention="planned",
        backend="native",
        fuse=False,
    )
    assert [len(future) for future in calls] == [1, 0, 3, 2, 1, 0]
    assert [s.operation for s in independent.steps] == ["bfs", "sssp"] * 2
    assert all(s.solver == "bfs" and s.shared_with is None for s in independent.steps)
    assert all(s.devices == (1, 0) for s in run.steps + independent.steps)
    assert independent.last("sssp")[0][1] == 1
    assert independent.cache["staged_payload_bytes"] == 60


def test_conversion_preserves_large_distances_unaligned_and_legacy(monkeypatch):
    x = np.ndarray((5,), dtype="i4", buffer=bytearray(21), offset=1)
    x[:] = [-1, 0, 1, (1 << 24) + 1, (1 << 31) - 1]
    expected = [np.inf, 0, 1, 16777217, 2147483647]
    for native in (True, False):
        if not native:
            monkeypatch.delitem(sys.modules, "cpp_easygraph", raising=False)
        for view, ref in ((x, expected), (x[::-1], expected[::-1])):
            out = _unit_paths._costs(view)
            assert out.dtype == np.float64 and not np.shares_memory(out, x)
            np.testing.assert_array_equal(out, ref)


@pytest.mark.parametrize("keep", ["all", "last", "none"])
@pytest.mark.parametrize("mode", ["array", "cupy"])
def test_overlapping_paths_have_one_completion_per_physical_row(
    monkeypatch, keep, mode
):
    """Simulate two event queues. No GPU is needed to check lifetimes and order."""
    from easygraph.gpu import _path_window
    from easygraph.gpu import _pipeline
    from easygraph.gpu import _workflow_layout as layout

    now_ms = 0
    for module in (_path_window, _pipeline, _unit_paths):
        monkeypatch.setattr(module, "perf_counter", lambda: now_ms / 1000)
    current = SimpleNamespace(id=None)

    class Row(np.ndarray):
        def __array_finalize__(self, parent):
            self.device_id = getattr(parent, "device_id", current.id)

        @property
        def device(self):
            return SimpleNamespace(id=self.device_id)

    waits = []

    class Event:
        def __init__(self, **kw):
            self.ready = False

        def record(self, stream):
            self.ready = True
            self.start = now_ms

        def synchronize(self):
            nonlocal now_ms
            assert self.ready
            self.ready = False
            now_ms += 7
            self.stop = now_ms
            waits.append(self)

    host_costs = _unit_paths._costs

    def finish_conversion():
        nonlocal now_ms
        now_ms += 2

    def convert_host(hops):
        costs = host_costs(hops)
        finish_conversion()
        return costs

    def convert(mask, high, values):
        assert current.id == values.device.id
        return np.where(mask, high, values).view(Row)

    cp = SimpleNamespace(
        ndarray=Row,
        where=convert,
        float64=np.float64,
        inf=np.inf,
        cuda=SimpleNamespace(
            Device=lambda i: patch.object(current, "id", i),
            Event=Event,
            get_current_stream=lambda: SimpleNamespace(synchronize=finish_conversion),
        ),
    )
    graphs = [sample() for _ in range(3)]
    handles = []
    monkeypatch.setattr(_unit_paths, "_costs", convert_host)
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(engine.Configuration, "probe", lambda self: (0, 1))
    monkeypatch.setattr(layout, "can_overlap", lambda *args: True)
    monkeypatch.setattr(layout, "layout", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(layout, "compression", lambda *a, **kw: ())

    def issue(op, bind, args, kw):
        g = args[0]
        device = graphs.index(g) % 2
        w = engine._path_window.get()
        assert op == "bfs" and w.claim(g, op)
        w.before(g, (device,))
        values = np.array([0, 1, 1, 2, 2**32 - 1], "u4")
        if mode == "cupy":
            with cp.cuda.Device(device):
                values = values.view(Row)
        request = w.submit((object(),), (device, object(), values))
        handles.append((request, request.done))
        engine._last.set(
            {
                "operation": op,
                "backend": "cooperative",
                "devices": (device,),
                "generation": 0,
            }
        )
        return request

    monkeypatch.setattr(engine, "dispatch", issue)
    seen = []

    def accept(step):
        if mode == "cupy":
            assert step.value.device.id == step.devices[0]
        seen.append(
            (
                step.operation,
                step.cycle,
                step.graph_index,
                step.devices,
                step.elapsed_ms,
            )
        )
        if step.operation == "bfs":
            step.value[1] = 77
        else:
            np.testing.assert_array_equal(step.value, [[0, 1, 1, 2, np.inf]])
            assert step.value.dtype == np.float64
            assert step.shared_with == "bfs"

    r = gpu.run(graphs, "w3", source=0, output=mode, on_step=accept, keep=keep)
    assert [row[:4] for row in seen] == [
        (op, cycle, i, (i % 2,))
        for cycle in range(2)
        for i in (0, 1, 2, 0, 1, 2)
        for op in ("bfs", "sssp")
    ]
    assert r.cache["pipelined_steps"] == 24 and r.cache["peak_pending"] == 2
    assert (
        r.cache["pipelined_traversals"]
        == r.cache["shared_traversals"]
        == len(waits)
        == 12
    )
    assert len(handles) == 12
    # Another device can finish first. Use each submission's own event times.
    for (handle, event), bfs, sssp in zip(handles, r.steps[::2], r.steps[1::2]):
        assert handle._row is handle._views is handle.follower is None
        assert bfs.elapsed_ms == pytest.approx(event.stop - event.start)
        assert sssp.elapsed_ms == pytest.approx(2)
    assert (
        sum(x.value is not None for x in r.steps)
        == {"all": 24, "last": 1, "none": 0}[keep]
    )
    assert seen == [
        (s.operation, s.cycle, s.graph_index, s.devices, s.elapsed_ms) for s in r.steps
    ]
    for step in r.steps:
        assert step.output_path == ("device" if mode == "cupy" else None)


def _device_order(inventory, width):
    from easygraph.gpu._planner import _eligible

    _, rows = _eligible(inventory)
    rows.sort(key=lambda row: row[0].idle is not True)
    return tuple(d.id for d, _, free, _ in rows if free)[:width][::-1]


def test_pinned_paths_use_supported_logical_ids(monkeypatch):
    cards = tuple(
        gpu.Device(
            i,
            "GPU",
            str(i),
            "",
            capability,
            40,
            8 << 30,
            supported=i != 0,
            free_bytes=8 << 30,
            utilization=0,
            compute_processes=0,
        )
        for i, capability in enumerate(((5, 0), (8, 0), (8, 0)))
    )
    inv = gpu.Inventory(cards, (), 3, "test", "test", True)
    monkeypatch.setattr(engine, "mygpu", lambda: inv)
    graph = sample()
    for width, expected in ((1, (1,)), (2, (2, 1))):
        devices = _device_order(inv, width)
        assert devices == expected
        plan = graph.run(
            ["bfs", "sssp"], source=0, output="cupy", devices=devices, dry_run=True
        )
        assert [s.devices for s in plan.steps] == [expected, expected]
    with pytest.raises(ValueError, match="compatible visible"):
        graph.run("bfs", source=0, devices=(0,), dry_run=True)
    with gpu.use(devices=_device_order(inv, 1)):
        plan = gpu.run_csr(
            np.array([0, 1, 2], "i4"),
            np.array([1, 0], "i4"),
            "bfs",
            source=0,
            directed=False,
            dry_run=True,
        )
        assert [s.devices for s in plan.steps] == [(1,)]


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1, 2])
def test_real_device_costs_stay_local_and_owned(width):
    cp = pytest.importorskip("cupy")
    devices = _device_order(gpu.info(), width)
    if len(devices) < width:
        pytest.skip("Not enough available CUDA devices")
    g = sample(np.ones(4, "u1"))
    previous = cp.cuda.runtime.getDevice()
    with cp.cuda.Device(devices[0]), cp.cuda.Stream(non_blocking=True):
        r = g.run(
            ["bfs", "sssp"], source=0, output="cupy", devices=devices, cache_bytes=0
        )
        assert r.cache["shared_traversals"] == 1
        assert [(s.backend, s.devices) for s in r.steps] == [
            ("cooperative", devices)
        ] * 2
        hops, costs = r.last("bfs"), r.last("sssp")
        assert costs.device.id == hops.device.id == devices[0]
        assert costs.dtype == cp.float64 and hops.dtype == cp.int32
        assert costs.data.ptr != hops.data.ptr
        hops.fill(0)
        np.testing.assert_array_equal(costs.get(), [[0, 1, 1, 2, np.inf]])
    assert cp.cuda.runtime.getDevice() == previous

    ring = gpu.from_csr([0, 1, 2, 3, 4], [1, 2, 3, 0], np.ones(4, "f8"))
    run = ring.run(["bfs", "sssp"], source=1, devices=devices, output="array")
    assert [(s.backend, s.devices) for s in run.steps] == [("cooperative", devices)] * 2
    np.testing.assert_array_equal(run.last("bfs"), [3, 0, 1, 2])
    np.testing.assert_array_equal(run.last("sssp"), [[3, 0, 1, 2]])


def test_borrowed_columns_validate_before_sharing(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    row = np.array([0, 2, 3, 4, 4, 4], "i4")
    col = np.array([1, 2, 2, 3], "i4")
    cost = np.ones(4, "u1")
    for w in (None, cost):
        result = gpu.run_csr(row, col, ["bfs", "sssp"], source=0, weights=w)
        assert result.cache["shared_traversals"] == 1
        np.testing.assert_array_equal(result.last("sssp"), [[0, 1, 1, 2, np.inf]])
    cost[0] = 0
    result = gpu.run_csr(row, col, ["bfs", "sssp"], source=0, weights=cost)
    assert result.steps[1].shared_with is None and result.last("sssp")[0, 1] == 0
    with pytest.raises(ValueError):
        gpu.run_csr(row, col + 10, ["bfs", "sssp"], source=0, weights=cost, weight=None)


def test_borrowed_snapshot_dispatch(monkeypatch):
    calls = []

    class Layout:
        _device_allocation = (16384, 1024)

        def __init__(self, device, row, col, weights, incoming, directed):
            assert device == 1 and weights is None

        def query(self, name, **kw):
            calls.append((name, kw))
            return np.array([0, 1, 1, 2, -1], "i4"), 0

    device = SimpleNamespace(id=1, supported=True, free_bytes=1 << 30)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(engine, "mygpu", lambda: SimpleNamespace(devices=[device]))
    native = SimpleNamespace(
        _compact_snapshot=Layout, _compact_cooperative=lambda d: d == 1
    )
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    g = sample()
    run = gpu.run_csr(g._row, g._col, ["bfs", "sssp"], source=0, devices=(1,), cycles=2)
    assert calls == [("bfs", {"source": 0})] * 2
    assert (
        run.cache["shared_traversals"] == 2 and run.cache["transient_csr_bytes"] == 1024
    )
    np.testing.assert_array_equal(run.last("sssp"), [[0, 1, 1, 2, np.inf]])
