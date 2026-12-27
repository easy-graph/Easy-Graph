"""Verify ordered delivery, early release, and per-step graph versions."""

import gc
import weakref

from contextvars import ContextVar
from dataclasses import replace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu._pipeline import StepResult
from easygraph.gpu._pipeline import _StepConsumer


def graph():
    return eg.gpu.from_csr([0, 2, 3, 3, 3], [1, 2, 2], [2.0, 9.0, 3.0], directed=True)


def check_q3(values):
    assert len(values) == 12
    for i, (weight, distance) in enumerate(((9, 5), (1, 1), (11, 5))):
        bfs, sssp, wcc, pr = values[4 * i : 4 * i + 4]
        np.testing.assert_array_equal(bfs, [0, 1, 1, -1])
        np.testing.assert_array_equal(sssp, [[0, 2, distance, np.inf]])
        np.testing.assert_array_equal(wcc, [0, 0, 0, 3])
        assert abs(pr.sum() - 1) < 1e-6
        assert not np.any(pr < 0)
        # Teleportation and both sinks contribute equally to every vertex.
        # Express the incoming mass relative to vertex 0, then normalize.
        second = 1 + 0.85 * 2 / (2 + weight)
        third = 1 + 0.85 * (weight / (2 + weight) + second)
        expected = np.array([1, second, third, 1])
        np.testing.assert_allclose(pr, expected / expected.sum(), rtol=0, atol=1e-6)


@pytest.mark.parametrize("keep", ["all", "last", "none"])
def test_callback_gets_complete_values_before_release(monkeypatch, keep):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    batches = [[], [(0, 2, 1)], [(0, 2, 11)]]
    rows, refs = [], []

    def collect(step):
        refs.append(weakref.ref(step.value))
        rows.append((step.operation, step.cycle, step.value.copy()))

    results = eg.gpu.run(
        graph(),
        "q3",
        source=0,
        updates=batches,
        output="array",
        keep=keep,
        on_step=collect,
    )
    assert [(op, i) for op, i, _ in rows] == [
        (op, i) for i in range(3) for op in ("bfs", "sssp", "wcc", "pr")
    ]
    check_q3([v for _, _, v in rows])
    assert len(results.steps) == len(refs) == 12
    gc.collect()
    for index, (step, ref) in enumerate(zip(results.steps, refs)):
        assert (step.value is not None) == (
            keep == "all" or (keep == "last" and index == 11)
        )
        assert ref() is step.value


@pytest.mark.parametrize("backend", ["auto", "native"])
def test_preview_omits_callback_and_retained_history(backend, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    steps = []
    options = {
        "source": 0,
        "keep": "none",
        "output": "array",
        "devices": (0,) if backend == "native" else None,
        "backend": backend,
        "dry_run": True,
    }
    plan = eg.gpu.run(graph(), "w1", on_step=steps.append, **options)
    assert plan.retained_array_bytes == 0 and not steps
    with pytest.raises(TypeError, match="on_step"):
        eg.gpu.run(graph(), "w1", on_step=1, **options)


def test_pending_rows_preserve_order_and_callers_context():
    state = ContextVar("test_state", default="user")
    seen = []

    def deliver(step):
        seen.append((state.get(), step.value))

    sink = _StepConsumer(deliver, "last")

    class Pending:
        pass

    steps = [StepResult("bfs", 0, k, Pending(), 2, "test", (), 1) for k in range(3)]
    steps[1] = replace(steps[1], value=10)
    token = state.set("inside")
    try:
        sink.publish(steps, pending=Pending)
        assert not seen
        steps[0] = replace(steps[0], value=5)
        sink.publish(steps, True, Pending)
        assert seen == [("user", 5), ("user", 10)]
        steps[2] = replace(steps[2], value=20)
        sink.publish(steps, True)
        assert seen[-1] == ("user", 20) and len(seen) == 3
        assert [s.value for s in steps] == [None, None, 20] and state.get() == "inside"
    finally:
        state.reset(token)


def test_callback_exception_stops_before_mutation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    first = graph()

    def stop(step):
        assert step.operation == "bfs"
        raise RuntimeError("output rejected")

    with pytest.raises(RuntimeError, match="output rejected"):
        eg.gpu.run(
            (first, graph()),
            "w2",
            cycles=1,
            source=0,
            on_step=stop,
            keep="none",
            updates=[[(0, 2, 1)]],
            output="array",
        )
    np.testing.assert_array_equal(first._weight, [2.0, 9.0, 3.0])


@pytest.mark.parametrize(
    "sequence,files,distances",
    [
        ("w1", "g", [5, 5]),
        ("q3", "g", [1, 5]),
        ("w2", "gh", [1, 1, 5, 5]),
        ("w3", "ghk", [5, 2, 2] * 4),
        (["bfs", "sssp", "wcc", "scc", "pr"], "d", [np.inf]),
        (["kcore", "pr"], "u", []),
    ],
)
def test_streamed_file_values_match_retained_arrays(
    tmp_path, monkeypatch, sequence, files, distances
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    contents = {
        "g": '01,"a,b",2\n01,甲,9\n"a,b",甲,3\nz,z,1\n',
        "h": "01,C,1\nC,D,1\n",
        "k": "01,乙,2\n",
        "d": "0 1 1\n1 2 2\n",
        "u": "0 1 1\n1 2 2\n",
    }
    for name in files:
        (tmp_path / name).write_text(contents[name], encoding="utf-8")

    def execute(**options):
        # Reload mutable inputs before replaying the same changes.
        if files in ("d", "u"):
            graphs = eg.gpu.from_edgelist(
                tmp_path / files,
                directed=files == "d",
                num_nodes=5 if files == "d" else None,
            )
            options["source"] = 0
        else:
            tables = [eg.gpu.from_edgelist(tmp_path / f, relabel="text") for f in files]
            graphs = [g for g, _ in tables]
            options["graph_sources"] = [ids.index("01") for _, ids in tables]
            if sequence in ("w2", "q3"):
                ids = tables[0][1]
                options["updates"] = [
                    [(ids.index("01"), ids.index("甲"), w)] for w in (1, 10)
                ]
        return eg.gpu.run(graphs, sequence, output="array", **options)

    baseline = execute()
    seen = []
    streamed = execute(keep="none", on_step=seen.append)
    assert len(seen) == len(baseline.steps) == len(streamed.steps) > 0
    assert all(step.value is None for step in streamed.steps)
    for actual, expected in zip(seen, baseline.steps):
        assert (actual.operation, actual.graph_index, actual.cycle) == (
            expected.operation,
            expected.graph_index,
            expected.cycle,
        )
        assert actual.value.dtype == expected.value.dtype
        np.testing.assert_array_equal(actual.value, expected.value)
    paths = [s.value[0] for s in seen if s.operation == "sssp"]
    assert [row[-1] for row in paths] == distances
    if sequence == "q3":
        assert [row[np.isfinite(row)].max() for row in paths] == [2, 5]


@pytest.mark.parametrize("keep", ["none", "last", "all"])
def test_history_preserves_delivery_order_and_costs(monkeypatch, keep):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    seen = []
    run = graph().run("w1", source=0, output="array", keep=keep, on_step=seen.append)
    assert [(s.operation, s.cycle) for s in seen] == [
        (op, i) for i in range(2) for op in ("pr", "wcc", "bfs", "sssp")
    ]
    assert len(run.steps) == len(seen)
    for i, step in enumerate(run.steps):
        delivered = seen[i]
        assert (step.operation, step.cycle, step.elapsed_ms, step.devices) == (
            delivered.operation,
            delivered.cycle,
            delivered.elapsed_ms,
            delivered.devices,
        )
        retain = keep == "all" or (keep == "last" and i == 7)
        assert delivered.value is not None
        assert step.value is (delivered.value if retain else None)


def test_releasing_values_keeps_all_three_steps_without_implicit_copies():
    class CannotTransfer:
        def __array__(self, *args, **kwargs):
            raise AssertionError("attempted an implicit copy")

    values = (CannotTransfer(), np.ones((2, 5)), np.array([np.nan]))
    first = StepResult("pr", 0, 0, values[0], 1, "cooperative", (2,), 0)
    history = [
        first,
        replace(first, operation="sssp", value=values[1], elapsed_ms=2, devices=(2, 1)),
    ]
    seen = []
    sink = _StepConsumer(seen.append, "none")
    sink.publish(history)
    history.append(replace(first, value=values[2], elapsed_ms=3, devices=(1,)))
    sink.publish(history, final=True)
    for rows in (seen, history):
        assert [(s.operation, s.elapsed_ms, list(s.devices)) for s in rows] == [
            ("pr", 1, [2]),
            ("sssp", 2, [2, 1]),
            ("pr", 3, [1]),
        ]
    assert all(s.value is value for s, value in zip(seen, values))
    assert all(s.value is None for s in history)


def _q3_devices(inventory, width):
    from easygraph.gpu._planner import _eligible

    _, rows = _eligible(inventory)
    # Prefer idle cards, then allow contexts opened by earlier tests.
    rows.sort(key=lambda row: row[0].idle is not True)
    return tuple(d.id for d, _, free, _ in rows if free)[:width]


def test_q3_devices_avoid_busy_cards_and_reuse_own_context():
    idle = eg.gpu.Device(
        1,
        "GPU",
        "1",
        "",
        (8, 0),
        40,
        8 << 30,
        supported=True,
        free_bytes=8 << 30,
        utilization=0,
        compute_processes=0,
    )
    busy = replace(idle, id=0, uuid="0", free_bytes=0, compute_processes=1)
    peer = replace(idle, id=2, uuid="2")
    inventory = eg.gpu.Inventory((busy, idle, peer), (), 3, "test", "test", True)
    assert _q3_devices(inventory, 1) == (1,)
    assert _q3_devices(inventory, 2) == (1, 2)

    own = replace(idle, context_active=True, compute_processes=1, free_bytes=7 << 30)
    assert _q3_devices(replace(inventory, devices=(busy, own, peer)), 2) == (2, 1)
    shared = replace(own, compute_processes=2)
    assert _q3_devices(replace(inventory, devices=(busy, shared, peer)), 2) == (2,)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["auto", "native"])
@pytest.mark.parametrize("width", [1, 2])
def test_live_q3_callback_delivers_weighted_versions_on_assigned_cards(backend, width):
    pytest.importorskip("cupy")
    if backend == "native":
        cpp = pytest.importorskip("cpp_easygraph")
        if not hasattr(cpp, "cpp_egmgpu_single_execute"):
            pytest.skip("requires a native CUDA build")
    cards = _q3_devices(eg.gpu.info(), width)
    if len(cards) < width:
        pytest.skip("Not enough available CUDA devices")
    rows = []
    run = eg.gpu.run(
        graph(),
        "q3",
        source=0,
        output="array",
        devices=cards,
        backend=backend,
        updates=[
            [],
            np.array([[0, 2, 1]], dtype="i4"),
            np.array([[0, 2, 11]], dtype="i4"),
        ],
        keep="none",
        on_step=rows.append,
    )
    expected_backend = "cooperative" if backend == "auto" else "native"
    for steps in (rows, run.steps):
        assert [(s.operation, s.cycle, s.devices, s.backend) for s in steps] == [
            (op, i, cards, expected_backend)
            for i in range(3)
            for op in ("bfs", "sssp", "wcc", "pr")
        ]
    assert all(step.value is None for step in run.steps)
    check_q3([step.value for step in rows])
