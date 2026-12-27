"""Offline checks for native workflow validation, placement and accounting."""

from contextlib import contextmanager
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _native_run
from easygraph.gpu._memory import PreparedInput
from easygraph.gpu._offline import read_snapshot
from easygraph.gpu._planner import graph_profile


def snapshot(free, count=1):
    return {
        "devices": [
            dict(
                id=i,
                name="GPU",
                capability=[8, 0],
                sm_count=108,
                supported=True,
                total_bytes=free,
                free_bytes=free,
                utilization=0,
                compute_processes=0,
            )
            for i in range(count)
        ]
    }


def preview(g, sequence, **options):
    return eg.gpu.run(g, sequence, backend="native", dry_run=True, **options)


def test_q3_checks_pinned_devices_before_writing(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = eg.gpu.from_csr([0, 1, 1], [1], [2.0])
    options = dict(source=0, updates=[[(0, 1, 3)]])
    with pytest.raises(RuntimeError, match="visible"):
        g.run("q3", devices=(0,), **options)
    with eg.gpu.use(count=1):
        with pytest.raises(RuntimeError, match="visible"):
            g.run("q3", output="python", **options)
    plan = g.run(
        "q3", devices=(0,), dry_run=True, snapshot=snapshot(1 << 30), **options
    )
    assert plan.offline and plan.devices == (0,)
    assert g._mutation_generation == 0 and g._weight[0] == 2
    run = g.run("q3", **options)
    assert run.last("sssp")[0, 1] == 3 and g._mutation_generation == 1
    assert all(step.backend == "default" and not step.devices for step in run.steps)


@pytest.mark.parametrize(
    "switch",
    [
        "EGGPU_NATIVE_BFS_OWNED_OUTPUT",
        "EGGPU_NATIVE_SSSP_OWNED_OUTPUT",
        "EGGPU_WCC_OUTPUT_FINALIZER",
        "EGGPU_NATIVE_PR_OWNED_OUTPUT",
    ],
)
def test_q3_output_conflict_precedes_native_commit(monkeypatch, switch):
    from unittest.mock import Mock

    from easygraph.gpu.session import Session

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv(switch, "1")
    cpp = SimpleNamespace(_eggpu_result_abi=1)
    monkeypatch.setattr(_native_run, "_native", lambda: cpp)
    g = eg.gpu.from_csr([0, 1, 1], [1], [2.0])
    commit = Mock()
    monkeypatch.setattr(Session, "commit_weights", commit)
    with pytest.raises(ValueError, match="output_mode='owned'"):
        g.run("q3", source=0, backend="native", devices=(0,), updates=[[(0, 1, 3)]])
    commit.assert_not_called()
    assert g._mutation_generation == 0 and g._weight[0] == 2


@pytest.mark.parametrize("bad", [(False, 1, 4), (0, np.bool_(True), 4), (0, 1, False)])
def test_csr_rejects_boolean_edits_before_deduplication(bad):
    g = eg.gpu.from_csr([0, 1, 1], [1], [2.0])
    for batch in ([bad], [bad] + [(0, 1, 5)] * 63):
        options = dict(source=0, updates=[[(0, 1, 3)], batch])
        with pytest.raises(ValueError, match="Boolean"):
            preview(g, "q3", devices=(0,), **options)
        with pytest.raises(ValueError, match="Boolean"):
            g.run("q3", **options)
    assert g._mutation_generation == 0 and g._weight[0] == 2


def test_w2_streamed_and_packed_edits_keep_each_version(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = eg.gpu.from_csr([0, 1, 1], [1], [2.0])
    h = eg.gpu.from_csr([0, 1, 1], [1], [4.0])
    updates = [
        [(0, 1, 5), iter((0, 1, 0))],
        g.weight_updates([0] * 64, [1] * 64, [1.5] * 64),
    ]
    run = eg.gpu.run((g, h), "w2", source=0, output="array", updates=iter(updates))
    distances = [
        (s.generation, s.value[0, 1]) for s in run.steps if s.operation == "sssp"
    ]
    assert distances == [(1, 0), (1, 0), (2, 1.5), (2, 1.5)]
    assert g._weight[0] == 1.5 and h._weight[0] == 4


def test_sources_checked_before_first_batch(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("an invalid source reached native preparation")

    monkeypatch.setattr(_native_run, "_prepare", unexpected)
    g = eg.gpu.from_csr([0, 1, 1], [1], [2.0], directed=True)
    h = eg.gpu.from_csr([0, 0, 1], [0], [4.0], directed=True)
    options = dict(backend="native", devices=(0,), updates=[[(0, 1, 3.0)]])
    for dry in (True, False):
        for label in (True, False, np.bool_(False), -1, 2, 1.0):
            with pytest.raises(ValueError, match="Source node"):
                g.run("q3", source=label, dry_run=dry, **options)
        with pytest.raises(ValueError, match="graph 1"):
            eg.gpu.run(
                (g, h), "w2", graph_sources=(0, True), cycles=1, dry_run=dry, **options
            )
    with pytest.raises(ValueError, match="Source node"):
        preview(g, [("sssp", {"sources": [0, False]})], devices=(0,))
    for label in (0, 1, np.int64(1)):
        assert g.run("q3", source=label, dry_run=True, **options).updates_per_cycle == (
            1,
        )
    # A prepared snapshot may disagree with the original membership check.
    base = PreparedInput(None, range(1), None)
    monkeypatch.setattr(_native_run, "_prepare", lambda *a: ({}, {0: base}, {}))
    with pytest.raises(ValueError, match="Source node"):
        g.run("q3", source=1, **options)
    assert g._mutation_generation == 0
    np.testing.assert_array_equal(g._weight, [2.0])


def test_integer_limits_and_ordinary_labels(monkeypatch):
    g = eg.DiGraph()
    g.add_node("isolated")
    g.add_edge(True, "end", weight=2)
    generation = g._mutation_generation
    native = SimpleNamespace(
        vertex_count=3,
        edge_count=1,
        adjacency_count=1,
        weighted=True,
        directed=True,
        partition_count=1,
        partition=lambda i: SimpleNamespace(device_id=0),
        _positions=lambda edges: [(0, 0)],
    )
    frozen = PreparedInput(
        native, tuple(g.nodes), {u: i for i, u in enumerate(g.nodes)}, (1, 1)
    )
    limit = (1 << 53) // 3
    for graph in (g, frozen):
        for x in (limit + 1, np.uint64((1 << 53) + 1), 10**400):
            with pytest.raises(ValueError, match="exact FP64"):
                eg.gpu.run(
                    graph,
                    "q3",
                    backend="native",
                    devices=(0,),
                    source=True,
                    updates=[[(True, "end", 5)], [(True, "end", x), (True, "end", 1)]],
                )
        for x in (5, limit):
            assert preview(
                graph, "q3", source=True, devices=(0,), updates=[[(True, "end", x)]]
            ).updates_per_cycle == (1,)
    assert g[True]["end"]["weight"] == 2 and g._mutation_generation == generation
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    large = (1 << 53) + 1
    result = eg.gpu.run(
        (g, g.copy()), "w2", source=True, cycles=1, updates=[[(True, "end", large)]]
    )
    assert g[True]["end"]["weight"] == large
    assert result.last("sssp")[True]["end"] == large


def scaled_graph(n, m, cost):
    # Model the dimensions seen by the planner without allocating m entries.
    g = eg.gpu.from_csr([0, 1, 1], [1], np.array([cost]), directed=True)
    g._profile = replace(graph_profile(g), nodes=n, arcs=m, edges=m, mean_degree=m / n)
    g.nodes = range(n)
    return g


@pytest.mark.parametrize(
    "n,m,free",
    [
        (1_000_000, 200_000_000, 1_500_000_000),
        (18_000_000, 432_000_000, 4 << 30),
    ],
)
def test_full_width_admission(n, m, free, monkeypatch):
    for key in (
        "EGGPU_DYNAMIC_WEIGHT_ROUTE",
        "EGGPU_SSSP_WEIGHT_CERTIFICATION",
        "EGGPU_SINGLE_OWNER_SSSP",
    ):
        monkeypatch.delenv(key, raising=False)
    g = scaled_graph(n, m, np.uint8(200))
    options = dict(source=0, snapshot=snapshot(free))
    plan = preview(g, "sssp", **options)
    assert 5 * m < plan.steps[0].memory_per_device < free
    with pytest.raises(RuntimeError, match="common compatible"):
        preview(g, "sssp", transfer_cache_bytes=1, **options)
    with pytest.raises(ValueError, match="Insufficient"):
        preview(g, "sssp", devices=(0,), transfer_cache_bytes=1, **options)
    with pytest.raises(RuntimeError, match="common compatible"):
        preview(scaled_graph(n, m, 200.5), "sssp", **options)
    if (n - 1) * 255 >= 2**32 - 1:
        with pytest.raises(RuntimeError, match="common compatible"):
            preview(scaled_graph(n, m, np.uint8(255)), "sssp", **options)
    # A second graph can force the first graph onto the dynamic route.
    h = eg.gpu.from_csr([0, 1, 1], [1], [0.5], directed=True)
    with pytest.raises(RuntimeError, match="common compatible"):
        preview((g, h), [(0, "sssp"), (1, "sssp")], **options)
    monkeypatch.setattr(
        _native_run.engine, "mygpu", lambda: read_snapshot(options["snapshot"])
    )
    monkeypatch.setattr(
        _native_run, "_prepare", lambda *a: pytest.fail("oversized group")
    )
    with pytest.raises(RuntimeError, match="common compatible"):
        g.run("sssp", backend="native", source=0, transfer_cache_bytes=1)
    monkeypatch.setattr(_native_run, "_native", lambda: None)
    with pytest.raises(RuntimeError, match="common compatible"):
        g.run("sssp", backend="native", source=0)
    with pytest.raises(RuntimeError, match="common compatible"):
        preview(g, "sssp", source=0)
    assert preview(g, "sssp", **options) == plan
    cpp = SimpleNamespace(
        _EGMGPUMultiPartitionGraph=SimpleNamespace(certified_max_u8=200)
    )
    monkeypatch.setattr(_native_run, "_native", lambda: cpp)
    assert preview(g, "sssp", source=0).steps == plan.steps
    monkeypatch.setenv("EGGPU_SINGLE_OWNER_SSSP", "1")
    with pytest.raises(RuntimeError, match="common compatible"):
        preview(g, "sssp", **options)


def test_wcc_skew_and_frozen_layout():
    n, m = 1_000_000, 1_500_000_000
    g = scaled_graph(n, m, 2.0)
    g._profile = replace(g._profile, max_degree=3000)
    offsets = np.arange(n + 1, dtype=np.int32)
    np.minimum(offsets, n // 2, out=offsets)
    g._row = offsets * 3000
    cards = snapshot(4 << 30, 2)
    with pytest.raises(RuntimeError, match="common compatible"):
        preview(g, "wcc", snapshot=cards)
    fixed = preview(g, "wcc", devices=(1, 0), snapshot=snapshot(8 << 30, 2))
    assert fixed.steps[0].memory_per_device >= 4 * m
    plan = preview(g, "wcc", snapshot=cards, partition="work")
    assert plan.devices == (0, 1)
    assert 4 * (m // 2) < plan.steps[0].memory_per_device < 4 << 30
    # The first half owns all outgoing arcs and reaches every vertex in the second.
    parts = [
        SimpleNamespace(
            device_id=d,
            owned_vertex_count=n // 2,
            adjacency_count=a,
            halo_vertex_count=h,
            cut_edge_count=a,
        )
        for d, a, h in [(1, m, n // 2), (0, 0, 0)]
    ]
    native = SimpleNamespace(
        vertex_count=n,
        adjacency_count=m,
        edge_count=m,
        directed=True,
        weighted=False,
        partition_count=2,
        partition=parts.__getitem__,
    )
    frozen = PreparedInput(native, range(n), None, (3000, m * 3000))
    with pytest.raises(ValueError, match="Insufficient"):
        preview(frozen, "wcc", snapshot=cards)
    assert preview(frozen, "wcc").steps == fixed.steps


def test_wcc_prices_only_boundary_labels(monkeypatch):
    monkeypatch.delenv("EGGPU_WCC_LABEL_WIRE", raising=False)
    cards = snapshot(1 << 30, 4)
    cards["links"] = [
        dict(
            source=i,
            target=j,
            path="NVSwitch",
            peer=True,
            transfer_gbs=1 if (i, j) == (1, 2) else 100,
        )
        for i, j in combinations(range(4), 2)
    ]
    g = eg.DiGraph()
    g.add_nodes_from(["z", "solo", "b", "c", "a", "d"])
    g.add_edge("z", "b")
    assert preview(g, "wcc", count=3, snapshot=cards).devices == (0, 1, 2)
    g.add_edge("b", "a")
    g.add_edge("c", "a")
    assert preview(g, "wcc", count=3, snapshot=cards).devices == (0, 1, 3)
    from easygraph.gpu._native_wcc import Layout

    # Two distinct halo vertices, one owner pass and one reply per vertex.
    layout = Layout(g, "vertices", replicas=True)
    profile = graph_profile(g)
    assert layout._estimate(profile, 3) == (
        [2, 2, 2],
        [1, 2, 0],
        16,
        {(0, 1): 8, (1, 2): 8},
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    labels = eg.gpu.run(g, "wcc", output="array").last("wcc")
    np.testing.assert_array_equal(labels, [0, 1, 0, 0, 0, 5])


def test_completed_cache_keeps_device_allocations(monkeypatch):
    from easygraph.gpu import _cooperative as engine

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = eg.gpu.from_csr([0, 1, 1, 1], [1], directed=True)
    with eg.gpu.use(cache_bytes=4096):
        cache, owner = engine.current().cache, object()
        cache.get(
            owner, None, 2, "csr", lambda: SimpleNamespace(_device_allocation=(1, 64))
        )
        run = g.run("bfs", source=0)
        cache.discard(owner)
        assert eg.gpu.memory_report().bytes == 0
    assert eg.gpu.last_execution()["operation"] == "bfs"
    report = eg.gpu.memory_report(run)
    assert report.at_completion and report.bytes == run.cache["bytes"] == 64
    assert [(d.device, d.allocations) for d in report.devices] == [(2, 1)]
    np.testing.assert_array_equal(run.last("bfs"), [0, 1, -1])


def test_native_counts_physical_queries_once(monkeypatch):
    from easygraph.gpu.session import Session

    g = eg.gpu.from_csr([0, 1, 1, 1], [1], directed=True)
    base = PreparedInput(SimpleNamespace(directed=True, weighted=False), g.nodes, None)
    routes = dict.fromkeys(("pr", "wcc", "bfs"), "graph")
    monkeypatch.setattr(
        _native_run, "_prepare", lambda *a: ({"graph": base}, {0: base}, {0: routes})
    )
    calls = []

    def query(key, method, args):
        calls.append(method)
        if method == "pr":
            values = np.array([1.0, 1.85, 1.0]) / 3.85
            metrics = dict(initial_rank_h2d_bytes=0, initial_rank_resident_bytes=24)
        elif method == "wcc":
            assert args == {"projection": "weak"}
            values = np.array([0, 0, 2], dtype=np.int64)
            metrics = dict(
                communication_backend="peer_to_peer",
                physical_transfer_bytes=8,
                wire_saved_bytes=8,
            )
        else:
            assert method == "bfs" and args == {"source": 0}
            values = np.array([0.0, 1.0, np.inf])
            metrics = dict(
                private_output_adopted=True, digest_h2d_bytes_first_prepare=8
            )
        metrics["resource_management"] = dict(
            new_input_bytes=12,
            reused_input_bytes=0,
            actions=[],
            after_retention=dict(managed_resident_bytes=64 if method == "pr" else 0),
        )
        return SimpleNamespace(values=values, backend_metrics=metrics)

    def inventory():
        calls.append("inventory")
        return dict(
            managed_resident_bytes=0,
            per_device=[
                dict(device_id=d, managed_resident_bytes=0, owners=[], allocations=[])
                for d in (2, 0)
            ],
        )

    @contextmanager
    def session(inputs, **kwargs):
        yield SimpleNamespace(query=query, inventory=inventory)
        calls.append("close")

    monkeypatch.setattr(Session, "native", session)
    with eg.gpu.use(devices=(2, 0)):
        run = g.run("w1", backend="native", source=0, cycles=1)
    assert eg.gpu.last_execution()["shared_with"] == "bfs"
    assert calls == ["pr", "wcc", "bfs", "inventory", "close"]
    assert "4 steps" in repr(run) and "3 GPU calls" in repr(run)
    assert (
        run.steps[0].initial_rank_h2d_bytes == run.cache["initial_rank_h2d_bytes"] == 0
    )
    assert run.steps[1].initial_rank_h2d_bytes is None
    assert run.steps[1].peer_payload_bytes == run.cache["wcc_copy_saved_bytes"] == 8
    assert run.steps[2].adopted_bytes == run.cache["adopted_bytes"] == 24
    assert run.cache["peak_retained_bytes"] == 64 and run.cache["bytes"] == 0
    assert run.cache["new_input_bytes"] == 36 and run.cache["digest_h2d_bytes"] == 8
    np.testing.assert_array_equal(run.last("wcc"), [0, 0, 2])
    np.testing.assert_array_equal(run.last("bfs"), [0, 1, -1])
    np.testing.assert_array_equal(run.last("sssp"), [[0, 1, np.inf]])
    report = eg.gpu.memory_report(run)
    assert report.at_completion and report.bytes == 0
    assert [(d.device, d.allocations) for d in report.devices] == [(2, 0), (0, 0)]
    assert calls[-2:] == ["inventory", "close"]
    calls.clear()
    separate = g.run(
        "w1", backend="native", devices=(2, 0), source=0, cycles=1, fuse=False
    )
    assert calls == ["pr", "wcc", "bfs", "bfs", "inventory", "close"]
    assert "4 GPU calls" in repr(separate)
    np.testing.assert_array_equal(separate.last("sssp"), run.last("sssp"))
