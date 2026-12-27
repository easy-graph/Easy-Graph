"""A unit-cost traversal must stop using its topology-only plan after an edit."""

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative
from easygraph.gpu import _native_run
from easygraph.gpu import _planner


def _sample(weights=True):
    return eg.gpu.from_csr(
        np.array([0, 2, 3, 3, 3], "i4"),
        np.array([1, 2, 2], "i4"),
        np.ones(3, "u1") if weights else None,
    )


@pytest.mark.parametrize("cost", [0, 2, 0.5, 256])
def test_cost_edits_revise_the_cached_graph_profile(cost):
    graph = _sample()
    prior = eg.gpu.graph_profile(graph)
    assert prior.unit_weights
    graph.update_weights([(0, 1, cost)])
    current = eg.gpu.graph_profile(graph)
    assert not current.unit_weights
    assert current == eg.gpu.graph_profile(graph, sample_edges=512)
    assert _planner._weighted(current, "sssp", {"weight": "weight"})
    assert current.weight_bytes == (8 if cost in (0.5, 256) else 1)
    assert prior.unit_weights


@pytest.mark.parametrize("stored", [True, False])
def test_native_read_only_plans_share_the_unit_topology(stored):
    graph = _sample(stored)
    jobs = [
        (0, graph, "sssp", None, dict(sources=(0,), weight="weight")),
        (0, graph, "pr", None, dict(weight="weight")),
    ]
    paths, rank = _native_run._requests(jobs, "weight", read_only=True)
    assert (paths[3], rank[3]) == ("bfs", "pr")
    assert paths[1] == "sssp" and jobs[0][4]["weight"] == "weight"
    _, paths, rank = _native_run._requests([None, *jobs], "weight")
    assert (paths[3], rank[3]) == ("sssp", "weighted_pr")
    graph.update_weights([(0, 1, 0)])
    paths, rank = _native_run._requests(jobs, "weight", read_only=True)
    assert (paths[3], rank[3]) == ("sssp", "weighted_pr")


def test_native_update_placement_includes_the_first_weight_column(monkeypatch):
    import easygraph.gpu as gpu

    g = _sample(False)
    device = gpu.Device(
        0,
        "test",
        "0",
        "0",
        (8, 9),
        128,
        supported=True,
        total_bytes=8 << 30,
        free_bytes=8 << 30,
        compute_processes=0,
        utilization=0,
    )
    inv = gpu.Inventory((device,), (), 1, "test", "test", True)
    observed = []
    score = _native_run._rank

    def request(p, op, *args, **kwargs):
        observed.append((op, p.weight_bytes, p.unit_weights))
        return score(p, op, *args, **kwargs)

    monkeypatch.setattr(_cooperative, "mygpu", lambda: inv)
    monkeypatch.setattr(_native_run, "_rank", request)
    g.run("q3", source=0, backend="native", dry_run=True, updates=[[(0, 1, 0.25)]])
    assert ("sssp", 8, False) in observed
    assert g._weight is None


@pytest.mark.gpu
@pytest.mark.parametrize("stored", [False, True])
def test_native_cost_transition_on_real_devices(stored):
    native = _native_run._native()
    probe = getattr(native, "cpp_egmgpu_probe_topology", None)
    if probe is None or not getattr(native, "_eggpu_weak_replicas", False):
        pytest.skip("requires a native CUDA build")
    if _cooperative.cuda_devices_hidden():
        pytest.skip("CUDA devices are hidden")
    cards = [
        d["device_id"]
        for d in probe()["devices"]
        if int(d["compute_capability"].split(".")[0]) >= 6
    ]
    if not cards:
        pytest.skip("requires a supported CUDA device")
    # In units of the common teleport and dangling mass, node 1 receives
    # half of node 0's contribution before the edit and none afterwards.
    node1 = 1 + 0.85 / 2
    before = np.array([1, node1, 1 + 0.85 * (0.5 + node1), 1])
    edited = np.array([1, 1, 2.7, 1]) / 5.7
    for count in range(1, min(2, len(cards)) + 1):
        g = _sample(stored)
        ops = ["sssp", ("pr", dict(weight="weight", tol=1.0e-11))]
        devices = tuple(cards[:count])
        options = dict(source=0, backend="native", devices=devices)
        run = g.run(ops, **options)
        assert [s.solver for s in run.steps] == ["bfs", "pr"]
        g.update_weights([(0, 1, 0)])
        after = g.run(ops, **options)
        assert [s.solver for s in after.steps] == ["sssp", "weighted_pr"]
        np.testing.assert_array_equal(run.last("sssp"), [[0, 1, 1, np.inf]])
        np.testing.assert_array_equal(after.last("sssp"), [[0, 0, 1, np.inf]])
        for result, expected in ((run, before / before.sum()), (after, edited)):
            for step in result.steps:
                assert step.backend == "native" and step.devices == devices
            assert result.last("sssp").dtype == np.float64
            rank = result.last("pr")
            assert rank.shape == (4,)
            assert abs(rank.sum() - 1) < 1e-10
            np.testing.assert_allclose(rank, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("dtype", ["u1", "i2", "i4", "i8", ">i8", "f2", "f4", "f8"])
def test_cost_certification_can_be_restored_without_rescanning(dtype):
    import copy

    row = np.array([0, 1, 3, 4, 4], "i4")
    col = np.array([1, 0, 2, 1], "i4")
    weights = np.array([1, 1, 2, 2], dtype=dtype)
    graph = eg.gpu.from_csr(row, col, weights, directed=False)

    def check(unit):
        profile = eg.gpu.graph_profile(graph)
        assert profile.unit_weights is unit
        assert graph._nonunit == np.count_nonzero(graph._weight != 1)
        assert profile == eg.gpu.graph_profile(graph, sample_edges=128)
        for op in ("sssp", "pr", "dijkstra", "bellman_ford"):
            assert _planner._weighted(profile, op, {"weight": "weight"}) != unit

    check(False)
    graph.update_weights([(1, 2, 0), (2, 1, 1)] * 70)
    check(True)
    stable = copy.copy(graph)
    graph.update_weights([(1, 0, 0.999999999999)])
    check(False)
    graph.update_weights([(1, 2, 0), (0, 1, 1)])
    check(False)
    graph.update_weights([(1, 2, 1)])
    check(True)
    assert stable._nonunit == 0 and np.all(stable._weight == 1)
    np.testing.assert_array_equal(weights, [1, 1, 2, 2])
    old = graph.__getstate__()
    del old["_nonunit"]
    recovered = object.__new__(type(graph))
    recovered.__setstate__(old)
    assert eg.gpu.graph_profile(recovered).unit_weights


def test_cost_tracking_including_self_loops_and_last_write():
    rng = np.random.default_rng(105)
    graph = eg.gpu.from_csr(
        np.arange(0, 101 * 100, 100, "i4"),
        np.tile(np.arange(100, dtype="i4"), 100),
        np.ones(10000, "u1"),
        directed=False,
    )
    for n in (1, 2, 8, 31, 32, 65, 5000, 71):
        edits = rng.integers(0, 100, (n, 2)).tolist()
        group = [(a, b, float(i % 3)) for i, (a, b) in enumerate(edits)]
        graph.update_weights(group)
        assert graph._nonunit == np.count_nonzero(graph._weight != 1)
        graph.update_weights([(a, b, 1) for a, b in edits])
        assert graph._nonunit == 0
        assert eg.gpu.graph_profile(graph).unit_weights


def test_unit_metadata_keeps_custom_weight_names_invalid():
    from easygraph.gpu import _compact_workflow

    graph = _sample()
    for op, params in (("pr", {}), ("sssp", {"sources": (0,)})):
        job = (0, graph, op, None, dict(params, weight="other"))
        assert _compact_workflow._arguments(graph, [job]) is None
        with pytest.raises(ValueError):
            _native_run._requests([job], "other", read_only=True)


@pytest.mark.parametrize("code", ["u1", "i4", "i8", "u4", "u8", "f4", "f8"])
def test_cost_copy_collects_exact_unit_statistics(code):
    from easygraph.gpu import _prepared_graph

    mod = _prepared_graph._native()
    counted = getattr(mod, "_graph_counted_costs", None)
    if counted is None:
        pytest.skip("requires the compiled host extension")
    for n in (1, 31, 32, 33, 3839, 3840, 3841, (1 << 18) + 5):
        costs = np.ones(n + 1, code)[1:]
        costs[::7] = 0
        costs[::31] = 12
        costs.flags.writeable = False
        copied, bounds, count = counted(costs, 5)
        assert not np.shares_memory(copied, costs)
        assert copied.dtype == costs.dtype
        assert count == np.count_nonzero(costs != 1)
        np.testing.assert_array_equal(copied, costs)
        if code == "u1":
            column, actual, changed = mod._graph_file_costs(costs)
            assert np.shares_memory(column, costs)
            assert actual == bounds == (costs.min(), costs.max())
            assert count == changed
        else:
            assert mod._graph_file_costs(costs) is None
            assert bounds is None


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["auto", "fp64"])
def test_preload_tracks_the_edited_cost_column(monkeypatch, mode):
    pytest.importorskip("cupy")
    devices = tuple(d.id for d in eg.gpu.info().devices if d.supported)[:1]
    if not devices:
        pytest.skip("requires a supported CUDA device")

    from easygraph.gpu import _preload

    graph = _sample()
    observed = []
    build = _preload._columns

    def track(g, devices, op, kw):
        observed.append((op, g._weight, g.rank_precision if op == "pr" else None))
        return build(g, devices, op, kw)

    monkeypatch.setattr(_preload, "_columns", track)
    job = ["sssp", ("pr", {"weight": "weight", "tol": 1e-10})]
    with eg.gpu.use(devices=devices, cache_bytes=8 << 20, rank_precision=mode):
        for cost, column in ((1, None), (3, "weight"), (1, None)):
            if observed:
                graph.update_weights([(0, 2, cost)])
            report = eg.gpu.preload(graph, job, source=0, output="array")
            assert report.devices == (devices, devices)
            assert observed[-2:] == [("sssp", column, None), ("pr", column, mode)]
            result = graph.run(job, source=0, cycles=1)
            for step in result.steps:
                assert step.backend == "cooperative" and step.devices == devices
            assert result.last("sssp")[0, 2] == min(2, cost)
            x = result.last("pr")
            walk = np.array(
                [
                    [0, 1 / (1 + cost), cost / (1 + cost), 0],
                    [0, 0, 1, 0],
                    [0.25] * 4,
                    [0.25] * 4,
                ]
            )
            assert np.linalg.norm(x - (0.85 * (x @ walk) + 0.15 / 4), 1) < 5e-10


def test_native_pinning_follows_the_current_cpu_set():
    from types import SimpleNamespace

    from easygraph.gpu._core import _sssp_request_policy
    from easygraph.gpu._core import native_policy

    calls = []
    states = iter([False, True, False])

    def eligible(devices):
        calls.append(tuple(devices))
        return next(states)

    extension = SimpleNamespace(_egmgpu_local_pinning_available=eligible)
    policy, _ = native_policy("f64")
    for local in (False, True, False):
        actual = _sssp_request_policy(extension, [1, 0], policy)
        assert actual.pinned_placement == ("numa_local" if local else "caller")
        assert (
            actual.delta == policy.delta
            and actual.weight_encoding == policy.weight_encoding
        )
        assert policy.pinned_placement == "numa_local"
        if not local:
            assert _sssp_request_policy(extension, [1, 0], actual) is actual
    assert calls == [(1, 0)] * 3
    assert _sssp_request_policy(object(), [0], policy) is policy
