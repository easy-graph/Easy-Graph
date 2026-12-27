"""A paired traversal preserves operation order and the two public shapes."""
import easygraph as eg
import numpy as np
import pytest

from easygraph._gpu_context import call_without_gpu


def small(compact):
    if compact:
        return eg.gpu.from_csr([0, 2, 3, 4, 4], [1, 2, 2, 0], [2.0, 3.0, 1.0, 1.0])
    g = eg.DiGraph()
    g.add_nodes_from(range(4))
    g.add_weighted_edges_from([(0, 1, 2.0), (0, 2, 3.0), (1, 2, 1.0), (2, 0, 1.0)])
    return g


def check(result, weighted):
    assert [s.operation for s in result.steps] == ["bc", "closeness"]
    np.testing.assert_allclose(
        result.last("bc"), [1 / 6, 1 / 6 if weighted else 0.0, 0.0, 0.0]
    )
    a, b = (4 / 15, 1 / 3) if weighted else (2 / 3, 4 / 9)
    np.testing.assert_allclose(result.last("closeness"), [a, b, a, 0.0])


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("weight", [None, "weight"])
def test_cpu_preserves_semantics_without_fusion(compact, weight):
    g = small(compact)
    out = call_without_gpu(
        lambda: eg.gpu.centralities(
            g, iter([0, 2, 0, 3]), weight=weight, fuse=False
        )
    )
    check(out, weight)
    assert "shared_traversals" not in out.cache
    assert all(s.shared_with is None for s in out.steps)


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("output", ["array", "python"])
def test_native_cpu_pairs_once_and_does_not_mark_later_steps(compact, weight, output):
    native = pytest.importorskip("cpp_easygraph")
    if not hasattr(getattr(native, "_CentralityRows", None), "pair"):
        pytest.skip("native extension lacks the paired host traversal")
    g = small(compact)
    p = dict(sources=[0, 2, 0, 3], weight=weight)
    jobs = [("bc", p), ("closeness", p), ("closeness", p)]
    result = call_without_gpu(lambda: eg.gpu.run(g, jobs, output=output))
    independent = call_without_gpu(
        lambda: eg.gpu.run(g, jobs, output=output, fuse=False)
    )
    assert result.cache["shared_traversals"] == 1
    assert [s.operation for s in result.steps] == ["bc", "closeness", "closeness"]
    assert [s.shared_with for s in result.steps] == [None, "bc", None]
    assert len(independent.steps) == len(jobs)
    assert all(s.shared_with is None for s in independent.steps)
    for fused, normal in zip(result.steps, independent.steps):
        assert fused.backend == "default" and not fused.devices
        assert type(fused.value) is type(normal.value)
        np.testing.assert_allclose(fused.value, normal.value)
    if compact:
        g.update_weights([(0, 2, 1.0)])
        again = call_without_gpu(lambda: eg.gpu.centralities(g, weight=weight))
        check_ref = call_without_gpu(
            lambda: eg.gpu.centralities(g, weight=weight, fuse=False)
        )
        for step in again.steps:
            np.testing.assert_allclose(step.value, check_ref.last(step.operation))


def test_planning_a_pair_does_not_share_with_another_graph_or_source_list(monkeypatch):
    from easygraph.gpu import Device
    from easygraph.gpu import Inventory
    from easygraph.gpu import _cooperative as backend

    d = Device(
        0,
        "A100",
        "dummy",
        "",
        (8, 0),
        108,
        40 << 30,
        supported=True,
        free_bytes=39 << 30,
        compute_processes=0,
        utilization=0,
    )
    monkeypatch.setattr(
        backend, "mygpu", lambda: Inventory((d,), (), 1, "fixture", "test", True)
    )
    g, h = small(True), small(True)
    plan = eg.gpu.centralities(g, [1, 2], dry_run=True)
    assert plan.retained_array_bytes == 48
    assert "share" in plan.steps[-1].reason
    a = dict(sources=(2, 0), weight="weight")
    for b in [dict(sources=[0, 2], weight="weight"), dict(sources=[2, 0])]:
        plan = g.run([("bc", a), ("closeness", b)], dry_run=True)
        assert "share" not in plan.steps[-1].reason
    plan = eg.gpu.run(
        (g, h), [(0, "bc"), (1, "closeness")], output="array", dry_run=True
    )
    assert "share" not in plan.steps[-1].reason
    assert (
        "share" not in eg.gpu.centralities(g, dry_run=True, fuse=False).steps[-1].reason
    )


@pytest.fixture(params=[1, 2])
def devices(request):
    cp = pytest.importorskip("cupy")
    try:
        n = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as error:
        if getattr(error, "status", None) != 100:  # cudaErrorNoDevice
            raise
        n = 0
    if n < request.param:
        pytest.skip("requires visible CUDA devices")
    return list(reversed(range(request.param)))


@pytest.mark.gpu
@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("weight", [None, "weight"])
def test_joint_shapes_sharing_and_ownership(devices, compact, weight):
    g = small(compact)
    with eg.gpu.use(devices=devices):
        out = eg.gpu.centralities(g, [0, 2, 0, 3], weight=weight)
        check(out, weight)
        assert all(s.devices == tuple(devices) for s in out.steps)
        assert out.cache["shared_traversals"] == 1
        assert [s.shared_with for s in out.steps] == [None, "bc"]
        assert eg.gpu.last_execution()["operation"] == "closeness"
        out.last("bc")[0] = -1
        out.last("closeness")[0] = -1
        independent = eg.gpu.centralities(g, [0, 2, 0, 3], weight=weight, fuse=False)
        check(independent, weight)
        assert "shared_traversals" not in independent.cache
        assert all(s.shared_with is None for s in independent.steps)


@pytest.mark.gpu
@pytest.mark.parametrize("count,weight", [(13, None), (67, None), (37, "weight")])
def test_grid_block_and_weighted_batches(devices, count, weight):
    from scipy.sparse import csr_matrix

    n = 4097
    rng = np.random.default_rng(213)
    i = np.repeat(np.arange(n), 7)
    j = rng.integers(0, n, len(i))
    matrix = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    matrix.data = rng.integers(1, 12, matrix.nnz, dtype=np.uint8)
    g = eg.gpu.from_csr(matrix)
    params = dict(
        sources=rng.integers(0, n, count).tolist(),
        weight=weight,
        normalized=False,
        endpoints=True,
    )
    ref = call_without_gpu(lambda: eg.gpu.centralities(g, **params))
    both = eg.gpu.centralities(g, **params, devices=devices, cycles=2)
    assert both.cache["shared_traversals"] == 2
    assert [s.operation for s in both.steps] == ["bc", "closeness"] * 2
    for step in both.steps:
        np.testing.assert_allclose(
            step.value, ref.last(step.operation), rtol=1e-10, atol=1e-10
        )
    last = eg.gpu.centralities(g, **params, devices=devices, keep="last")
    assert last.steps[0].value is None
    np.testing.assert_allclose(last.last("closeness"), ref.last("closeness"))


@pytest.mark.gpu
@pytest.mark.parametrize("sparse", [True, False])
def test_large_partial_score_returns_and_sparse_overflow(devices, sparse):
    from contextlib import ExitStack

    import cupy as cp

    from easygraph.gpu._source_reduction import _scores

    # Odd lengths force the two owners to have different slice sizes.
    n = (1 << 18) + 43
    rng = np.random.default_rng(16)
    expected = np.zeros(n)
    pending = []
    companion = []
    with ExitStack() as stack:
        for i, d in enumerate(devices):
            stack.enter_context(cp.cuda.Device(d))
            stack.enter_context(cp.cuda.Stream(non_blocking=True))
            y = rng.random(n)
            if i and sparse:
                y[: n - 34] = 0
            expected += y
            # The unnormalized tail has one scalar per local source.
            pending.append((d, cp.asarray(np.r_[y, float(3 + i)])))
        actual = _scores(pending, True, True, False, n, True, True, companion)
        np.testing.assert_allclose(
            actual, expected / ((n - 1) * (n - 2)), rtol=5e-15, atol=0.0
        )
        np.testing.assert_array_equal(companion[0], np.arange(3, 3 + len(devices)))
        assert not np.shares_memory(companion[0], actual)


@pytest.mark.gpu
def test_large_score_invalid_and_no_pinned_memory(devices, monkeypatch):
    import cupy as cp

    from easygraph.gpu import _score_output
    from easygraph.gpu._cooperative_cuda import UnsupportedInput
    from easygraph.gpu._source_reduction import _scores

    n = (1 << 18) + 77
    pending = []
    for d in devices:
        with cp.cuda.Device(d):
            pending.append((d, cp.ones(n)))
    with cp.cuda.Device(devices[-1]):
        pending[-1][1][-1] = cp.inf
    with pytest.raises(UnsupportedInput):
        _scores(pending, True, True, False, n, True, True)
    for d, x in pending:
        with cp.cuda.Device(d):
            x.fill(1.0)

    def no_space(*args):
        raise MemoryError

    monkeypatch.setattr(_score_output, "pinned_array", no_space)
    x = _scores(pending, True, False, False, n, False, True)
    np.testing.assert_array_equal(x, np.full(n, 0.5 * len(devices)))


@pytest.mark.parametrize("one_successor", [False, True])
@pytest.mark.parametrize("scale", [1, 8, 65536])
def test_weighted_cpu_wraps_and_closes_cycles(one_successor, scale):
    import networkx as nx

    pytest.importorskip("cpp_easygraph")
    n = 73
    edges = [(i, (i + 1) % n, [255, 64, 1, 127, 192][i % 5]) for i in range(n)]
    if not one_successor:
        # The 255-cost edges are queued, then displaced by cheaper routes.
        # Several head and interior deletions span distance 256 repeatedly.
        edges.extend((i, i + 3, 255) for i in range(0, n - 3, 4))
        edges.extend((i, i + 2, 8) for i in range(0, n - 2, 4))
    # Dividing by a power of two leaves shortest paths and ties intact.
    # Closeness must still use the original distance units.
    if scale != 1:
        edges = [(u, v, w / scale) for u, v, w in edges]
    ref = nx.DiGraph()
    ref.add_weighted_edges_from(edges)
    g = eg.DiGraph()
    g.add_weighted_edges_from(edges)
    expected = nx.betweenness_centrality(ref, weight="weight", endpoints=True)
    close = nx.closeness_centrality(ref.reverse(), distance="weight")
    out = call_without_gpu(
        lambda: eg.gpu.centralities(g, weight="weight", endpoints=True)
    )
    np.testing.assert_allclose(out.last("bc"), [expected[i] for i in g])
    np.testing.assert_allclose(out.last("closeness"), [close[i] for i in g])


def test_compact_cached_weights_are_isolated_after_copy_and_pickle():
    import copy
    import pickle

    graph = small(True)

    def score(g):
        return call_without_gpu(
            lambda: eg.gpu.centralities(g, sources=[0], weight="weight")
        ).last("closeness")[0]

    before = score(graph)
    for duplicate in (
        copy.copy(graph),
        copy.deepcopy(graph),
        pickle.loads(pickle.dumps(graph)),
    ):
        assert not duplicate._row.flags.writeable and not duplicate._col.flags.writeable
        assert score(duplicate) == before
        duplicate.update_weights([(0, 2, 1.0)])
        assert score(duplicate) != before
        assert score(graph) == before
