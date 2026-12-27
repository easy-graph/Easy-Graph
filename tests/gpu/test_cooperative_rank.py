"""Independent convergence and one-step checks for both rank exchange paths."""

import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.parametrize("count,stage", [(1, False), (2, False), (2, True)])
def test_pagerank_owns_state_across_epochs(monkeypatch, count, stage):
    cp = pytest.importorskip("cupy")
    nx = pytest.importorskip("networkx")
    try:
        if cp.cuda.runtime.getDeviceCount() < count:
            pytest.skip("requires the requested number of CUDA devices")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("requires a CUDA driver")
    import easygraph as eg

    from easygraph.gpu import _cooperative_rank as rank

    if stage:
        monkeypatch.setattr(rank, "can_read_peers", lambda pid, devices: False)
    g, model = eg.DiGraph(), nx.DiGraph()
    nodes = ["src", 7, ("bridge", 3), "sink", "isolated", "zero"]
    for graph in (g, model):
        graph.add_nodes_from(nodes)
        graph.add_edge("src", 7, cost=2.5)
        graph.add_edge("src", ("bridge", 3), cost=1.25)
        graph.add_edge(7, "sink", cost=3)
        graph.add_edge(("bridge", 3), "src", cost=2)
        graph.add_edge("zero", "src", cost=0)
    eg.gpu.enable(devices=tuple(range(count)))
    try:
        for weight in (None, "cost"):
            alpha = 0.91
            actual = eg.pagerank(g, alpha=alpha, weight=weight, max_iter=500, tol=1e-13)
            expected = nx.pagerank(
                model, alpha=alpha, weight=weight, max_iter=500, tol=1e-13
            )
            assert tuple(actual) == tuple(g.nodes)
            np.testing.assert_allclose(
                list(actual.values()), [expected[v] for v in nodes], rtol=0, atol=1e-12
            )
            # One transition from a uniform initial vector must respect max_iter
            # even when the stopping tolerance requests more iterations.
            first = np.full(len(nodes), (1 - alpha) / len(nodes))
            for source in nodes:
                arcs = [
                    (target, model[source][target].get(weight, 1) if weight else 1)
                    for target in model[source]
                ]
                total = sum(value for _, value in arcs)
                if total == 0:
                    first += alpha / len(nodes) ** 2
                else:
                    for target, value in arcs:
                        first[nodes.index(target)] += (
                            alpha * value / (len(nodes) * total)
                        )
            single = eg.pagerank(g, alpha=alpha, weight=weight, max_iter=1, tol=0)
            np.testing.assert_allclose(list(single.values()), first, rtol=0, atol=1e-14)
            assert eg.gpu.last_execution()["backend"] == "cooperative"
    finally:
        eg.gpu.disable()


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=pytest.mark.gpu)])
@pytest.mark.parametrize("scale", [1e-16, np.nextafter(0.0, 1.0), np.finfo(float).max])
def test_pagerank_preserves_weight_scale(monkeypatch, gpu, scale):
    import easygraph as eg

    nx = pytest.importorskip("networkx")
    if gpu:
        cp = pytest.importorskip("cupy")
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip("requires one CUDA device")
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip("requires a CUDA driver")
        eg.gpu.enable(devices=(0,))
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
        eg.gpu.disable()
    try:
        g, unit = eg.DiGraph(), nx.DiGraph()
        for graph, value in ((g, float(scale)), (unit, 1.0)):
            graph.add_edge("start", "end", cost=value)
            graph.add_edge("start", "start", cost=value)
            graph.add_edge("zero", "start", cost=0.0)
            graph.add_node("isolate")
        expected = nx.pagerank(unit, weight="cost", tol=1e-14)
        nodes = tuple(g.nodes)
        for kwargs in ({}, {"tol": 1e-13, "max_iter": 300}):
            actual = eg.pagerank(g, weight="cost", **kwargs)
            np.testing.assert_allclose(
                [actual[v] for v in nodes],
                [expected[v] for v in nodes],
                rtol=0,
                atol=1e-6 if not kwargs else 1e-12,
            )
            if gpu:
                assert eg.gpu.last_execution()["backend"] == "cooperative"
    finally:
        eg.gpu.disable()


@pytest.mark.parametrize(
    "count",
    [0, pytest.param(1, marks=pytest.mark.gpu), pytest.param(2, marks=pytest.mark.gpu)],
)
def test_implicit_rank_tolerance_is_global_and_periodic_walks_converge(
    count, monkeypatch
):
    from contextlib import nullcontext

    import easygraph as eg

    for name in ("EASYGRAPH_CPU_PR_TOL", "EASYGRAPH_CPU_PR_MAX_ITER"):
        monkeypatch.delenv(name, raising=False)
    if count:
        cp = pytest.importorskip("cupy")
        try:
            if cp.cuda.runtime.getDeviceCount() < count:
                pytest.skip("insufficient visible devices")
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip("no CUDA driver")
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
    eg.gpu.disable()
    graph = eg.DiGraph()
    graph.add_edges_from([(0, 1), (0, 2), (1, 0), (2, 0)])
    compact = eg.gpu.from_csr([0, 2, 3, 4], [1, 2, 0, 0])
    n = 35001
    # Only one non-uniform connected triple, 1/11667 of the total mass.
    # A per-node default of 1e-6 would accept its first iterate.
    u = np.arange(n)
    offsets = np.r_[0, u + 2]
    indices = np.r_[1, 2, 0, 0, u[3:]]
    mostly_loops = eg.gpu.from_csr(offsets, indices)
    devices = tuple(range(count))

    def run_rank(g, alpha):
        step = g.run([("pr", dict(alpha=alpha))]).steps[0]
        assert step.backend == ("cooperative" if count else "default")
        assert step.devices == devices
        return step.value

    with eg.gpu.use(devices=devices) if count else nullcontext():
        for alpha in [0.99999, 1.0, 0.85]:
            center = (alpha + (1 - alpha) / 3) / (1 + alpha)
            expected = [center, (1 - center) / 2, (1 - center) / 2]
            direct = eg.pagerank(graph, alpha=alpha)
            if count:
                assert eg.gpu.last_execution()["backend"] == "cooperative"
            for result in (list(direct.values()), run_rank(compact, alpha)):
                np.testing.assert_allclose(result, expected, rtol=0, atol=2e-12)
            np.testing.assert_allclose(
                list(eg.pagerank(graph, alpha=alpha, tol=0, max_iter=1).values()),
                [(1 + alpha) / 3, (2 - alpha) / 6, (2 - alpha) / 6],
                rtol=0,
                atol=1e-14,
            )
        for alpha in (0.85, 0.99999, 0.85):
            y = run_rank(mostly_loops, alpha)
            assert y[0] == pytest.approx((1 + 2 * alpha) / (n * (1 + alpha)), abs=1e-12)
            if count:
                assert eg.gpu.last_execution()["backend"] == "cooperative"
        with pytest.raises(ValueError):
            eg.pagerank(graph, alpha=1.01)
        with pytest.raises(ValueError):
            compact.run([("pr", dict(tol=float("nan")))])


@pytest.mark.gpu
def test_rank_preloads_one_path_column_on_a_nonblocking_stream(monkeypatch):
    cp = pytest.importorskip("cupy")
    import os

    import easygraph as eg

    from easygraph.gpu import _frontier
    from easygraph.gpu._cooperative_cuda import cooperative_blocks

    devices = tuple(
        d.id
        for d in eg.gpu.info().devices
        if d.supported and (d.idle or d.context_active)
    )
    if not devices or not cooperative_blocks(os.getpid(), devices[0]):
        pytest.skip("Requires a compatible GPU with cooperative launch")
    d = devices[0]
    graph = eg.gpu.from_csr([0, 2, 3, 4, 4], [1, 3, 2, 3], [2.5, 17, 1, 5])
    byte_graph = eg.gpu.from_csr(
        [0, 2, 3, 4, 4], [1, 3, 2, 3], np.array([2, 17, 1, 5], dtype="u1")
    )
    monkeypatch.setattr(_frontier, "_PRELOAD_BYTES", 1)
    original = _frontier.upload_vector

    def execute(g, expected, *, prefetched=None, pressure=False, **options):
        uploads = []

        def copy(values, dtype=None):
            if values is g._weight:
                ptr = cp.cuda.get_current_stream().ptr
                uploads.append(ptr)
                if pressure and ptr != stream.ptr:
                    raise MemoryError("test allocation pressure")
            return original(values, dtype)

        monkeypatch.setattr(_frontier, "upload_vector", copy)
        result = g.run("w1", source=0, devices=[d], output="array", **options)
        assert all(
            s.backend == "cooperative" and s.devices == (d,) for s in result.steps
        )
        assert result.steps[0].rank_prefetched_bytes == prefetched
        paths = [s.value for s in result.steps if s.operation == "sssp"]
        assert len(paths) == 2
        for path in paths:
            np.testing.assert_array_equal(path, [expected])
        return uploads

    with cp.cuda.Device(d), cp.cuda.Stream(non_blocking=True) as stream:
        expected = [0, 2, 3, 8]
        uploads = execute(byte_graph, expected, prefetched=byte_graph._weight.nbytes)
        assert len(uploads) == 1 and uploads[0] not in (0, stream.ptr)
        assert execute(byte_graph, expected, cache_bytes=0) == [stream.ptr, stream.ptr]
        assert execute(graph, [0, 2.5, 3.5, 8.5]) == [stream.ptr]
        # Simulate a failed optional allocation. A fresh synchronous upload
        # must still be possible when the shortest path actually runs.
        uploads = execute(byte_graph, expected, pressure=True)
        assert len(uploads) == 2 and uploads[0] not in (0, stream.ptr)
        assert uploads[1] == stream.ptr


def test_projection_uses_one_affine_fit_for_all_shards_and_declines_flat_samples():
    from easygraph.gpu._rank_projection import _coefficients
    from easygraph.gpu._rank_projection import _mass
    from easygraph.gpu._rank_projection import depth

    d = np.array([[1.0, 2.0, 4.0, 6.0], [2.0, 4.0, -1.0, 8.0], [3.0, 1.0, 6.0, 7.0]])
    c = _coefficients((d[:, :2], d[:, 2:]))
    np.testing.assert_allclose(c, _coefficients((d,)))
    assert c.sum() == pytest.approx(1.0)
    assert np.linalg.norm(c @ d) < np.linalg.norm(d[-1])
    assert _mass(c, [0.1, 0.1, 0.1]) == 0.1
    assert _coefficients((np.zeros((6, 8)),)) is None
    assert _mass(None, [0.2, 0.5]) == 0.5
    assert depth(2 << 20, 40 << 20, 0.85, 1.0e-6, 200) > 0
    assert not depth(100, 500, 0.85, 1.0e-6, 200)
    # Moderate byte walks have normalized source vectors. A folded
    # per-edge probability table has a different shape and cannot be used.
    assert not depth(1 << 20, (4 << 20) - 1, 0.85, 1.0e-6, 200, True)
    assert not depth(2 << 20, 6 << 20, 0.85, 1.0e-6, 200, True)
    assert depth(1 << 20, 4 << 20, 0.85, 1.0e-6, 200, True) == 10
    brief = (900000, 4500000, 0.85, 1.0e-6, 200, True)
    assert not depth(*brief)
    assert depth(*brief, staged_costs=True) == 8
    assert not depth(900000, 6000000, 0.85, 1.0e-6, 200, True, True)
    assert not depth(1 << 20, 4 << 20, 0.85, 1.0e-6, 200)
    assert not depth(2 << 20, 40 << 20, 0.85, 0.0, 200)
    assert not depth(2 << 20, 40 << 20, 0.85, 1.0e-6, 2)
    assert depth(16 << 20, 140 << 20, 0.85, 1.0e-13, 250) > 0
    assert _coefficients((np.full((6, 8), np.inf),)) is None
    assert _coefficients((np.full((6, 8), np.nan),)) is None


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1, 2])
def test_projection_certifies_full_graph_even_with_biased_sample_or_low_memory(
    width, monkeypatch
):
    cp = pytest.importorskip("cupy")
    sp = pytest.importorskip("scipy.sparse")
    import easygraph as eg

    from easygraph.gpu import _rank_projection as projection

    devices = tuple(
        d.id
        for d in eg.gpu.info().devices
        if d.supported and (d.idle or d.context_active)
    )[:width]
    if len(devices) < width:
        pytest.skip("Requires the selected GPUs")
    n = (1 << 18) + 17
    # Every 41st vertex is a sink. Keep some very local rows and some
    # with remote sources so both halves affect the extrapolation.
    sources = np.arange(n, dtype=np.int32)
    degree = np.where(sources % 41 == 0, 0, 8).astype(np.int32)
    offsets = np.empty(n + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(degree, out=offsets[1:])
    src = sources[degree > 0]
    dest = (src[:, None] * 17 + np.arange(8, dtype=np.int32) * 23 + 5) % n
    dest[::3] = (src[::3, None] // 2 + np.arange(8, dtype=np.int32)) % n
    dest = np.sort(dest, axis=1).ravel()
    graph = eg.gpu.from_csr(offsets, dest)
    transition = sp.csr_matrix(
        (np.full(len(dest), 1.0 / 8), dest, offsets), shape=(n, n)
    ).T
    monkeypatch.setattr(projection, "depth", lambda *a: 6)
    called = []
    original = projection._coefficients

    def check(samples):
        sample = tuple(samples)
        assert all(x.shape[0] == 6 for x in sample)
        called.append(len(sample))
        return original(sample)

    monkeypatch.setattr(projection, "_coefficients", check)

    def execute():
        run = graph.run(
            [("pr", dict(tol=1.0e-8 / n, max_iter=200))],
            devices=devices,
            output="array",
        )
        assert run.steps[0].backend == "cooperative"
        assert run.steps[0].solver in {"power", "projected power"}
        x = run.last("pr")
        following = 0.85 * (transition @ x) + (0.15 + 0.85 * x[degree == 0].sum()) / n
        assert np.isfinite(x).all() and x.min() >= 0
        assert abs(x.sum() - 1) < 1.0e-12
        assert np.abs(following - x).sum() < 1.0e-8
        return x

    with cp.cuda.Device(devices[0]), cp.cuda.Stream(non_blocking=True):
        first = execute()
        assert called and set(called) == {width}
        # A sample with no signal must fall back to unmodified sweeps.
        monkeypatch.setattr(projection, "_coefficients", lambda _: None)
        ordinary = execute()

        # Exercise the actual allocation failure even if the previous
        # signal-free call elected plain power for the rest of its scope.
        attempts = []
        monkeypatch.setattr(projection, "eligible", lambda *a: True)

        def pressure(*a, **kw):
            attempts.append(1)
            raise MemoryError("optional history does not fit")

        monkeypatch.setattr(projection, "Window", pressure)
        fallback = execute()
        assert attempts == [1]
    assert np.abs(first - ordinary).sum() < 2.0e-7
    np.testing.assert_allclose(fallback, ordinary, rtol=1.0e-10, atol=1.0e-14)


def test_low_gain_rank_estimate_stops_sampling_and_keeps_history_bounded():
    from types import SimpleNamespace

    from easygraph.gpu import _rank_projection as projection

    # Every column is identical. There is no prospect of reducing the
    # sample residual by an affine combination.
    window = SimpleNamespace(host=np.ones((6, 4096)))
    restart = projection.Restart(1000000, 1.0e-6)
    assert restart.fit((window,)) is None and not restart.enabled
    assert restart.fit((None,)) is None

    records = []
    graph = SimpleNamespace(host_cache=lambda *a, **kw: records)
    for i in range(6):
        args = (graph, 2, 0.85, 1e-6, 180 + i, 6)
        restart.finish(*args)
        assert not projection.eligible(*args)
    assert len(records) == 4
    assert projection.eligible(graph, 2, 0.85, 1.0e-6, 180, 6)
    assert projection.eligible(graph, 1, 0.85, 1.0e-6, 185, 6)
