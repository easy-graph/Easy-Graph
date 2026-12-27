"""Full-operator checks for staged PageRank with feedback and FP64 cutover."""

from contextlib import ExitStack

import numpy as np
import pytest

import easygraph as eg


def test_rank_precision_is_scoped_even_on_validation_failure():
    from easygraph.gpu import _cooperative as engine

    with eg.gpu.use(devices=(0,), rank_precision="fp64"):
        outer = engine.current()
        assert engine._rank_precision.get() == "fp64"
        with pytest.raises(ValueError, match="rank_precision"):
            with eg.gpu.use(rank_precision="fp16"):
                pytest.fail("invalid precision accepted")
        assert engine.current() is outer
        assert engine._rank_precision.get() == "fp64"
    assert engine._rank_precision.get() == "auto"


def test_normalization_bounds_both_the_returned_power_step_and_its_input():
    from easygraph.gpu._rank_output import safe_norm

    # A good looking residual can become unacceptable after normalization.
    assert safe_norm(1.0, 0.85, 0.9e-7, 1e-7)
    assert not safe_norm(1.0, 0.85, 0.9e-7, 1e-7, previous=True)
    assert not safe_norm(1.0 + 4e-7, 0.85, 0.9e-7, 1e-7)
    for s in (0.0, -1.0, float("nan"), float("inf")):
        assert not safe_norm(s, 0.85, 0.0, 1e-7)


def _pair():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 2:
            pytest.skip("requires two visible CUDA devices")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    return cp


def _matrix(route):
    sp = pytest.importorskip("scipy.sparse")
    n = (1 << 18) + 22
    half = n // 2
    src = np.arange(n, dtype=np.int32)
    src = src[src % 43 != 0]  # include both dangling and high-degree rows
    offsets = np.arange(8, dtype=np.int32)
    dst = (src[:, None] * 7 + offsets + 5) % half + (src[:, None] // half) * half
    ix = src[:, None]
    cross = (ix + 3 * offsets + 1) % half + (1 - ix // half) * half
    dst[src < half, -1] = cross[src < half, -1]
    if route != "one_way":
        mask = (src >= half) & (src % 19 == 0)
        dst[mask, -1] = cross[mask, -1]
    dst[::251, 0] = (src[::251] // half) * half
    graph = sp.csr_matrix(
        (np.ones(dst.size), (np.repeat(src, 8), dst.ravel())), shape=(n, n)
    )
    degree = np.diff(graph.indptr)
    g = eg.gpu.from_csr(graph.indptr, graph.indices)
    graph.data /= np.repeat(degree, degree)
    return g, graph.T, degree == 0


@pytest.mark.gpu
@pytest.mark.parametrize(
    "route", ["one_way", "mixed", "pinned", "short_exact", "memory", "float", "shifted"]
)
def test_full_precision_cutover_on_custom_streams(monkeypatch, route):
    cp = _pair()
    from easygraph.gpu import _cooperative_cuda as cuda
    from easygraph.gpu import _rank_delta as delta
    from easygraph.gpu import _rank_exchange as exchange
    from easygraph.gpu import _rank_projection as projection

    g, matrix, dangling = _matrix(route)
    n = matrix.shape[0]
    monkeypatch.setattr(exchange, "can_read_peers", lambda *args: False)
    monkeypatch.setattr(exchange, "_ASYNC_MIN_BYTES", 0)
    monkeypatch.setattr(delta, "_MIN_VALUES", n // 10 if route == "short_exact" else 0)
    monkeypatch.setattr(projection, "depth", lambda *args: 6)
    attempts, direct, sent = [], [], []
    original = cp.cuda.runtime.memcpyPeerAsync
    submit = exchange._Transfer.submit

    def move(dst, d, src, s, size, stream):
        attempts.append((s, d))
        if route == "mixed" and mode == "auto" and len(attempts) == 1:
            raise cp.cuda.runtime.CUDARuntimeError(217)
        if route == "pinned":
            raise cp.cuda.runtime.CUDARuntimeError(801 if s else 711)
        result = original(dst, d, src, s, size, stream)
        direct.append(((s, d), size))
        return result

    def observe(transfer, parity, delta=None):
        with monkeypatch.context() as patch:
            patch.setattr(cp.cuda.runtime, "memcpyPeerAsync", move)
            submit(transfer, parity, delta)
        # A pinned relay still carries just one logical payload.
        raw = transfer.sources[parity]
        packed = delta is not None and delta.packed[parity]
        payload = delta.out[parity] if packed else raw
        assert payload.nbytes == raw.size * (2 if packed else 8)
        link = (transfer.src, transfer.dest)
        sent.append((link, payload.nbytes, raw.nbytes, transfer.host is not None))

    if route == "memory":

        def pressure(*a, **kw):
            raise MemoryError("no feedback buffer")

        monkeypatch.setattr(delta, "_Codec", pressure)
    monkeypatch.setattr(exchange._Transfer, "submit", observe)
    tolerance = 1.0e-9
    l2 = 4 << 20
    if route in ("float", "shifted"):
        tolerance = 1.0e-6 if route == "float" else 1.0e-13
        l2 = 4096
    monkeypatch.setattr(cuda, "l2_capacity", lambda d: l2)
    job = [("pr", dict(alpha=0.85, tol=tolerance / n, max_iter=240))]
    outputs = []
    with ExitStack() as streams, eg.gpu.use(devices=(1, 0), rank_precision="fp64"):
        for d in (1, 0):
            streams.enter_context(cp.cuda.Device(d))
            streams.enter_context(cp.cuda.Stream(non_blocking=True))
        for mode in (None, "auto", None):
            attempts.clear()
            direct.clear()
            sent.clear()
            step = g.run(job, rank_precision=mode).steps[0]
            assert step.backend == "cooperative"
            assert step.devices == (1, 0)
            links = {(1, 0)} if route == "one_way" else {(1, 0), (0, 1)}
            assert {link for link, *_ in sent} == links
            assert direct == [(link, size) for link, size, _, host in sent if not host]
            for link in links:
                host = [pinned for path, _, _, pinned in sent if path == link]
                # A failed peer copy switches only that link to pinned slots.
                assert host == sorted(host)
                assert attempts.count(link) == host.count(False) + int(any(host))
                if route == "pinned" or (
                    route == "mixed" and mode == "auto" and link == attempts[0]
                ):
                    assert len(host) > 1 and all(host)
            assert step.rank_sweeps > 1 and step.rank_staged_bytes > 0
            assert sum(size for _, size, _, _ in sent) == step.rank_staged_bytes
            assert (
                sum(full - size for _, size, full, _ in sent) == step.rank_saved_bytes
            )
            if mode == "auto" and route != "memory":
                if route in ("float", "shifted"):
                    assert 0 < step.rank_float_steps < step.rank_sweeps
                else:
                    assert not step.rank_float_steps
                assert 0 < step.rank_delta_steps < step.rank_sweeps
                assert step.rank_saved_bytes > 0
            else:
                assert step.rank_saved_bytes == step.rank_delta_steps == 0
            x = step.value
            assert x.dtype == np.float64 and np.min(x) >= 0
            assert abs(x.sum() - 1.0) < 1e-12
            y = 0.85 * (matrix @ x) + (0.15 + 0.85 * x[dangling].sum()) / n
            assert np.abs(y - x).sum() < tolerance
            outputs.append(x)
    np.testing.assert_allclose(outputs[0], outputs[2], rtol=1e-12, atol=1e-15)
    assert np.abs(outputs[0] - outputs[1]).sum() < 2 * tolerance / 0.15


@pytest.mark.gpu
@pytest.mark.parametrize("uniform", [True, False])
def test_preliminary_gather_always_restarts_in_double(monkeypatch, uniform):
    cp = pytest.importorskip("cupy")
    sp = pytest.importorskip("scipy.sparse")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("requires a visible CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    from easygraph.gpu import _cooperative_cuda as cuda
    from easygraph.gpu import _rank_projection as projection

    monkeypatch.setattr(projection, "depth", lambda *a: 6)
    monkeypatch.setattr(cuda, "l2_capacity", lambda d: 4096)
    n = (1 << 20) + 19
    ptr = np.arange(n + 1, dtype="i4") * 8
    src = np.arange(n, dtype="i4")
    dst = (src[:, None] + np.arange(1, 9, dtype="i4")) % n
    if not uniform:
        dst[::3] = (src[::3, None] // 2 + np.arange(8, dtype="i4")) % n
        dst[73:-16:73, 0] = 0
    dst.sort(axis=1)
    dst = dst.ravel()
    g = eg.gpu.from_csr(ptr, dst)
    transition = sp.csr_matrix((np.full(len(dst), 0.125), dst, ptr), shape=(n, n)).T
    with cp.cuda.Device(0), cp.cuda.Stream(non_blocking=True):
        for policy, tolerance in [
            ("auto", 1.0e-6),
            ("fp64", 1.0e-6),
            ("auto", 1.0e-13),
            ("fp64", 1.0e-13),
        ]:
            run = g.run(
                [("pr", dict(tol=tolerance / n, max_iter=240))],
                devices=(0,),
                rank_precision=policy,
            )
            step = run.steps[0]
            assert step.backend == "cooperative" and step.rank_sweeps
            if policy == "auto" and (not uniform or tolerance >= 1.0e-7):
                assert 0 < step.rank_float_steps < step.rank_sweeps
            else:
                assert not step.rank_float_steps
            x = step.value
            assert (
                x.dtype == np.float64 and x.min() >= 0 and abs(x.sum() - 1.0) < 1.0e-12
            )
            assert np.abs(x - (0.85 * (transition @ x) + 0.15 / n)).sum() < tolerance


@pytest.mark.gpu
@pytest.mark.parametrize("width,async_copy", [(1, False), (2, False), (2, True)])
def test_grouped_sources_leave_destinations_routes_and_results_in_original_order(
    monkeypatch, width, async_copy
):
    cp = pytest.importorskip("cupy")
    sp = pytest.importorskip("scipy.sparse")
    try:
        if cp.cuda.runtime.getDeviceCount() < width:
            pytest.skip("requires the requested number of CUDA devices")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    from easygraph.gpu import _cooperative_cuda as cuda
    from easygraph.gpu import _rank_delta as delta
    from easygraph.gpu import _rank_exchange as exchange
    from easygraph.gpu import _rank_locality as locality
    from easygraph.gpu import _rank_projection as projection

    half = (1 << 19) + 13
    n = 2 * half
    vertex = np.arange(n, dtype="i4")
    # A fifth of the sources supply most arcs. Most vertices are read
    # only on their home device. Others send to both partitions.
    degree = np.where(vertex % 23 == 0, 0, np.where(vertex % 5 == 0, 48, 4)).astype(
        "i4"
    )
    ptr = np.empty(n + 1, dtype="i4")
    ptr[0] = 0
    np.cumsum(degree, out=ptr[1:])
    src = np.repeat(vertex, degree)
    col = (src * 11 + np.arange(len(src), dtype="i4") - ptr[src]) % half + (
        src // half
    ) * half
    cross = (vertex % 43 == 0) & (degree > 0)
    col[ptr[cross.nonzero()[0]]] = (vertex[cross] + half) % n
    del src
    matrix = sp.csr_matrix((np.ones(len(col)), col, ptr), shape=(n, n))
    matrix.sort_indices()
    graph = eg.gpu.from_csr(matrix.indptr, matrix.indices)
    matrix.data /= np.repeat(degree, degree)
    transition = matrix.T
    monkeypatch.setattr(projection, "depth", lambda *args: 6)
    monkeypatch.setattr(exchange, "can_read_peers", lambda *args: False)
    monkeypatch.setattr(exchange, "_ASYNC_MIN_BYTES", 0 if async_copy else 1 << 20)
    monkeypatch.setattr(delta, "_MIN_VALUES", 0)
    monkeypatch.setattr(cuda, "l2_capacity", lambda d: n * 3 // 2)
    calls = []
    order = locality.order

    def observed(rows, cut):
        calls.append(cp.cuda.Device().id)
        assert cut == 48
        return order(rows, cut)

    monkeypatch.setattr(locality, "order", observed)
    devices = tuple(reversed(range(width)))
    with ExitStack() as streams, eg.gpu.use(devices=devices, cache_bytes=512 << 20):
        for d in devices:
            streams.enter_context(cp.cuda.Device(d))
            streams.enter_context(cp.cuda.Stream(non_blocking=True))
        plan = [("pr", {"tol": 1e-6 / n, "max_iter": 240})]
        warmed = eg.gpu.preload(graph, plan, output="array")
        assert warmed.devices == (devices,) and warmed.retained_bytes > 0
        assert sorted(calls) == list(range(width))
        outputs = []
        for mode, tol in (
            ("auto", 1e-6),
            ("fp64", 1e-10),
            ("auto", 1e-6),
            ("fp64", 1e-10),
        ):
            step = graph.run(
                [("pr", dict(tol=tol / n, max_iter=240))], rank_precision=mode
            ).steps[0]
            assert step.devices == devices and step.backend == "cooperative"
            if not outputs:
                if width == 1 or async_copy:
                    assert 0 < step.rank_float_steps < step.rank_sweeps
                else:
                    assert step.rank_float_steps == step.rank_saved_bytes == 0
            x = step.value
            assert x.min() >= 0 and abs(x.sum() - 1.0) < 1.0e-12
            y = 0.85 * (transition @ x) + (0.15 + 0.85 * x[degree == 0].sum()) / n
            assert np.abs(x - y).sum() < tol
            outputs.append(x)
    assert sorted(calls) == list(range(width))
    for x in outputs[::2]:
        assert np.abs(x - outputs[-1]).sum() < 1.01e-6 / 0.15


@pytest.mark.gpu
def test_sorted_row_routes_have_exact_tail_bits_and_integer_cut_boundaries():
    cp = pytest.importorskip("cupy")
    from easygraph.gpu import _rank_exchange as exchange

    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("requires a visible CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("requires a CUDA driver")
    # Include empty rows, hits on both boundaries, mixed rows, an interior
    # shard and a last partial warp. A local source must never be requested.
    n = 525
    cases = ([], [0], [224], [225, 413], [414], [101, 420], [0, 225, 414], [n - 1])
    rows = [cases[i % len(cases)] for i in range(n)]
    ptr = np.array([0] + [len(row) for row in rows], dtype="i4").cumsum(dtype="i4")
    col = np.array([v for row in rows for v in row], dtype="i4")
    with cp.cuda.Stream(non_blocking=True):
        data = cp.asarray(ptr), cp.asarray(col)
        for lo, hi in ((0, 225), (225, 414), (414, n), (0, n)):
            expected = [
                u
                for u, row in enumerate(rows)
                if not lo <= u < hi and any(lo <= v < hi for v in row)
            ]
            bits = exchange._crosses(data, n, lo, hi)
            prefix = exchange._prefix(bits)
            count = int(prefix[-1])
            assert count == len(expected)
            if count:
                np.testing.assert_array_equal(
                    exchange._enumerate(bits, prefix, n, count), expected
                )


@pytest.mark.gpu
@pytest.mark.parametrize("force_copy", [False, True])
def test_byte_rank_staged_window_with_full_width_validation(monkeypatch, force_copy):
    """A full cut can use deltas, but the result must pass the original FP64 walk."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 2:
            pytest.skip("two CUDA devices required")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    from scipy.sparse import csr_matrix

    from easygraph.gpu import _cooperative_rank as ranks
    from easygraph.gpu import _rank_exchange as exchange

    monkeypatch.setattr(ranks, "can_read_peers", lambda *args: False)
    monkeypatch.setattr(exchange, "can_read_peers", lambda *args: False)
    copies = []
    if force_copy:
        monkeypatch.setattr(exchange, "_mapped", lambda *args, **kw: None)
        send = exchange._send

        def observe(data, host, stream):
            if host.nbytes == 16:
                copies.append(cp.cuda.Device().id)
            send(data, host, stream)

        monkeypatch.setattr(exchange, "_send", observe)

    n = (1 << 20) - 18
    src = np.arange(n, dtype=np.int32)
    offset = np.array([1, 93, 9897, n // 3, n // 2], dtype=np.int32)
    dst = (src[:, None] + offset) % n
    dst.sort(axis=1)
    col = dst.ravel()
    ptr = np.arange(n + 1, dtype=np.int32) * 5
    cost = np.random.default_rng(2901).integers(0, 256, size=5 * n, dtype=np.uint8)
    cost.reshape(-1, 5)[::491] = 0
    graph = eg.gpu.from_csr(ptr, col, cost)
    a = csr_matrix((cost.astype(np.float64), col, ptr), shape=(n, n))
    scale = np.asarray(a.sum(axis=1)).ravel()
    empty = scale == 0
    scale[empty] = 1.0
    with eg.gpu.use(devices=[1, 0]):
        for mode in ("auto", "fp64"):
            step = graph.run(
                [("pr", dict(weight="weight", tol=1e-6 / n, max_iter=200))],
                rank_precision=mode,
            ).steps[0]
            assert step.backend == "cooperative" and tuple(step.devices) == (1, 0)
            rank = step.value
            y = (0.15 + 0.85 * rank[empty].sum()) / n + 0.85 * (a.T @ (rank / scale))
            assert np.all(rank >= 0) and abs(rank.sum() - 1.0) < 1.0e-12
            assert np.abs(y - rank).sum() <= 1.00001e-6
            if mode == "auto":
                assert step.rank_saved_bytes > 0
                assert 0 < step.rank_delta_steps < step.rank_sweeps
                if force_copy:
                    assert set(copies) == {0, 1}
            else:
                assert step.rank_saved_bytes == 0
