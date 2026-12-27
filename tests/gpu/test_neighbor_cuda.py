"""Protect complete and selected structural-hole views across cache misses."""

from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative_metrics as metrics
from easygraph.gpu import _mutual_cuda
from easygraph.gpu import _selected_cuda
from easygraph.gpu._cooperative_cuda import UnsupportedInput
from easygraph.gpu._cooperative_cuda import dedicated_scratch
from easygraph.gpu._prepared_graph import PreparedGraph
from easygraph.gpu._prepared_graph import RequestGraph
from easygraph.gpu._retained_views import DeviceViews


def test_borrow_forward_is_atomic_and_never_reads_pending_costs():
    key = object()
    store = DeviceViews(1 << 20)
    row, col, weights = [
        SimpleNamespace(
            dtype=np.dtype("u1"),
            nbytes=512,
            data=SimpleNamespace(mem=SimpleNamespace(ptr=ptr, size=512)),
        )
        for ptr in (101, 102, 103)
    ]
    price = ("forward.weights", "u1", None)
    store.get(key, None, 1, "forward.i32", lambda: (row, col))
    assert store.borrow_forward(key, 1, weight="weight") is None
    assert store.hits == 0
    store.get(key, "weight", 1, price, lambda: weights)
    with store.request():
        assert store.borrow_forward(key, 0, weight="weight") is None
        assert store.borrow_forward(object(), 1, weight="weight") is None
        assert store.borrow_forward(key, 1, weight="weight") == (row, col, weights)
        assert store.hits == 2 and store.reused_bytes == 1536
        assert len(store.active) == 2
    edits = np.array([5, 11], dtype="i4")
    store.invalidate_weights(key, {"weight"}, {"weight": edits})
    assert store.borrow_forward(key, 1, weight="weight") is None
    assert store.borrow_forward(key, 1) == (row, col, None)
    assert len(store.pending) == 1

    def apply(target, positions):
        assert target is weights
        np.testing.assert_array_equal(positions, edits)
        return len(positions) * 5

    store.get(key, "weight", 1, price, lambda: pytest.fail("unexpected upload"), apply)
    assert store.borrow_forward(key, 1, weight="weight") == (row, col, weights)
    store.discard(key)
    assert store.borrow_forward(key, 1) is None
    assert not store.pending and store.bytes == 0


def test_conditional_slice_does_not_stage_or_reuse_a_full_view():
    class Conditional:
        original = object()
        directed = requires_neighborhood = True

        @property
        def storage(self):
            pytest.fail("conditional requests must not inspect full device views")

    assert _selected_cuda.resident(Conditional(), (0,), "weight", np.array([0])) is ...


def test_selected_slice_supports_storage_without_borrow_forward():
    request = SimpleNamespace(
        original=SimpleNamespace(_col=[1], _weight=np.array([2], dtype="u1")),
        n=2,
        directed=True,
        storage=object(),
    )
    assert _selected_cuda.resident(request, (0,), "weight", np.array([0])) is ...


def test_unsupported_weights_do_not_reach_device_projection(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("no projection allowed")

    monkeypatch.setattr(_mutual_cuda, "project", fail)
    g = SimpleNamespace(_weight=np.ones(3), _col=range(1 << 20))
    req = SimpleNamespace(
        original=g,
        n=3,
        directed=True,
        compact=True,
        storage=SimpleNamespace(borrow_forward=fail),
        device_cache=fail,
    )
    assert _mutual_cuda.resident(req, "weight", (0,), ("mutual", "weight")) == {}
    assert _selected_cuda.resident(req, (0,), "weight", np.array([0])) is ...
    g._weight = np.array([1, 0, 255], dtype="u1")
    g._range = (0, 255)
    with pytest.raises(UnsupportedInput):
        _mutual_cuda.resident(req, "weight", (0,), ("mutual", "weight"))


def cuda(count):
    cp = pytest.importorskip("cupy")
    devices = tuple(d.id for d in eg.gpu.info().devices if d.supported)[:count]
    if len(devices) < count:
        pytest.skip("insufficient compatible CUDA devices")
    return cp, devices


def require_projection(cp, weighted):
    cs = pytest.importorskip("cupy_backends.cuda.libs.cusparse")
    required = (
        "csr2cscEx2",
        "csr2cscEx2_bufferSize",
        "CUSPARSE_CSR2CSC_ALG1",
        "CUSPARSE_ACTION_SYMBOLIC",
        "CUSPARSE_ACTION_NUMERIC",
        "CUSPARSE_INDEX_BASE_ZERO",
    )
    if not all(hasattr(cs, name) for name in required):
        pytest.skip("cuSPARSE CSR conversion unavailable")
    if weighted and not hasattr(cp.cuda.runtime, "CUDA_R_8I"):
        pytest.skip("cuSPARSE byte conversion unavailable")


def _scratch_room(cp):
    # The pool limit and free bytes both belong to the current device.
    if not dedicated_scratch(cp):
        return 0
    free = cp.cuda.runtime.memGetInfo()[0]
    return free - max(256 << 20, free // 10)


def _checked_projection(cp, build, graph, device, weighted, wide=False):
    # Two CSR copies and a wide mutual view with at most two ties per arc.
    rows, arcs = graph.n + 1, len(graph.original._col)
    needed = 32 * rows + (22 if weighted else 18) * arcs
    with cp.cuda.Device(device):
        ready = _scratch_room(cp) >= needed
    view = build(graph, device, weighted, wide)
    assert (view is not None) == ready
    return view


def ring(size=65536):
    shifts = [1, 2, 3, 4, 5, 7, 9, 20, 50, 59, 121, 217, 503, 819, 2018, -1]
    row = np.arange(0, size * len(shifts) + 1, len(shifts), dtype="i4")
    col = (
        np.sort((np.arange(size)[:, None] + shifts) % size, axis=1).ravel().astype("i4")
    )
    rng = np.random.default_rng(831)
    weights = rng.integers(1, 256, size=len(col), dtype="u1")
    weights[0] = weights[row[1]] = 255
    return eg.gpu.from_csr(row, col, weights, directed=True)


@pytest.mark.gpu
@pytest.mark.parametrize("weighted", [False, True])
def test_device_projection_wide_columns_and_borrowed_subset(weighted):
    cp, devices = cuda(1)
    require_projection(cp, weighted)
    device = devices[0]
    g = ring(4097)
    store = DeviceViews(64 << 20)
    state = PreparedGraph(g, store)
    weight = "weight" if weighted else None
    req = RequestGraph(state, weight)
    ids = np.array([4096, 7, 0, 119, 3832], dtype="i8")
    expected = metrics._mutual_view(req, weight)
    with cp.cuda.Device(device):
        for wide in (False, True):
            view = _checked_projection(
                cp, _mutual_cuda.project, req, device, weighted, wide
            )
            if view is None:
                continue
            assert view[0].dtype == (cp.int64 if wide else cp.int32)
            assert len(view) == len(expected)
            for a, b in zip(view, expected):
                np.testing.assert_array_equal(a.get(), b)
        store.get(
            state.key,
            None,
            device,
            "forward.i32",
            lambda: (cp.asarray(g._row), cp.asarray(g._col)),
        )
        if weighted:
            store.get(
                state.key,
                weight,
                device,
                ("forward.weights", "u1", None),
                lambda: cp.asarray(g._weight),
            )
        slice_ready = _scratch_room(cp) >= (192 << 20) + 8 * (len(g) + 1)
        small = _selected_cuda.resident(req, devices, weight, ids)
        if not slice_ready:
            assert small is ...
            return
        assert small is not None and small is not ...
        assert req.solver == "ego_resident_slice"
        ptr, col, w, sums, peak, local = small
        sel = set(ids)
        for u in ids:
            sel.update(expected[1][expected[0][u] : expected[0][u + 1]])
        selected = np.array(sorted(sel))
        np.testing.assert_array_equal(selected[local], ids)
        np.testing.assert_array_equal(sums, expected[3][selected])
        np.testing.assert_array_equal(peak, expected[4][selected])
        for i, u in enumerate(selected):
            lo, hi = g._row[u : u + 2]
            mask = np.isin(g._col[lo:hi], selected)
            view = slice(ptr[i], ptr[i + 1])
            np.testing.assert_array_equal(selected[col[view]], g._col[lo:hi][mask])
            if weighted:
                np.testing.assert_array_equal(w[view], g._weight[lo:hi][mask])
        if weighted:
            g.update_weights([(0, 1, 2)])
            state.refresh()
            assert _selected_cuda.resident(req, devices, weight, ids) is ...


@pytest.mark.gpu
@pytest.mark.parametrize("count", [1, 2])
def test_partial_projection_mixed_devices_and_weight_edit(monkeypatch, count):
    cp, devices = cuda(count)
    require_projection(cp, True)
    g = ring()
    ids = [65535, 0, 12, 191, 127, 5000, 609, 19, 1, 3097]
    step = [("ego_metrics", {"nodes": ids, "weight": "weight"})]
    monkeypatch.setattr(metrics, "_SLICE_MIN", 1 << 62)
    build = _mutual_cuda.project
    with monkeypatch.context() as m:
        m.setattr(_mutual_cuda, "project", lambda *args: None)
        ref = g.run(step, devices=devices).steps[0]
        assert ref.backend == "cooperative" and ref.devices == devices
        assert ref.value.shape == (4, len(ids))
    seen = []

    def partial(graph, device, weighted):
        seen.append(device)
        if device != devices[0]:
            return None
        return _checked_projection(cp, build, graph, device, weighted)

    monkeypatch.setattr(_mutual_cuda, "project", partial)
    with eg.gpu.use(devices=devices, cache_bytes=128 << 20):
        first = g.run(step, cycles=2).steps
        assert tuple(seen) == devices
        assert len(first) == 2
        cache = eg.gpu.cache_info()
        assert set(cache["device_bytes"]) == set(devices)
        assert cache["hits"] >= count and cache["reused_bytes"] > 0
        for current in first:
            assert current.devices == devices and current.backend == "cooperative"
            np.testing.assert_allclose(
                current.value, ref.value, rtol=1e-12, atol=1e-12, equal_nan=True
            )
        g.update_weights([(0, 1, 1)])
        new = g.run(step).steps[0]
        assert tuple(seen) == devices * 2
        assert new.devices == devices and new.backend == "cooperative"
    with monkeypatch.context() as m:
        m.setattr(_mutual_cuda, "project", lambda *args: None)
        updated = g.run(step, devices=devices).steps[0]
    assert updated.devices == devices and updated.backend == "cooperative"
    assert not np.allclose(updated.value, ref.value, equal_nan=True)
    np.testing.assert_allclose(
        new.value, updated.value, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_caller_allocators_and_pool_limits_are_respected():
    limit = 0

    def get_limit():
        return limit

    pool = SimpleNamespace(malloc=object(), get_limit=get_limit)
    cp = SimpleNamespace(
        get_default_memory_pool=lambda: pool,
        cuda=SimpleNamespace(get_allocator=lambda: pool.malloc),
    )
    assert dedicated_scratch(cp)
    limit = 1 << 20
    assert not dedicated_scratch(cp)
    limit = 0
    cp.cuda.get_allocator = object
    assert not dedicated_scratch(cp)


@pytest.mark.gpu
@pytest.mark.parametrize("retain", [True, False])
def test_stage_reuses_exact_costs_and_patches_without_eviction(retain):
    cp, devices = cuda(1)
    device = devices[0]
    g = ring(4097)
    size = g._row.nbytes + g._col.nbytes + g._weight.nbytes
    store = DeviceViews(size if retain else size - 1)
    state = PreparedGraph(g, store)
    req = RequestGraph(state, "weight")
    with cp.cuda.Device(device), cp.cuda.using_allocator(None):
        with store.request():
            r, c, w = _selected_cuda._stage(req, device, "weight", None)
            np.testing.assert_array_equal(w.get(), g._weight)
            np.testing.assert_array_equal(r.get(), g._row)
            np.testing.assert_array_equal(c.get(), g._col)
        assert store.bytes == (size if retain else 0)
        g.update_weights([(0, 1, 1)])
        state.refresh()
        assert store.borrow_forward(state.key, device, weight="weight") is None
        with store.request():
            previous = store.borrow_topology(state.key, device, "forward.i32")
            r2, c2, w2 = _selected_cuda._stage(req, device, "weight", previous)
            assert (r is r2 and c is c2 and w is w2) is retain
            np.testing.assert_array_equal(w2.get(), g._weight)
            assert int(w2[0]) == 1
        assert store.patches == int(retain)
        assert store.bytes == (size if retain else 0) and store.evictions == 0
