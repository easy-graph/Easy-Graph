"""Subsets retain complete normalizers and original order on asymmetric graphs."""

from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative_metrics as engine
from easygraph.gpu import _prepared_graph


@pytest.fixture
def build():
    native = _prepared_graph._native()
    if not hasattr(native, "_graph_selected_ties"):
        pytest.skip("requires the compiled CSR selector")
    return native._graph_selected_ties


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("weighted", [True, False])
def test_neighbor_slice_matches_full_projection(build, directed, weighted):
    ids = np.array([160, 129, 65, 0, 63, 128, 1], dtype="i8")
    for seed in range(10):
        n = 161
        rng = np.random.default_rng(731 + seed)
        data = rng.integers(1, 256, (n, n), dtype="u1")
        data[rng.random((n, n)) > 0.006] = 0
        data[0, 2] = data[2, 1] = data[1, 0] = 14
        # The only reciprocal pair of vertex 2 can reach beyond the slice.
        data[2, 65] = 1
        data[2, 72] = data[72, 2] = 255
        data[ids, 72] = data[72, ids] = 0
        data[ids, 87] = data[87, ids] = 0
        data[87, 2] = 253
        data[160, :] = data[:, 160] = 0
        np.fill_diagonal(data, 0)
        if not directed:
            data = np.maximum(data, data.T)
        # Isolates outside the active rows keep this a genuine small slice.
        a0, b0 = np.nonzero(data)
        indptr = np.r_[0, np.cumsum(np.bincount(a0, minlength=n * 8))]
        g = eg.gpu.from_csr(
            indptr.astype("i4"), b0.astype("i4"), data[a0, b0], directed=directed
        )
        key = "weight" if weighted else None
        request = SimpleNamespace(n=len(g), original=g, csr=g._csr, directed=directed)
        (row, col, ties, strength, peak), local = engine._slice_columns(
            request, key, ids
        )
        full = (data if weighted else data > 0).astype("f8")
        if directed:
            full += full.T.copy()
        keep = (full[ids] > 0).any(axis=0)
        keep[ids] = True
        vertices = np.flatnonzero(keep)
        expected = full[np.ix_(vertices, vertices)]
        a, b = np.nonzero(expected)
        np.testing.assert_array_equal(vertices[local], ids)
        np.testing.assert_array_equal(col, b)
        np.testing.assert_array_equal(np.diff(row), (expected != 0).sum(1))
        np.testing.assert_array_equal(ties, expected[a, b])
        np.testing.assert_array_equal(strength, full[vertices].sum(1))
        np.testing.assert_array_equal(peak, full[vertices].max(1))


def test_selected_tie_geometry_and_fallback(build):
    p = np.array([0, 1, 2, 2], dtype="i4")
    c = np.array([1, 2], dtype="i4")
    ids = np.array([1], dtype="i8")
    assert build(p, c, None, ids, True, 2) is None
    assert build(p, c, np.array([0, 2], dtype="u1"), ids, True, 3) is None
    assert build(p, np.array([0, 2], dtype="i4"), None, ids, True, 3) is None
    for ptr, index, weight, selected in (
        (p, c, np.array([1], dtype="u1"), ids),
        (p, c, np.ones(2), ids),
        (p, c, None, ids - 2),
        (p, c, None, ids + 2),
        (p, c, None, ids.astype("i4")),
        (p, c - 2, None, ids),
        (p, c + 2, None, ids),
        (np.array([0, 7, 1, 2], dtype="i4"), c, None, ids),
        (np.array([0, 2, 2, 2], dtype="i4"), c[::-1].copy(), None, ids),
    ):
        with pytest.raises(ValueError):
            build(ptr, index, weight, selected, True, 3)


def _hub():
    # Enough unused vertices for the eightfold subset threshold, without
    # allocating a square matrix.
    n = 66000
    data = np.zeros((742, 742), dtype="u1")
    data[1:483, 0] = data[0, 1:390] = 22
    data[45, 1:33] = 255
    data[170, 42:98] = 201
    data[91, 450:741] = 19
    data[33, 3] = data[3, 33] = 255
    data[2, 150] = 4
    data[1:412, 604] = 64
    data[7, 97] = 3
    a, b = np.nonzero(data)
    p = np.r_[0, np.cumsum(np.bincount(a, minlength=n))]
    return eg.gpu.from_csr(p.astype("i4"), b.astype("i4"), data[a, b])


def test_selective_reuse_and_external_weight_change(build):
    original = _hub()
    p = _prepared_graph.PreparedGraph(original, _prepared_graph.DeviceViews(1 << 20))
    view = _prepared_graph.RequestGraph(p, "weight")
    a = np.array([65999, 0, 150, 604], dtype="i8")
    b = a[::-1].copy()
    first = engine._selected_ties(view, "weight", a)
    assert first is not None and len(first[0][3]) < 1000
    assert first[0] is engine._selected_ties(view, "weight", a.copy())[0]
    reversed_batch = engine._selected_ties(view, "weight", b)
    assert reversed_batch[0] is first[0] and reversed_batch[2] == first[2]
    np.testing.assert_array_equal(reversed_batch[1], first[1][::-1])
    duplicate = engine._selected_ties(view, "weight", np.r_[a, b, b])
    assert duplicate[0] is first[0]
    np.testing.assert_array_equal(
        duplicate[1], np.r_[first[1], first[1][::-1], first[1][::-1]]
    )
    other = engine._selected_ties(view, "weight", a[1:])
    assert other[2] != first[2] and other[0] is not first[0]
    assert len(p._host) == 1
    ptr, centers, work = engine._tile_rows(first[0][0], first[1])
    assert ptr[0] == ptr[1] == 0 and ptr[2] > 1 and ptr[-1] == len(centers)
    assert work.shape == (5,) and (np.diff(work) > 0).all()
    original.update_weights([(91, 740, 251)])
    p.refresh()
    updated = engine._selected_ties(view, "weight", a)
    assert not np.array_equal(first[0][3], updated[0][3])
    original.update_weights([(91, 740, 0.25)])
    p.refresh()
    assert engine._selected_ties(view, "weight", a) is None


@pytest.mark.gpu
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("output", ["array", "cupy"])
def test_tiled_selection_with_nonlocal_alters(build, count, output, monkeypatch):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < count:
            pytest.skip("not enough devices")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA not available")
    g = _hub()
    devices = tuple(range(count))
    selected = [65999, 604, 2, 0, 45, 3, 7, 150, 44, 91]
    request = [
        ("ego_metrics", {"nodes": ids, "weight": key})
        for ids in [selected, selected[::-1], selected]
        for key in [None, "weight"]
    ]
    with monkeypatch.context() as m:
        # Compare with full output gathered by the test. It uses neither
        # the selector nor the selected-center tile kernel.
        m.setattr(engine, "_SLICE_MIN", 1 << 62)
        gold = g.run(
            [("ego_metrics", {"weight": k}) for k in (None, "weight")],
            devices=devices,
        ).steps
    with eg.gpu.use(devices=devices):
        result = g.run(request, output=output)
    for j, step in enumerate(result.steps):
        assert step.backend == "cooperative"
        assert step.solver == ("ego_neighborhood" if j < 2 else "ego_cached_slice")
        assert step.devices == devices
        expected = gold[j % 2].value[:, request[j][1]["nodes"]]
        value = step.value.get() if output == "cupy" else step.value
        np.testing.assert_allclose(
            value, expected, rtol=5e-12, atol=5e-12, equal_nan=True
        )


@pytest.mark.parametrize("incoming", [1, 32, 33, 208])
@pytest.mark.parametrize("weighted", [True, False])
def test_skewed_reverse_probe_and_exact_overflow(build, incoming, weighted):
    # Vertex 1 points to 513 neighbors outside the slice. The sole reciprocal
    # edge is last, past the capacity of the bounded sample on large cases.
    n = 165000
    src = [0] + [1] * 513 + list(range(2, 2 + incoming - 1)) + [1512]
    dst = [1] + list(range(1000, 1513)) + [1] * incoming
    r = np.r_[0, np.cumsum(np.bincount(src, minlength=n))].astype("i4")
    c = np.array(dst, dtype="i4")
    values = np.full(len(c), 3, "u1")
    values[-1] = values[513] = 255
    weights = values if weighted else None
    ids = np.array([0], "i8")
    ptr, col, costs, strength, peak, local = build(r, c, weights, ids, True, 4)
    np.testing.assert_array_equal(ptr, [0, 1, 1])
    np.testing.assert_array_equal(col, [1])
    np.testing.assert_array_equal(local, [0])
    np.testing.assert_array_equal(peak, [3, 510] if weighted else [1, 2])
    assert strength[1] == (values.sum() if weighted else len(c))
    if weighted:
        for offset in (1, 16, 17, 512, 513):
            low = values.copy()
            low[offset] = 0
            assert build(r, c, low, ids, True, 4) is None
            for v in (c[offset - 1] if offset > 1 else c[2], -1, n):
                wrong = c.copy()
                wrong[offset] = v
                with pytest.raises(ValueError):
                    build(r, wrong, None, ids, True, 4)


def test_aliases_in_the_filter_cannot_expand_the_result(build):
    n = 150000
    # Position 11 and position 11 + 2^17 share the same small filter bit.
    adjacent = np.arange(11 + (1 << 17), 11 + (1 << 17) + 62, dtype="i4")
    r = np.full(n + 1, len(adjacent), dtype="i4")
    r[0] = 0
    ptr, _, _, strength, _, _ = build(r, adjacent, None, np.array([11], "i8"), True, 1)
    np.testing.assert_array_equal(ptr, [0, 0])
    np.testing.assert_array_equal(strength, [0])


def test_conditional_plan_never_admits_full_projection(monkeypatch):
    import sys

    from dataclasses import replace

    from easygraph.gpu._inventory import Device
    from easygraph.gpu._inventory import Inventory
    from easygraph.gpu._planner import GraphProfile
    from easygraph.gpu._planner import _memory
    from easygraph.gpu._planner import _rank

    p = GraphProfile(
        42_000_000,
        1_460_000_000,
        1_460_000_000,
        True,
        35,
        2_700_000,
        4.2,
        0.065,
        8,
        4096,
        1,
        compact=True,
    )
    small = Device(
        0,
        "small",
        "a",
        "a",
        (8, 9),
        60,
        8 << 30,
        free_bytes=(8 << 30) - (128 << 20),
        utilization=0,
        compute_processes=0,
        supported=True,
    )
    inv = Inventory((small,), (), 1, "test", "test", True)
    assert not _rank(p, "ego_metrics", {}, inv).devices
    options = dict(nodes=list(range(256)), weight="weight")
    plan = _rank(p, "ego_metrics", options, inv)
    assert plan.devices == (0,) and plan.requires_neighborhood
    assert "checked before upload" in plan.reason
    limit = plan.candidates[0].memory_per_device
    assert (192 << 20) < limit < (512 << 20)
    tiny = replace(
        inv, devices=(replace(small, total_bytes=limit, free_bytes=limit - 1),)
    )
    assert not _rank(p, "ego_metrics", options, tiny).devices
    assert not _rank(replace(p, weight_bytes=8), "ego_metrics", options, inv).devices
    roomy = replace(small, id=1, total_bytes=96 << 30, free_bytes=92 << 30)
    mixed = Inventory((small, roomy), (), 2, "test", "test", True)
    plan = _rank(p, "ego_metrics", options, mixed)
    assert plan.devices == (1,) and not plan.requires_neighborhood
    assert plan.candidates[0].memory_per_device == _memory(
        p, "ego_metrics", 1, True, 256
    )
    # The only safe fallback after a conditional miss is the ordinary backend.
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace())
    monkeypatch.setattr(engine, "_selected_ties", lambda *a: None)
    monkeypatch.setattr(engine, "_mutual_view", lambda *a: pytest.fail("full upload"))
    graph = SimpleNamespace(index={0: 0}, compact=True, requires_neighborhood=True)
    with pytest.raises(engine.UnsupportedInput, match="neighborhood"):
        engine._ego("ego_metrics", graph, (0,), nodes=[0])
