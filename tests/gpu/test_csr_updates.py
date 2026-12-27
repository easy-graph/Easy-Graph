"""Bulk W2/Q3 edits, from column packing through native host commit."""

import sys

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu._native_run import _commit_batches


def graph(directed):
    # Nonempty rows inside long empty ranges, with both orientations and loops.
    row = np.r_[0, np.cumsum([4 if i in (7, 8, 15, 18) else 0 for i in range(25)])]
    col = np.tile([7, 8, 15, 18], 4)
    return eg.gpu.from_csr(row, col, np.ones(len(col), dtype="u1"), directed=directed)


def edits(n, dtype):
    rows = [(7, 15, 9), (7, 7, 8), (15, 18, 5), (8, 7, 0), (15, 7, 11)]
    return np.asarray((rows * n)[:n], dtype=dtype)


def check(graph, records, batch):
    expected = {}
    for u, v, value in records:
        expected[graph._position(u, v)] = float(value)
        if not graph.is_directed():
            expected[graph._position(v, u)] = float(value)
    pos, values = batch
    np.testing.assert_array_equal(pos, list(expected))
    np.testing.assert_array_equal(values, list(expected.values()))
    assert pos.dtype == np.int32 and values.dtype == np.float64


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("kind", ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8"])
def test_csr_edits_order_and_values(directed, kind):
    g = graph(directed)
    rows = edits(137, kind)
    misaligned = np.ndarray(
        rows.shape, dtype=kind, buffer=bytearray(rows.nbytes + 1), offset=1
    )
    misaligned[:] = rows
    for batch in (
        rows[:63],
        rows[:64],
        rows,
        rows[::-1],
        np.asfortranarray(rows),
        misaligned,
        rows.astype(">" + kind),
        rows.tolist(),
        list(map(tuple, rows)),
    ):
        check(g, batch, g._changes(batch))
    batch = [(u, v, np.float32(x + 0.25)) for u, v, x in rows]
    check(g, batch, g._changes(batch))
    assert g._mutation_generation == 0
    g.update_weights(rows)
    assert g._mutation_generation == 1
    assert g._weight[g._position(7, 7)] == 8
    assert g._weight[g._position(7, 15)] == 9
    assert g._weight[g._position(15, 7)] == (11 if directed else 9)


def test_batch_errors_are_atomic_and_preserve_vertex_types():
    g = graph(False)
    rows = edits(137, "i8")
    # A later valid edit to the same edge cannot hide a prior failure.
    for bad in ((-1, 7, 1), (7, 19, 1), (7, 25, 1), (7, 15, -1), (7, 15, 2**53)):
        a = rows.copy()
        a[0] = bad
        for sample in (a, list(map(tuple, a))):
            with pytest.raises(ValueError):
                g.update_weights(sample)
    too_big = rows.astype("u8")
    too_big[0, 2] = 2**64 - 1
    for sample in (too_big, list(map(tuple, too_big)), rows.astype("f8")):
        with pytest.raises(ValueError):
            g.update_weights(sample)
    for value in (np.nan, np.float32(np.inf), np.float64(-1)):
        with pytest.raises(ValueError):
            g.update_weights([(7, 15, value)] + rows.tolist())
    assert g._mutation_generation == 0
    np.testing.assert_array_equal(g._weight, 1)


def test_packed_array_has_its_own_storage_and_is_reusable(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.delenv("EASYGRAPH_ENABLE_GPU", raising=False)
    inputs = edits(135, ">i4")[::-1]
    batch = graph(False).weight_updates(*inputs.T)
    assert not np.shares_memory(inputs, batch)
    batch.flags.writeable = False
    inputs.fill(-1)
    for _ in range(2):
        g = graph(False)
        other = graph(True)
        result = eg.gpu.run(
            (g, other), "w2", source=7, cycles=1, output="array", updates=iter([batch])
        )
        assert [s.generation for s in result.steps] == [0, 1, 0, 1]
        expected = np.full((1, len(g)), np.inf)
        # Going through 8 costs 0 + 1, less than the updated direct edge.
        expected[0, [7, 8, 15, 18]] = [0, 0, 1, 1]
        for step in result.steps[1::2]:
            assert step.operation == "sssp" and step.graph_index == 0
            np.testing.assert_array_equal(step.value, expected)
        assert g._weight[g._position(7, 15)] == 9
        np.testing.assert_array_equal(other._weight, 1)


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("devices", [(3,), (4, 0, 6, 1, 2, 3, 5, 7)])
@pytest.mark.parametrize("partition", ["vertices", "work"])
@pytest.mark.parametrize("digest", ["flat", "overlay"])
def test_packed_updates_match_native_versions(directed, devices, partition, digest):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_CSRWeightBatch"):
        pytest.skip("Requires a build with CSR weight batches")
    g = graph(directed)
    p = g.prepare(devices=devices, partition=partition)
    changes = [
        g._changes(edits(135, "u4")),
        g._changes([]),
        g._changes([(7, 7, 0.125)]),
    ]
    prepared = _commit_batches(g, p, changes)
    base = p._native
    order = (7, 8, 15, 18)
    costs = np.ones((4, 4))

    def weights(snapshot):
        return np.concatenate(
            [
                snapshot.partition(rank)._column("weights", slice(None))
                for rank in range(snapshot.partition_count)
            ]
        )

    for i, (rows, packed) in enumerate(
        zip([edits(135, "u4").tolist(), [], [(7, 7, 0.125)]], prepared)
    ):
        assert isinstance(packed, cpp._CSRWeightBatch)
        last = {}
        for u, v, w in rows:
            key = (u, v) if directed else (min(u, v), max(u, v))
            last[key] = float(w)
        expected = p.updates([(*edge, w) for edge, w in last.items()])
        name = "snapshot" + str(i)
        commit = cpp.cpp_egmgpu_commit_weights_memory
        one = commit(base, name, expected, commit_digest=digest)
        two = commit(base, name, packed, commit_digest=digest)
        for key in (
            "view_signature",
            "weight_sha256",
            "requested_positions",
            "changed_positions",
        ):
            assert two[key] == one[key]
        np.testing.assert_array_equal(weights(base), costs.ravel())
        for u, v, w in rows:
            src, dst = order.index(u), order.index(v)
            costs[src, dst] = w
            if not directed:
                costs[dst, src] = w
        base = two["graph"]
        np.testing.assert_array_equal(weights(base), costs.ravel())
    np.testing.assert_array_equal(weights(p._native), 1)


def test_packed_updates_validate_at_commit():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_CSRWeightBatch"):
        pytest.skip("Requires a build with CSR weight batches")
    p = graph(True).prepare(devices=[0, 1])
    a, b = np.arange(2, dtype="i4"), np.ones(2, "f8")
    before = p._native.view_signature
    invalid = [
        (a[::-1], b),
        (a[:1], b),
        (a, b.reshape(-1, 1)),
        (a.astype("i8"), b),
        (a - 1, b),
        (a + 15, b),
        (a * 0, b),
        (a, b * np.nan),
        (a, -b),
        (a, b.astype("f4")),
    ]
    for pos, val in invalid:
        packed = cpp._CSRWeightBatch(pos, val)
        with pytest.raises(ValueError):
            cpp.cpp_egmgpu_commit_weights_memory(p._native, "v1", packed)
        assert p._native.view_signature == before
    batch = cpp._CSRWeightBatch(a, b)
    a[0] = -1
    with pytest.raises(ValueError):
        cpp.cpp_egmgpu_commit_weights_memory(p._native, "v1", batch)


def native_graph(n):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_CSRWeightBatch"):
        pytest.skip("Requires a build with CSR weight batches")
    graph = eg.gpu.from_csr(
        np.arange(n + 1, dtype="i4"),
        np.arange(n, dtype="i4"),
        np.ones(n, dtype="u1"),
    )
    return cpp, graph.prepare(devices=[0])._native


def test_overlay_growth_rewrite_and_exact_restoration(monkeypatch):
    monkeypatch.setenv("EGGPU_HOST_SNAPSHOT_STORAGE", "shared")
    monkeypatch.setenv("EGGPU_HOST_SPARSE_WEIGHTS", "1")
    n = 8192
    cpp, base = native_graph(n)

    def edit(parent, key, slots, value):
        return cpp.cpp_egmgpu_commit_weights_memory(
            parent,
            key,
            [(0, int(i), float(value)) for i in slots],
            commit_digest="overlay",
        )

    changed = range(n // 64)
    first = edit(base, "a", changed, 2)
    assert first["weight_overlay_identity_columns"] == 1
    assert first["weight_bytes_hashed"] == first["copied_array_payload_bytes"] == 0
    updated = edit(first["graph"], "b", changed, 3)
    assert updated["weight_overlay_identity_columns"] == 1
    assert updated["weight_overlay_bytes"] == len(changed) * 12
    recovered = edit(updated["graph"], "c", reversed(changed), 1)
    assert recovered["view_signature"] == base.view_signature
    assert recovered["weight_overlay_identity_columns"] == 0
    assert (
        recovered["weight_bytes_hashed"] == recovered["copied_array_payload_bytes"] == 0
    )
    # Both a single new slot beyond the cap and a large first packet go dense.
    full = edit(updated["graph"], "d", [n - 1], 3)
    direct = edit(base, "e", [*changed, n - 1], 3)
    assert direct["weight_bytes_hashed"] == full["weight_bytes_hashed"] == n * 8
    assert direct["view_signature"] == full["view_signature"]
    original = first["graph"].partition(0)._column("weights", slice(None))
    np.testing.assert_array_equal(original[: len(changed)], 2)
    np.testing.assert_array_equal(original[len(changed) :], 1)
    _, small = native_graph(n - 1)
    below = edit(small, "next", [0], 2)
    assert below["weight_bytes_hashed"] == 8 * (n - 1)


@pytest.mark.parametrize("order", ["sorted", "dense", "sparse", "cluster"])
def test_repeated_absolute_positions_rejected_before_commit(order):
    # These are direct native sets. CSR inputs resolve duplicate edges before
    # this point, whereas the lower-level protocol requires unique positions.
    k = 96
    n = 1 << 16
    cpp, g = native_graph(n)
    if order == "cluster":
        # Exercise the bounded-probe fallback with unequal keys.
        slots = [
            i
            for i in range(n)
            if (((i + 1) * 2654435769 & 0xFFFFFFFF) * (2 * k)) >> 32 == 0
        ][:k]
        assert len(slots) == k
    elif order == "dense":
        slots = list(range(n // 32))
    else:
        slots = list(range(k))
    if order != "sorted":
        slots.reverse()
    rows = [(0, x, 4.0) for x in slots]
    commit = cpp.cpp_egmgpu_commit_weights_memory
    result = commit(g, "new", rows)
    assert result["changed_positions"] == len(rows)
    for j in (1, len(rows) // 2, len(rows) - 1):
        repeated = rows.copy()
        repeated[j] = rows[0]
        with pytest.raises(ValueError, match="duplicate absolute-set position"):
            commit(g, "invalid", repeated)


def test_numpy_inputs_use_supported_native_layouts():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_batch_patch"):
        pytest.skip("Requires a build with CSR weight batches")
    g = graph(False)
    for dtype in ("i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8"):
        rows = edits(90, dtype)
        for a in (rows, list(map(tuple, rows))):
            pair = cpp._graph_batch_patch(g._row, g._col, a, True)
            assert pair is not None
            check(g, rows, pair)
    for a in (rows[::-1], rows.astype("f8"), rows.reshape(-1), rows[:, 1:]):
        assert cpp._graph_batch_patch(g._row, g._col, a, True) is None
    # Retain the original three-argument hook for older Python callers.
    rows = rows.tolist()
    check(graph(True), rows, cpp._graph_patch(g._row, g._col, rows))
