"""Integer endpoints and real weights through the W2 and Q3 update pipeline."""

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _prepared_graph


def graph(directed=False):
    return eg.gpu.from_csr([0, 2, 4, 4], [0, 1, 0, 1], [1, 2, 2, 1], directed=directed)


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("dtype", ["f4", "f8", ">f4", ">f8"])
def test_decimal_order_and_ownership(directed, dtype, monkeypatch):
    g = graph(directed)
    u = np.tile([1, 0, 1, 0, 1], 34).astype("u1")
    v = np.tile([0, 1, 1, 0, 0], 34).astype(">i4")
    w = np.linspace(0, 3, len(u)).astype(dtype)
    x = g.weight_updates(u, v, w)
    stored = list(zip(u.tolist(), v.tolist(), w.tolist()))
    assert x.nbytes == 16 * len(w) and x.tolist() == stored
    w[:] = 99
    u[:] = 0
    v[:] = 0
    assert x.tolist() == stored
    native = _prepared_graph._native()
    unaligned = np.ndarray(x.shape, x.dtype, buffer=bytearray(x.nbytes + 1), offset=1)
    unaligned[:] = x
    for a in [
        x,
        x[:63],
        x[:64],
        x[::-1],
        x.astype(x.dtype.newbyteorder(">")),
        unaligned,
    ]:
        packed = g.weight_updates(a["source"], a["target"], a["weight"])
        assert packed.dtype.isnative and packed.flags.c_contiguous
        assert not np.shares_memory(packed, a) and packed.tolist() == a.tolist()
        last = {}
        for i, j, cost in a.tolist():
            last[2 * i + j] = cost
            if not directed:
                last[2 * j + i] = cost
        expected = list(last), list(last.values())
        with monkeypatch.context() as patch:
            patch.setattr(_prepared_graph, "_native", lambda: None)
            for p, q in zip(g._changes(a), expected):
                np.testing.assert_array_equal(p, q)
        for p, q in zip(g._changes(a), expected):
            np.testing.assert_array_equal(p, q)
        if hasattr(native, "_graph_batch_patch"):
            packed.flags.writeable = False
            result = native._graph_batch_patch(g._row, g._col, packed, not directed)
            assert result is not None
            for p, q in zip(result, expected):
                np.testing.assert_array_equal(p, q)
    g.update_weights(x)
    assert g._weight[g._position(1, 0)] == 3
    assert g._weight[g._position(0, 1)] == (stored[-4][-1] if directed else 3)
    assert g._mutation_generation == 1


def test_invalid_record_never_mutates_or_hides_an_earlier_invalid_edit():
    g = graph()
    x = g.weight_updates([0] * 65, [1] * 65, [1.5] * 65)
    for field, invalid in [
        ("weight", -1),
        ("weight", np.nan),
        ("weight", np.inf),
        ("source", -1),
        ("target", 2),
        ("source", 3),
    ]:
        a = x.copy()
        a[field][0] = invalid
        with pytest.raises(ValueError):
            g.update_weights(a)
    native = _prepared_graph._native()
    if hasattr(native, "_graph_batch_patch"):
        for a in [
            x.astype(x.dtype.newbyteorder("S")),
            x.view([("target", "i4"), ("source", "i4"), ("weight", "f8")]),
            x.view([("source", "f4"), ("target", "f4"), ("weight", "f8")]),
            x.view("V16"),
            x[::2],
        ]:
            assert native._graph_batch_patch(g._row, g._col, a, True) is None
    assert g._mutation_generation == 0


@pytest.mark.parametrize(
    "bad",
    [
        ([0.0], [1], [2]),
        ([0, True], [1, 1], [1, 2]),
        ([0, 1], [1, 0], [False, 1.5]),
        ([0], [1.0], [2]),
        ([-1], [0], [2]),
        ([2**64 - 1], [0], [1]),
        ([0], [3], [1]),
        ([0], [], [1]),
        ([0], [1], [[1]]),
        ([0], [1], [-1]),
        ([0], [1], [np.inf]),
        ([0], [1], [2**53]),
        ([0], [1], [True]),
        ([0, 0], [1, 1], [0.5, 2**53]),
        ([0], np.ma.array([1], mask=[True]), [0.5]),
    ],
)
def test_columns_reject_inexact_positions_and_bad_costs(bad):
    with pytest.raises(ValueError):
        graph().weight_updates(*bad)


def test_column_integer_limits_and_empty_batches():
    g = graph()
    assert g.weight_updates([], [], []).shape == (0, 3)
    for v, dt in [
        (1, "i4"),
        (2**31 - 1, "i4"),
        (2**31, "i8"),
        ((1 << 53) // len(g), "i8"),
    ]:
        a = g.weight_updates([0], [1], np.array([v], dtype=np.uint64))
        assert a.dtype == dt and a.tolist() == [[0, 1, v]]
    assert g._mutation_generation == 0


@pytest.mark.parametrize("start", [-(1 << 63), -7, 0, (1 << 63) - 5])
def test_dense_large_integer_ids_never_round(start, tmp_path):
    ids = np.asarray([start + i for i in range(5)], dtype="i8")
    f = tmp_path / "updates.csv"
    f.write_text(
        f"source,target,weight\n{start},{start+4},1.25\n{start+1},{start},2\n"
        f"{start+2},{start+3},1\n"
    )
    g, labels = eg.gpu.from_edgelist(f, relabel=True)
    np.testing.assert_array_equal(labels, ids)
    assert g[0][4]["weight"] == 1.25 and g[1][0]["weight"] == 2
    vals = np.tile(ids[::-1], (1 << 18) // len(ids) + 1)
    costs = np.arange(len(vals), dtype="i8")
    loops, labels = eg.gpu.from_edgelist(
        np.column_stack((vals, vals, costs)), relabel=True, duplicates="last"
    )
    np.testing.assert_array_equal(labels, ids)
    np.testing.assert_array_equal(loops._weight, costs[-5:][::-1])


def test_sparse_ids_and_original_text_labels(tmp_path):
    sparse, labels = eg.gpu.from_edgelist([(-7, 3), (3, 7)], relabel=True)
    np.testing.assert_array_equal(labels, [-7, 3, 7])
    with pytest.raises(ValueError, match="Unknown edge"):
        sparse.update_weights([(0, 2, 1)])
    f = tmp_path / "updates.csv"
    f.write_text("001,1,1.5\n1,001,2.75\n", encoding="utf8")
    g, labels = eg.gpu.from_edgelist(f, relabel="text")
    assert labels == ("001", "1")
    assert g[0][1]["weight"] == 1.5 and g[1][0]["weight"] == 2.75
    g.update_weights(g.weight_updates([1], [0], [0.125]))
    assert g[0][1]["weight"] == 1.5 and g[1][0]["weight"] == 0.125


@pytest.mark.parametrize("n,step", [(11, 3), (97, 21), (10240, 1), (10240, 155)])
def test_text_edge_updates_for_one_or_many_labels(n, step, tmp_path):
    ids = tuple(f"城{i:08d}" for i in range(n))
    f = tmp_path / "change.csv"
    pairs = [(i, (i + step) % n) for i in range(n - 1, 0, -step)]
    with f.open("w", encoding="utf8") as out:
        out.write("source,target,weight\n")
        for name in ids:
            out.write(f"{name},{name},1\n")
        for i, j in pairs:
            out.write(f"{ids[i]},{ids[j]},1.25\n")
    g, labels = eg.gpu.from_edgelist(f, relabel="text")
    assert labels == ids
    left, right = zip(*pairs)
    g.update_weights(g.weight_updates(left, right, np.full(len(pairs), 2.75)))
    assert g.number_of_edges() == n + len(pairs)
    assert all(data["weight"] == (1 if i == j else 2.75) for i, j, data in g.edges)


@pytest.mark.parametrize("workflow", ["q3", "w2"])
def test_each_topology_uses_live_weights_after_preview(workflow, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    a = eg.gpu.from_csr([0, 1, 2, 2], [1, 2], [4, 1])
    b = eg.gpu.from_csr([0, 2, 3, 3], [0, 1, 2], [9, 4, 3])
    graphs = [a, b] if workflow == "q3" else [(a, graph()), (b, graph())]
    costs = np.full(256, 1.25)
    batch = a.weight_updates([0] * 256, [1] * 256, costs)
    opts = dict(source=0, updates=[batch], cycles=1, output="array")
    for gs in graphs:
        proposal = eg.gpu.run(gs, workflow, dry_run=True, **opts)
        assert proposal.updates_per_cycle == (1,)
    assert a._mutation_generation == b._mutation_generation == 0
    costs[:] = 111
    a.update_weights([(1, 2, 0.25)])
    b.update_weights([(1, 2, 2.5)])
    for gs, distance in zip(graphs, [1.5, 3.75]):
        result = eg.gpu.run(gs, workflow, **opts)
        paths = [s for s in result.steps if s.operation == "sssp"]
        assert len(paths) == (1 if workflow == "q3" else 2)
        for step in paths:
            assert step.generation == 2 and step.graph_index == 0
            np.testing.assert_array_equal(step.value, [[0, 1.25, distance]])
        if workflow == "w2":
            assert gs[1]._mutation_generation == 0
            np.testing.assert_array_equal(result.last("bfs", graph_index=1), [0, 1, -1])
    np.testing.assert_array_equal(a._weight, [1.25, 0.25])
    np.testing.assert_array_equal(b._weight, [9, 1.25, 2.5])


@pytest.mark.parametrize("workflow", ["q3", "w2"])
def test_invalid_second_batch_rejected_before_first_commit(
    tmp_path, monkeypatch, workflow
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    path = tmp_path / "base"
    path.write_text("001,1,2\n1,大桥,4\n", encoding="utf8")
    g, labels = eg.gpu.from_edgelist(path, relabel="text")
    assert labels == ("001", "1", "大桥")
    first = g.weight_updates([0] * 67, [1] * 67, [1.5] * 67)
    second = g.weight_updates([1, 2], [2, 0], [2.5, 2.75])
    graphs = g if workflow == "q3" else (g, graph())
    for dry_run in (True, False):
        with pytest.raises(ValueError, match="Unknown edge"):
            eg.gpu.run(
                graphs, workflow, source=0, updates=[first, second], dry_run=dry_run
            )
        assert g._mutation_generation == 0
        np.testing.assert_array_equal(g._weight, [2, 4])


def test_caller_owned_batches_checked_again_for_each_public_call(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = graph(True)
    x = g.weight_updates([0] * 97, [1] * 97, [0.75] * 97)
    opts = {"updates": [x], "source": 0, "output": "array"}
    eg.gpu.run(g, "q3", dry_run=True, **opts)
    x["weight"][-1] = 0.125
    np.testing.assert_array_equal(
        eg.gpu.run(g, "q3", **opts).last("sssp"), [[0, 0.125, np.inf]]
    )
    x["weight"][-1] = np.nan
    with pytest.raises(ValueError):
        eg.gpu.run(g, "q3", **opts)


@pytest.mark.parametrize("workflow", ["q3", "w2"])
def test_large_row_batches_revalidate_before_writing(workflow, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = graph(True)
    graphs = g if workflow == "q3" else (g, graph())
    first = [(0, 1, 3)] * 64
    second = [[0, 1, 4]] * 64
    options = dict(source=0, updates=[first, second], output="array")
    eg.gpu.run(graphs, workflow, dry_run=True, **options)
    # A later overwrite must not hide a Boolean. Preserve the preflight
    # error even when another row names a missing edge.
    second[0] = (0, 2, 4)
    for bad in ((False, 1, 3), (0, np.bool_(True), 3), [0, 1, True]):
        second[-2] = bad
        with pytest.raises(ValueError, match="Boolean"):
            eg.gpu.run(graphs, workflow, **options)
        assert g._mutation_generation == 0 and g[0][1]["weight"] == 2
    second[0] = second[-2] = (0, 1, 3)
    second[-1] = iter((0, 1, 0.25))
    result = eg.gpu.run(graphs, workflow, **options)
    np.testing.assert_equal(result.last("sssp"), [[0, 0.25, np.inf]])
    assert g._mutation_generation == 2
