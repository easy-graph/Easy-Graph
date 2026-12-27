"""Consecutive native ranges may move without renumbering public vertices."""

import json

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu.io import _partition_cuts
from easygraph.gpu.io import write_partitioned_graph


def test_empty_rows_and_int32_suffix_constraints():
    cap = (1 << 31) - 1
    assert _partition_cuts([0] * 6, 5, "work") == list(range(6))
    assert _partition_cuts([0, 1, 1, 1, 1], 2, "vertices") == [0, 2, 4]
    # Only the first cut can fit both ranks. The first rank has no spare arcs.
    assert _partition_cuts([0, cap, cap + 1, cap + 1], 2, "work") == [0, 1, 3]
    assert _partition_cuts([0, 0, 1, cap + 1], 2, "work") == [0, 2, 3]
    with pytest.raises(ValueError, match="int32"):
        _partition_cuts([0, cap, cap + 1, 2 * cap + 1], 2, "work")
    with pytest.raises(ValueError, match="int32"):
        _partition_cuts([0, cap + 1, cap + 1], 2, "work")


def test_native_preview_names_layout_without_touching_a_device(tmp_path):
    g = eg.DiGraph()
    g.add_weighted_edges_from([("a", "b", 5), ("a", "c", 3)])
    options = {"dry_run": True, "source": "a", "devices": (1, 0)}
    preview = eg.gpu.run(g, "w1", backend="native", partition="work", **options)
    assert all("work-balanced" in step.reason for step in preview.steps)
    with pytest.raises(ValueError, match="requires backend"):
        eg.gpu.run(g, "w1", partition="work", **options)
    with pytest.raises(ValueError, match="partition"):
        eg.gpu.run(g, "w1", partition="unknown", backend="native", **options)
    invalid = tmp_path / "invalid"
    with pytest.raises(ValueError, match="partition"):
        write_partitioned_graph(3, [(1, 0)], invalid, partition="unknown")
    assert not invalid.exists()


def native():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_prepare_csr"):
        pytest.skip("native preparation required")
    return cpp


def test_native_builder_rejects_malformed_boundaries():
    cpp = native()
    row = np.array([0, 0, 0, 0], dtype="i4")
    col = np.array([], dtype="i4")
    for bounds in (
        [0],
        [0, 1, 3],
        [1, 2, 3, 3],
        [0, 0, 1, 3],
        [0, 2, 1, 3],
        [0, 1, 3, 4],
        [0, -1, 2, 3],
    ):
        with pytest.raises(ValueError, match="Partition cuts"):
            cpp.cpp_egmgpu_prepare_csr(row, col, None, (0, 1, 2), "v", True, bounds)


@pytest.mark.parametrize("devices", [(0, 1), (5, 1, 4), (5, 7, 0, 1, 2)])
@pytest.mark.parametrize("projection", ["topology", "stored", "weak"])
def test_unbalanced_graph_matches_files_and_position_updates(
    tmp_path, devices, projection
):
    from easygraph.gpu._native import verify_manifest
    from easygraph.gpu._native_run import _patch

    native()
    n = 51
    matrix = np.zeros((n, n), dtype=np.uint8)
    matrix[:3, :] = 1 + np.arange(n) % 15
    matrix[16, 0] = 7
    matrix[46, 18] = 9
    u, v = np.nonzero(matrix)
    ptr = np.r_[0, np.bincount(u, minlength=n).cumsum()]
    w = matrix[u, v]
    g = eg.gpu.from_csr(ptr, v, w)
    opts = {
        "graph_id": "test",
        "devices": devices,
        "projection": projection,
        "partition": "work",
    }
    p = g.prepare(**opts)
    path = g.write_partitions(tmp_path / "file", **opts)
    doc = json.loads(path.read_text())
    verify_manifest(path, doc)
    verify_manifest(p, p.document)
    assert p.devices == devices
    for key in ("graph", "view"):
        assert p.document[key] == doc[key]
    assert [x["ownership"] for x in doc["partitions"]] == [
        x["ownership"] for x in p.document["partitions"]
    ]
    if projection != "stored":
        return
    original = g.prepare(devices=devices)

    def peak(q):
        return max(q._native.partition(i).adjacency_count for i in range(len(devices)))

    assert peak(p) < peak(original)
    edges = list(zip(u.tolist(), v.tolist()))
    other = write_partitioned_graph(
        n,
        edges,
        tmp_path / "raw",
        weights=w,
        devices=devices,
        graph_id="test",
        partition="work",
    )
    assert json.loads(other.read_text())["view"] == doc["view"]
    # Test both translations and their scalar and vector routes. Empty ranges
    # have duplicate edge offsets. Updates may span both ends of a cut.
    for ids in (np.array([0, 51, 102, len(v) - 1]), np.arange(len(v))):
        vals = w[ids].astype("f8") + 3
        expected = p.updates(
            [(int(u[j]), int(v[j]), value) for j, value in zip(ids, vals)]
        )
        actual = _patch(g, p, (ids, vals))
        assert sorted(actual) == sorted(expected)
        receipt = native().cpp_egmgpu_commit_weights_memory(p._native, "v1", actual)
        all_new = w.copy()
        all_new[ids] = vals
        fresh = eg.gpu.from_csr(ptr, v, all_new).prepare(
            graph_id="v1", devices=devices, partition="work"
        )
        assert receipt["graph"].weight_signature == fresh._native.weight_signature


@pytest.mark.parametrize("batch_format", ["rows", "compact"])
def test_compact_commit_across_consecutive_empty_partitions(monkeypatch, batch_format):
    from easygraph.gpu import _native_run

    cpp = native()
    if not hasattr(cpp, "cpp_egmgpu_commit_weights_memory"):
        pytest.skip("native weight commits required")
    if batch_format == "rows":
        monkeypatch.delattr(cpp, "_CSRWeightBatch", raising=False)
    elif getattr(cpp, "_CSRWeightBatch", None) is None:
        pytest.skip("compact weight batches required")
    monkeypatch.setenv("EGGPU_HOST_SNAPSHOT_STORAGE", "shared")
    monkeypatch.setenv("EGGPU_HOST_SPARSE_WEIGHTS", "1")
    # Two 64 KiB columns qualify for sparse overlays. Each middle partition
    # has the same amount of work in isolated vertices and no arcs.
    m = 8192
    row = np.full(2 * m + 5, m, dtype=np.int32)
    row[0], row[-1] = 0, 2 * m
    col = np.tile(np.arange(m, dtype=np.int32), 2)
    weights = np.ones(2 * m, dtype=np.float64)
    graph = eg.gpu.from_csr(row, col, weights)
    options = dict(devices=(5, 1, 4, 2), partition="work")
    base = graph.prepare(**options)
    assert [base._native.partition(i).adjacency_count for i in range(4)] == [m, 0, 0, m]

    positions = np.array([m, m - 1, 0, 2 * m - 1], dtype=np.int32)
    values = np.array([0.25, 256.5, 0, 7], dtype=np.float64)
    (batch,) = _native_run._commit_batches(graph, base, [(positions, values)])
    if batch_format == "rows":
        assert batch == [(3, 0, 0.25), (0, m - 1, 256.5), (0, 0, 0), (3, m - 1, 7)]
    else:
        assert isinstance(batch, cpp._CSRWeightBatch)
    expected = weights.copy()
    expected[positions] = values
    fresh = eg.gpu.from_csr(row, col, expected).prepare(**options)
    commit = cpp.cpp_egmgpu_commit_weights_memory
    flat = commit(base._native, "flat", batch)
    assert flat["graph"].weight_signature == fresh._native.weight_signature
    if not hasattr(getattr(cpp, "_EGMGPUPartitionCSR", None), "weight_digest_scheme"):
        return
    overlay = commit(base._native, "sparse", batch, commit_digest="overlay")
    assert overlay["weight_overlay_identity_columns"] == 2
    for i, part in enumerate((slice(0, m), slice(m, m), slice(m, m), slice(m, None))):
        actual = overlay["graph"].partition(i).weights_float64
        np.testing.assert_array_equal(actual, expected[part])
        np.testing.assert_array_equal(base.partition_array(i, "weights"), weights[part])
