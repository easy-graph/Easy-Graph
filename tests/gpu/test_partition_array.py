"""Export exact CSR ranges into NumPy without lending immutable host storage."""

from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg


cpp = pytest.importorskip("cpp_easygraph")
pytestmark = pytest.mark.skipif(
    not hasattr(getattr(cpp, "_EGMGPUPartitionCSR", None), "_column"),
    reason="native NumPy partition columns required",
)


@pytest.mark.parametrize("devices", [(0,), (1, 0, 3)])
def test_read_from_snapshot(devices):
    p = eg.gpu.from_csr(
        [0, 2, 3, 5, 5, 5], [1, 4, 2, 0, 3], [4.0, 3.0, 1.0, 7.0, 8.0]
    ).prepare(graph_id="a", devices=devices)
    for i in range(len(devices)):
        native = p._native.partition(i)
        for col, key, dtype in (
            ("offsets", "offsets", "i4"),
            ("indices", "indices", "i4"),
            ("local_to_global", "local_to_global", "u8"),
            ("owned_global_ids", "owned_global_ids", "u8"),
            ("owners", "owners", "i4"),
            ("weights", "weights_float64", "f8"),
        ):
            expected = np.array(getattr(native, key), dtype=dtype)
            for a, b in ((0, None), (1, 3), (-4, -1), (2, 1), (None, 99)):
                actual = p.partition_array(np.int32(i), col, start=a, stop=b)
                assert actual.flags.owndata and actual.flags.writeable
                assert actual.dtype == dtype
                np.testing.assert_array_equal(actual, expected[a:b])
                actual[:] = 0
            np.testing.assert_array_equal(p.partition_array(i, col), expected)

    with pytest.raises(ValueError, match="no weights"):
        p.topology().partition_array(0, "weights")
    for rank in (-1, len(devices)):
        with pytest.raises(IndexError):
            p.partition_array(rank, "weights")
    for val in (True, np.bool_(True), 1.25, "1"):
        with pytest.raises(TypeError):
            p.partition_array(val, "weights")
        with pytest.raises(TypeError):
            p.partition_array(0, "weights", start=val)
    with pytest.raises(ValueError, match="column"):
        p.partition_array(0, "all")
    with pytest.raises(TypeError):
        p.partition_array(0, None)


def test_sparse_range_outlives_registered_graph(monkeypatch):
    n = 1 << 16
    g = eg.gpu.from_csr(
        np.arange(0, 8 * n + 1, 8), np.tile(np.arange(8), n), np.ones(n * 8)
    )
    p = g.prepare(graph_id="base", devices=(0,))
    edits = [(0, 7, 11.0), (0, 9, 2.0), (0, 18, 3.0), (0, 19, 4.0)]
    monkeypatch.setenv("EGGPU_HOST_SNAPSHOT_STORAGE", "shared")
    monkeypatch.setenv("EGGPU_HOST_SPARSE_WEIGHTS", "1")
    r = cpp.cpp_egmgpu_commit_weights_memory(
        p._native, "other", edits, commit_digest="overlay"
    )
    assert r["weight_overlay_identity_columns"] == 1
    registry = {"base": p._native, "other": r.pop("graph")}
    backend = SimpleNamespace(session_id="cpu", graphs=registry, close=lambda: None)
    session = eg.gpu.Session(backend, kind="native")
    with session:
        old = session.partition_array("base", 0, "weights", start=9, stop=19)
        new = session.partition_array("other", 0, "weights", start=9, stop=19)
        assert np.all(old == 1)
        registry.pop("other")
        with pytest.raises(KeyError):
            session.partition_array("other", 0, "weights")
    with pytest.raises(RuntimeError, match="closed"):
        session.partition_array("base", 0, "weights")
    np.testing.assert_array_equal(new, [2.0] + [1.0] * 8 + [3.0])
