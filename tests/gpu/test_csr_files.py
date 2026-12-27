"""File and in-memory CSR inputs must follow the same validation path."""

import numpy as np
import pytest

import easygraph as eg


def save(tmp_path, fmt, *arrays):
    paths = []
    for i, vec in enumerate(arrays):
        path = tmp_path / f"column-{i}"
        with path.open("wb") as stream:
            if fmt == "npy":
                np.save(stream, vec)
            else:
                vec.tofile(stream)
        paths.append(path)
    return paths


@pytest.mark.parametrize("fmt", ["raw", "npy"])
def test_disk_workflow_and_edited_costs(fmt, tmp_path, monkeypatch):
    from easygraph.gpu import _discovery

    def forbidden():
        raise AssertionError("a CPU-only call started driver discovery")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(_discovery, "_driver", forbidden)
    r = np.array([0, 2, 3, 3, 3], "<i4")
    c = np.array([1, 2, 2], "<i4")
    w = np.array([0, 5, 2], "u1")
    if fmt == "npy":
        c, w = c.astype(">i8"), w.astype("f8") / 2
    a, b, z = save(tmp_path, fmt, r, c, w)
    steps = ["bfs", "sssp", "wcc", "pr"]
    expected = eg.gpu.run_csr(r, c, steps, weights=w, source=0)
    got = eg.gpu.run_csr(str(a), b, steps, file_format=fmt, source=0, weights=z)
    graph = eg.gpu.from_csr(a, b, z, file_format=fmt)
    for path in (a, b, z):
        path.unlink()
    owned = graph.run(steps, source=0)
    for op in steps:
        np.testing.assert_array_equal(got.last(op), expected.last(op))
        np.testing.assert_array_equal(owned.last(op), expected.last(op))
    np.testing.assert_array_equal(owned.last("sssp"), [[0, 0, w[2], np.inf]])


@pytest.mark.parametrize("fmt", ["raw", "npy"])
def test_invalid_files_fail_closed(fmt, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    row, col = np.array([0, 2, 2], "<i4"), np.array([0, 1], "<i4")
    a, b = save(tmp_path, fmt, row, col)

    def load(**kwargs):
        return eg.gpu.run_csr(a, b, "bfs", source=0, file_format=fmt, **kwargs)

    with pytest.raises(TypeError):
        load(weights=col)
    with pytest.raises(ValueError):
        load(weights=a)
    with pytest.raises(ValueError):
        eg.gpu.from_csr(a, b, file_format="unknown")
    b.write_bytes(b.read_bytes()[:-1])
    with pytest.raises(ValueError):
        load()
    save(tmp_path, fmt, row, col[::-1].copy())
    with pytest.raises(ValueError):
        load()
    save(tmp_path, fmt, row, col[:-1])
    with pytest.raises(ValueError):
        load()
    save(tmp_path, fmt, row, col)
    b.write_bytes(b.read_bytes() + b"\0")
    with pytest.raises(ValueError):
        load()


@pytest.mark.parametrize(
    "malformed",
    [np.array([1], "O"), np.array([1.5]), np.array([[1]]), np.array([2**32], "u8")],
)
def test_reject_pickle_noninteger_and_wide_indices(malformed, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    a, b = save(tmp_path, "npy", np.array([0, 1, 1]), malformed)
    with pytest.raises(ValueError):
        eg.gpu.run_csr(a, b, "bfs", file_format="npy", source=0)


def test_declared_header_cannot_exceed_file(tmp_path):
    rows, columns = save(tmp_path, "npy", np.array([0, 1]), np.array([0]))
    for magic in (2, 3):
        rows.write_bytes(np.lib.format.magic(magic, 0) + bytes([255]) * 4)
        with pytest.raises(ValueError, match="header size"):
            eg.gpu.from_csr(rows, columns, file_format="npy")


def test_full_validation_across_vector_and_chunk_boundaries(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    # A large empty run crosses a work partition. The next long row
    # straddles a SIMD tile. Check both bounds and strict row order.
    n = (1 << 18) + 27
    row = np.zeros(n + 1, "<i4")
    row[n // 3 :] = n
    row[2 * n // 3 :] = n + 2
    col = np.r_[np.arange(n, dtype="<i4"), np.array([0, n - 1], "<i4")]
    cost = np.ones(len(col), "u1")
    a, b, z = save(tmp_path, "raw", row, col, cost)
    graph = eg.gpu.from_csr(a, b, z, file_format="raw")
    expected = eg.gpu.from_csr(row, col, cost)
    graph.update_weights([(n // 3 - 1, 0, 0)])
    assert np.fromfile(z, "u1")[0] == 1
    assert not graph._col.flags.writeable
    assert not graph._row.flags.writeable
    assert expected._weight[0] == cost[0] == 1
    assert graph._weight[0] == 0
    for pos, value in ((0, -1), (16384, 16383), (n - 1, n), (n, n - 1)):
        edited = col.copy()
        edited[pos] = value
        edited.tofile(b)
        with pytest.raises(ValueError):
            eg.gpu.from_csr(a, b, z, file_format="raw")
        with pytest.raises(ValueError):
            eg.gpu.from_csr(row, edited)
    # Neither file replacement nor later modifications to the original
    # arrays can change a previously admitted graph.
    col[0] = n
    assert expected._col[0] == graph._col[0] == 0
    assert expected._col[n] == graph._col[n] == 0
    np.testing.assert_array_equal(expected._col, graph._col)


@pytest.mark.parametrize("fmt", ["raw", "npy"])
def test_file_columns_on_a_cuda_device(tmp_path, fmt):
    if not any(x.supported for x in eg.gpu.info().devices):
        pytest.skip("requires a visible supported CUDA device")
    row = np.array([0, 2, 3, 3, 3], "<i4")
    col = np.array([1, 2, 2], "<i4")
    weights = np.array([0, 5, 2], "u1")
    a, b, z = save(tmp_path, fmt, row, col, weights)
    result = eg.gpu.run_csr(
        a, b, ["bfs", "sssp", "wcc"], source=0, file_format=fmt, weights=z, count=1
    )
    np.testing.assert_array_equal(result.last("bfs"), [0, 1, 1, -1])
    np.testing.assert_array_equal(result.last("sssp"), [[0, 0, 2, np.inf]])
    np.testing.assert_array_equal(result.last("wcc"), [0, 0, 0, 3])
    assert all(step.devices and step.backend == "cooperative" for step in result.steps)


def test_rewrite_of_earlier_column_invalidates_snapshot(tmp_path, monkeypatch):
    from easygraph.gpu import _csr_files

    row = np.array([0, 2, 2], "<i4")
    col = np.array([0, 1], "<i4")
    a, b = save(tmp_path, "raw", row, col)
    original = np.fromfile

    def edit(*args, **kwargs):
        data = original(*args, **kwargs)
        if len(data) == 2:
            with a.open("ab") as stream:
                stream.write(bytes(4))
        return data

    monkeypatch.setattr(np, "fromfile", edit)
    with pytest.raises(ValueError, match="changed"):
        _csr_files.columns(a, b, None, "raw")


def test_non_regular_file_cannot_replace_a_checked_column(tmp_path, monkeypatch):
    import os

    from easygraph.gpu import _csr_files

    if not hasattr(os, "mkfifo") or not hasattr(os, "O_NONBLOCK"):
        pytest.skip("needs POSIX named pipes")
    row, col = save(tmp_path, "raw", np.array([0, 0], "<i4"), np.array([], "<i4"))
    open_file = os.open

    def replace(name, flags, *args, **kwargs):
        if os.fspath(name) == os.fspath(col):
            assert flags & os.O_NONBLOCK
            col.unlink()
            os.mkfifo(col)
        return open_file(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", replace)
    with pytest.raises(ValueError, match="regular"):
        _csr_files.columns(row, col, None, "raw")


@pytest.mark.parametrize("kind", ["raw", "npy"])
def test_short_positioned_io_and_non_native_columns(tmp_path, monkeypatch, kind):
    import os

    from easygraph.gpu import _csr_files

    # Request short reads and a nonzero data start. Exercise both sectors.
    n = (1 << 17) + 11
    row = np.array([0, n, n], "<i4")
    col = np.arange(n, dtype=">i8" if kind == "npy" else "<i4")
    cost = np.arange(n, dtype=">f4" if kind == "npy" else "u1")
    a, b, w = save(tmp_path, kind, row, col, cost)
    if not hasattr(os, "pread"):
        pytest.skip("requires a positioned read")

    def short_read(fd, buffers, offset):
        data = os.pread(fd, min(len(buffers[0]), 12001), offset)
        buffers[0][: len(data)] = data
        return len(data)

    monkeypatch.setattr(os, "preadv", short_read, raising=False)
    monkeypatch.setattr(_csr_files, "_split_read", lambda size: size >= 65536)
    values = _csr_files.columns(a, b, w, kind)
    for got, expected in zip(values, (row, col, cost)):
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)
    monkeypatch.setattr(os, "preadv", lambda *a: 0)
    with pytest.raises(ValueError, match="Incomplete"):
        _csr_files.columns(a, b, w, kind)


def test_fallback_after_unsupported_positioned_io(tmp_path, monkeypatch):
    import errno
    import os

    from easygraph.gpu import _csr_files

    def unavailable(*args):
        raise OSError(errno.ENOSYS, "operation not available")

    row = np.array([0, 1, 1], dtype="i4")
    col = np.array([1], dtype="i4")
    a, b = save(tmp_path, "npy", row, col)
    monkeypatch.setattr(os, "preadv", unavailable, raising=False)
    monkeypatch.setattr(_csr_files, "_split_read", lambda size: size > 0)
    arrays = _csr_files.columns(a, b, None, "npy")
    np.testing.assert_array_equal(arrays[0], row)
    np.testing.assert_array_equal(arrays[1], col)
