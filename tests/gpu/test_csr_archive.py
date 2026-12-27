"""CSR graph archives as an interchange format for analysis and updates."""

import io
import os
import zipfile

import numpy as np
import pytest

from scipy import sparse

import easygraph as eg


@pytest.fixture(autouse=True)
def local(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def graph(directed=True):
    return eg.gpu.from_csr([0, 2, 3, 3], [0, 1, 0], [0, 1.5, 1.5], directed=directed)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize(
    "ids",
    [
        None,
        [-(1 << 63), 11, (1 << 63) - 1],
        ["001", "1", "桥#码头"],
        ["a,a", 'c"7', "站🙂"],
    ],
)
def test_round_trip_with_zero_edges_isolates_and_exact_ids(local, directed, ids):
    g = graph(directed)
    g.save_npz("g.npz", ids=ids)
    if os.name == "posix":
        assert ((local / "g.npz").stat().st_mode & 0o077) == 0
    a = sparse.load_npz("g.npz")
    assert a.shape == (3, 3) and a.nnz == 3 and a[0, 1] == 1.5
    with pytest.raises(FileExistsError):
        g.save_npz("g.npz")
    with pytest.raises(ValueError, match="irectedness"):
        eg.gpu.from_npz("g.npz", directed=not directed)
    g.update_weights([(0, 1, 2.25)])
    h, labels = eg.gpu.from_npz("g.npz", return_ids=True)
    assert list(labels) == (list(range(3)) if ids is None else ids)
    assert h.number_of_edges() == (3 if directed else 2)
    assert h.is_directed() == directed and h._weight[1] == 1.5 and h._weight[0] == 0
    np.testing.assert_array_equal(
        h.run("sssp", source=0, output="array").last("sssp"), [[0, 1.5, np.inf]]
    )
    h.update_weights([(0, 1, 0.5)])
    assert h._weight[2] == (1.5 if directed else 0.5)
    assert eg.gpu.from_npz("g.npz")._weight[1] == 1.5
    g.save_npz("edited.npz", ids=labels)
    assert sparse.load_npz("edited.npz")[0, 1] == 2.25


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("dtype", ["u1", "<i2", ">i4", "f4", ">f8", "bool"])
def test_plain_scipy_including_compressed_files_and_explicit_zero(dtype, compressed):
    a = sparse.csr_matrix(
        (
            np.array([0, 2, 11], dtype=dtype),
            np.array([1, 2, 0]),
            np.array([0, 1, 2, 3, 3]),
        ),
        shape=(4, 4),
    )
    sparse.save_npz("g.npz", a, compressed=compressed)
    g, ids = eg.gpu.from_npz("g.npz", return_ids=True)
    assert g.is_directed() and ids == range(4) and g.number_of_edges() == 3
    np.testing.assert_array_equal(g._weight, a.data)
    np.testing.assert_array_equal(
        g.run("sssp", source=0, output="array").last("sssp"),
        [[0, 0, a.data[1], np.inf]],
    )
    with pytest.raises(ValueError):
        eg.gpu.from_npz("g.npz", directed=False)


@pytest.mark.parametrize("size", [0, 1, 8])
def test_unit_inputs_keep_unit_storage(size):
    g = eg.gpu.from_csr(np.arange(size + 1), np.arange(size))
    g.save_npz("a.npz")
    m = sparse.load_npz("a.npz")
    assert m.shape == (size, size) and m.nnz == size and (m.data == 1).all()
    h = eg.gpu.from_npz("a.npz")
    assert h._weight is None and len(h) == size


@pytest.mark.parametrize(
    "bad",
    [
        {"shape": [3, 4]},
        {"format": b"csc"},
        {"indices": [0, 4, 0]},
        {"indices": [1, 1, 0]},
        {"indptr": [0, 1, 0, 3]},
        {"indptr": [0, 2, 5, 5]},
        {"data": [1, -1, 1]},
        {"data": [1, np.inf, 1]},
        {"data": [1, 2]},
        {"data": np.asarray([1, 2, 3], dtype=object)},
        {"eggpu": [1, 1, 1, 1]},
        {"eggpu": np.asarray([2, 0, 1, 0], "u1")},
        {"eggpu": np.asarray([1, 0, 0, 0], "u1")},
        {"eggpu_ids": [0, 1, 2]},
        {"eggpu": np.asarray([1, 1, 1, 1], "u1"), "eggpu_ids": [0, 0, 2]},
        {"eggpu": np.asarray([1, 1, 1, 2], "u1"), "eggpu_ids": np.array([255], "u1")},
    ],
)
def test_reject_bad_matrices_before_execution(bad):
    fields = {
        "shape": [3, 3],
        "format": b"csr",
        "indptr": [0, 2, 3, 3],
        "indices": [0, 1, 0],
        "data": [1, 2, 2],
    }
    np.savez("m.npz", **{**fields, **bad})
    with pytest.raises(ValueError):
        eg.gpu.from_npz("m.npz")


def test_zip_crc_truncation_and_mismatched_header(local):
    p = local / "a.npz"
    graph().save_npz(p)
    original = p.read_bytes()
    p.write_bytes(original[:-23])
    with pytest.raises(ValueError):
        eg.gpu.from_npz(p)
    p.write_bytes(original)
    with zipfile.ZipFile(p) as src:
        fields = {name: src.read(name) for name in src.namelist()}
    i = original.index(fields["indices.npy"]) + len(fields["indices.npy"]) - 1
    p.write_bytes(original[:i] + bytes([original[i] ^ 1]) + original[i + 1 :])
    with pytest.raises(ValueError, match="Invalid CSR"):
        eg.gpu.from_npz(p)
    stream = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        stream, {"shape": (1 << 31,), "descr": "<i4", "fortran_order": False}
    )
    fields["indices.npy"] = stream.getvalue()
    with zipfile.ZipFile(p, "w") as dest:
        for name, data in fields.items():
            dest.writestr(name, data)
    with pytest.raises(ValueError, match="indices"):
        eg.gpu.from_npz(p)


@pytest.mark.parametrize(
    "bad",
    [
        [0, 1],
        [0, 0, 1],
        [0, 1.0, 2],
        ["a", "b", "a"],
        [0, 1, True],
        [0, 1, 2**63],
        ["a", "b", "c\n"],
        ["a", "b", "c\0"],
    ],
)
def test_labels_checked_before_file_creation(local, bad):
    with pytest.raises((ValueError, TypeError)):
        graph().save_npz("g.npz", ids=bad)
    assert not (local / "g.npz").exists()


def _save_during_write(g, path, monkeypatch, action):
    open_member = zipfile.ZipFile.open

    def intercept(archive, name, mode="r", *args, **kwargs):
        if mode == "w" and name == "data.npy":
            action()
        return open_member(archive, name, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(zipfile.ZipFile, "open", intercept)
        g.save_npz(path)


def test_interrupted_save_and_mid_write_update_leave_no_partial(local, monkeypatch):
    g = graph()
    p = local / "result.npz"

    def full():
        raise OSError("no space")

    with pytest.raises(OSError, match="no space"):
        _save_during_write(g, p, monkeypatch, full)
    assert not p.exists()

    def edit():
        g.update_weights([(0, 1, 2.25)])

    with pytest.raises(RuntimeError, match="changed"):
        _save_during_write(g, p, monkeypatch, edit)
    assert not p.exists()


@pytest.mark.parametrize("keep", ["all", "none"])
def test_w2_updates_on_archives_with_text_and_numeric_ids(local, keep):
    (local / "a.csv").write_text("001,1,2\n1,东,3\n001,东,7\n", encoding="utf8")
    (local / "b.csv").write_text("-7,8,4\n")
    for name, relabel in [("a", "text"), ("b", True)]:
        g, ids = eg.gpu.from_edgelist(name + ".csv", relabel=relabel)
        g.save_npz(name + ".npz", ids=ids)
    a, text = eg.gpu.from_npz("a.npz", return_ids=True)
    b, numbers = eg.gpu.from_npz("b.npz", return_ids=True)
    assert list(text) == ["001", "1", "东"] and list(numbers) == [-7, 8]
    source = text.index("001")
    np.testing.assert_array_equal(
        a.run("sssp", source=source, output="array").last("sssp"), [[0, 2, 5]]
    )
    delivered = []

    def on_step(step):
        assert a[0][2]["weight"] == (7 if not delivered else 0.125)
        delivered.append(step)

    result = eg.gpu.run(
        (a, b),
        "w2",
        graph_sources=[source, list(numbers).index(8)],
        updates=[a.weight_updates([source], [text.index("东")], [0.125])],
        cycles=1,
        output="array",
        keep=keep,
        on_step=on_step if keep == "none" else None,
    )
    steps = result.steps
    if keep == "none":
        assert len(steps) == 4 and all(s.value is None for s in steps)
        steps = delivered
    assert [(s.graph_index, s.operation, s.generation) for s in steps] == [
        (0, "bfs", 0),
        (0, "sssp", 1),
        (1, "bfs", 0),
        (0, "sssp", 1),
    ]
    np.testing.assert_array_equal(steps[0].value, [0, 1, 1])
    np.testing.assert_array_equal(steps[2].value, [-1, 0])
    for step in steps[1::2]:
        np.testing.assert_array_equal(step.value, [[0, 2, 0.125]])
    assert a[0][2]["weight"] == 0.125 and b[0][1]["weight"] == 4
    with pytest.raises(FileExistsError):
        a.save_npz("a.npz", ids=text)
    assert sparse.load_npz("a.npz")[0, 2] == 7


def test_archive_preserves_direction_duplicates_and_trailing_isolates(local):
    (local / "edges").write_text("1 2 1\n2 1 3\n")
    g = eg.gpu.from_edgelist("edges", directed=False, duplicates="last", num_nodes=5)
    g.save_npz("g.npz")
    h = eg.gpu.from_npz("g.npz")
    assert len(h) == 5 and not h.is_directed() and h.number_of_edges() == 1
    assert h[1][2]["weight"] == h[2][1]["weight"] == 3
    np.testing.assert_array_equal(
        h.run("sssp", source=1, output="array").last("sssp"),
        [[np.inf, 0, 3, np.inf, np.inf]],
    )


@pytest.mark.parametrize("dtype", ["i4", "i8", ">i4", ">i8"])
def test_stored_integer_id_width_matches_the_source_column(dtype):
    source = np.array([-7, 5, 12], dtype=dtype)
    graph().save_npz("g.npz", ids=source)
    _, ids = eg.gpu.from_npz("g.npz", return_ids=True)
    assert ids.dtype == source.dtype.newbyteorder("=")
    np.testing.assert_array_equal(ids, source)


@pytest.mark.parametrize("compressed", [False, True])
def test_streamed_unit_columns_cover_last_chunk(local, compressed):
    n = (1 << 18) + 13
    ptr = np.arange(n + 1, dtype="<i4")
    col = np.arange(n, dtype="<i4")
    g = eg.gpu.from_csr(ptr, col)
    g.save_npz("unit.npz", ids=col)
    rebuilt = sparse.load_npz("unit.npz")
    assert rebuilt.nnz == n and (rebuilt.data == 1).all()
    saved, ids = eg.gpu.from_npz("unit.npz", return_ids=True)
    assert saved._weight is None
    np.testing.assert_array_equal(ids, col)
    write = np.savez_compressed if compressed else np.savez
    with np.load("unit.npz", allow_pickle=False) as z:
        cols = dict(z)
    write("repacked.npz", **cols)
    assert eg.gpu.from_npz("repacked.npz")._weight is None
    cols["data"][-1] = 0
    write("wrong.npz", **cols)
    with pytest.raises(ValueError, match="only ones"):
        eg.gpu.from_npz("wrong.npz")


@pytest.mark.parametrize("kind", [">f8", "<i4", "u1"])
def test_written_columns_match_numpy_across_block_boundary(local, kind):
    size = (1 << 22) // np.dtype(kind).itemsize + 17
    n = 4096
    row = np.minimum(np.arange(n + 1, dtype="i4") * n, size)
    col = np.arange(size, dtype="i4") % n
    values = np.arange(size, dtype="i4").astype(kind)
    for name, weights in [
        ("regular.npz", values),
        ("constant.npz", np.broadcast_to(values[3:4], (size,))),
    ]:
        eg.gpu.from_csr(row, col, weights).save_npz(name)
        with np.load(name, allow_pickle=False) as data:
            saved = data["data"]
            assert saved.dtype == values.dtype.newbyteorder("=")
            np.testing.assert_array_equal(saved, weights)


def test_invalid_array_header_is_rejected_before_payload(local):
    with zipfile.ZipFile("large.npz", "w") as out:
        for field in ("shape", "format", "indptr", "indices", "data"):
            out.writestr(field + ".npy", b"\x93NUMPY\x02\x00\xff\xff\xff\xff")
    with pytest.raises(ValueError, match="header"):
        eg.gpu.from_npz("large.npz")


def test_save_allows_background_updates_and_discards_stale_file(local, monkeypatch):
    import copy
    import pickle

    from concurrent.futures import ThreadPoolExecutor

    original = graph()
    g = pickle.loads(pickle.dumps(copy.copy(original)))
    out = local / "snapshot.npz"
    with ThreadPoolExecutor(max_workers=1) as pool:

        def edit():
            pool.submit(g.update_weights, [(0, 1, 2.25)]).result(timeout=5)

        with pytest.raises(RuntimeError, match="changed"):
            _save_during_write(g, out, monkeypatch, edit)
    assert not out.exists()
    g.save_npz(out)
    assert sparse.load_npz(out)[0, 1] == 2.25
    assert original._mutation_generation == 0
