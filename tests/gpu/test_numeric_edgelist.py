"""Numeric edge lists use the same canonical, independently owned CSR graph."""

import gzip
import io

import numpy as np
import pytest

import easygraph as eg


def _same(a, b):
    assert a.is_directed() == b.is_directed()
    assert len(a) == len(b) and a.number_of_edges() == b.number_of_edges()
    for name in ("_row", "_col", "_weight"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("sep", [",", "\t", " ", "|"])
def test_table_file(tmp_path, compressed, sep):
    path = tmp_path / ("edges.csv.gz" if compressed else "edges.csv")
    rows = ["source target weight", "0 1 0", "1 2 0.25", "2 0 4", "2 2 7"]
    data = ["\ufeff# header", ""] + [r.replace(" ", sep) for r in rows]
    payload = ("\r\n".join(data) + " # last\n").encode()
    path.write_bytes(gzip.compress(payload) if compressed else payload)
    graph = eg.gpu.from_edgelist(
        path, num_nodes=4, delimiter="|" if sep == "|" else None
    )
    direct = eg.gpu.from_coo([0, 1, 2, 2], [1, 2, 0, 2], [0, 0.25, 4, 7], num_nodes=4)
    _same(graph, direct)
    result = graph.run(["bfs", "sssp"], source=0)
    np.testing.assert_array_equal(result.last("bfs"), [0, 1, 2, -1])
    np.testing.assert_array_equal(result.last("sssp"), [[0, 0, 0.25, np.inf]])


def test_numeric_labels_and_open_streams():
    files = [
        io.StringIO('source,target\n"7823453789",42\n42,-99\n'),
        io.BytesIO(b"# records\n7823453789 42\n42 -99"),
    ]
    for stream in files:
        graph, labels = eg.gpu.from_edgelist(stream, relabel=True)
        assert not stream.closed
        np.testing.assert_array_equal(labels, [-99, 42, 7823453789])
        _same(graph, eg.gpu.from_coo([2, 1], [1, 0]))
    assert len(eg.gpu.from_edgelist([], num_nodes=4)) == 4
    assert len(eg.gpu.from_edgelist(io.BytesIO(b"# x\n"))) == 0
    assert len(eg.gpu.from_edgelist(iter([]), relabel=True)[1]) == 0


def test_zero_weight_and_duplicate_rules_across_batches():
    count = 65536

    def records():
        for i in range(count):
            yield i, i + 1, 1
        yield count, count - 1, 0.0
        yield 1, 0, 0.25

    with pytest.raises(ValueError, match="uplicate"):
        eg.gpu.from_edgelist(records(), directed=False)
    g = eg.gpu.from_edgelist(records(), directed=False, duplicates="last")
    assert g.number_of_edges() == count
    assert g._weight[0] == g._weight[1] == 0.25
    assert g._weight[-1] == g._weight[-2] == 0.0
    assert g._weight.sum() == 2 * (count - 2) + 0.5


def test_strided_matrix_and_lifetime():
    data = np.asarray([[0, 1, 0], [1, 2, 1.25], [2, 0, 3]], dtype=">f8")
    g = eg.gpu.from_edgelist(data[::-1])
    data.fill(0)
    _same(g, eg.gpu.from_coo([0, 1, 2], [1, 2, 0], [0, 1.25, 3]))
    assert not g._col.flags.writeable
    g.update_weights([(2, 0, 7)])
    assert g._weight[-1] == 7


@pytest.mark.parametrize(
    "bad",
    [
        [(True, 1)],
        [(1, np.bool_(False))],
        [(1, 2, False)],
        [(0, 1, -1)],
        [(0, 1, np.inf)],
        [(0, 1, np.nan)],
        [(0, 1.5)],
        [(1, 2), (2, 3, 4)],
        [[1], [2]],
        [1, 2, 3],
        [("2", "3")],
        [(1, 2**48)],
        [(1, -4)],
        [(0, 1, 2**53 + 1)],
        [(0, 1, 2**52), (1, 2, 0.5)],
        np.asarray([[0.5, 1, 0.01]]),
        np.asarray([[1.0, np.nan]]),
        np.ma.array([[0, 1]], mask=[[False, True]]),
        np.array([True, False]),
        np.zeros((2, 4)),
        np.asarray([["1", "2"]]),
    ],
)
def test_no_silent_conversion(bad):
    with pytest.raises((ValueError, TypeError, OverflowError)):
        eg.gpu.from_edgelist(bad, duplicates="last")


@pytest.mark.parametrize(
    "text",
    [
        "source,target,weight\n1,2\n",
        "0 1\n1 2 4",
        "1,,2",
        "A,B",
        "0,1,NaN",
        '0,"1',
        "1 2 -3",
        "1 2 3 4",
    ],
)
def test_bad_file(text):
    stream = io.StringIO(text)
    with pytest.raises(ValueError):
        eg.gpu.from_edgelist(stream)
    assert not stream.closed


def test_table_parameter_errors():
    for opts in (
        {"num_nodes": 1},
        {"directed": 1},
        {"duplicates": "sum"},
        {"num_nodes": False},
        {"relabel": True, "num_nodes": 2},
        {"delimiter": ","},
        {"relabel": "auto"},
    ):
        with pytest.raises((ValueError, TypeError)):
            eg.gpu.from_edgelist([(0, 1)], **opts)


@pytest.mark.parametrize("weighted", [True, False])
def test_streamed_and_native_reference(monkeypatch, weighted):
    from easygraph.gpu import _prepared_graph

    n = 10007
    rows = [(i, (21 * i + 1) % n, i % 16)[: 3 if weighted else 2] for i in range(n)]
    text = "\n".join(",".join(map(str, r)) for r in rows)
    a = eg.gpu.from_edgelist(rows)
    b = eg.gpu.from_edgelist(io.StringIO(text))
    _same(a, b)
    changed = rows.copy()
    changed[-1] = ("3", "6", "1")[: len(changed[-1])]
    with pytest.raises(ValueError):
        eg.gpu.from_edgelist(changed)
    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    _same(a, eg.gpu.from_edgelist(iter(rows)))
    _same(b, eg.gpu.from_edgelist(io.StringIO(text)))


@pytest.mark.parametrize("compressed", [False, True])
def test_numeric_file_block_boundary(tmp_path, monkeypatch, compressed):
    from easygraph.gpu import _edgelist

    monkeypatch.setattr(_edgelist, "_TEXT_BLOCK", 17021)
    path = tmp_path / ("edges.csv.gz" if compressed else "edges.csv")
    n = 9011
    rows = [f"{i},{i + 1},{i % 16}" for i in range(n)]
    prefix = "\r\n".join(["\ufeff# leading comment", "source,target,weight"] + rows)

    def write(tail):
        raw = (prefix + "\r\n" + tail).encode()
        path.write_bytes(gzip.compress(raw) if compressed else raw)
        return io.BytesIO(raw)

    plain = write(f'0,1,0\n# final changes\n"{n}",1,0.5\n0,1,9')
    opts = {"duplicates": "last"}
    g = eg.gpu.from_edgelist(path, **opts)
    _same(g, eg.gpu.from_edgelist(plain, **opts))
    assert len(g) == n + 1 and g.number_of_edges() == n + 1
    assert g._weight[0] == 9 and g._weight[-1] == 0.5
    write("3,4,-1\n3,4,4")
    with pytest.raises(ValueError):
        eg.gpu.from_edgelist(path, **opts)
    write("4,5")
    with pytest.raises(ValueError):
        eg.gpu.from_edgelist(path, **opts)


def test_dense_input_rejects_inexact_integer_costs():
    # An inexact integer may not hide behind a floating-point record or
    # behind a later write to the same edge across the decoding boundary.
    def rows():
        for i in range(65536):
            yield i, i + 1, 0
        yield 1, 2, 1 << 48
        yield 1, 2, 0.25

    with pytest.raises(ValueError, match="exact"):
        eg.gpu.from_edgelist(rows(), duplicates="last")


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1, 2])
def test_file_sequence_with_sparse_labels(tmp_path, width):
    devices = tuple(d.id for d in eg.gpu.info().devices if d.supported)[:width]
    if len(devices) < width:
        pytest.skip("insufficient compatible CUDA devices")
    n = 70501
    path = tmp_path / "links.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write("source,target,weight\n")
        for i in range(1, n):
            stream.write(f"{(i - 1) // 4 * 97 - 5},{i * 97 - 5},{i % 7}\n")
    graph, labels = eg.gpu.from_edgelist(path, relabel=True)
    expected = np.zeros(n, dtype=np.float64)
    hops = np.zeros(n, dtype=np.int32)
    for i in range(1, n):
        parent = (i - 1) // 4
        expected[i] = expected[parent] + i % 7
        hops[i] = hops[parent] + 1
    np.testing.assert_array_equal(labels, np.arange(n) * 97 - 5)
    result = graph.run(["bfs", "sssp", "wcc"], devices=devices, source=0)
    assert all(
        s.backend == "cooperative" and s.devices == devices for s in result.steps
    )
    np.testing.assert_array_equal(result.last("bfs"), hops)
    np.testing.assert_array_equal(result.last("sssp"), expected[None, :])
    np.testing.assert_array_equal(result.last("wcc"), np.zeros(n, dtype=np.int32))


def test_canonical_inputs_stay_owned_by_the_caller():
    count = (1 << 18) + 11
    x = np.arange(count, dtype="i4")
    y = (x + 1) % count
    w = (x % 7).astype("u1")
    mat = np.column_stack((x, y, w))
    a = eg.gpu.from_coo(x, y, w)
    b = eg.gpu.from_edgelist(mat)
    _same(a, b)
    for item in (x, y, w, mat):
        assert item.flags.writeable
        assert not np.shares_memory(item, a._col)
        assert not np.shares_memory(item, b._weight)
        item.fill(0)
    assert a._weight[6] == b._weight[6] == 6
    assert a._col[2] == b._col[2] == 3


@pytest.mark.parametrize(
    "dt,base,jump",
    [
        ("i1", -110, 2),
        ("i2", -100, 1),
        ("u1", 20, 2),
        (">i8", -(1 << 63), 3),
        ("<u8", (1 << 64) - 335, 3),
        ("i8", -999999999, 100000000),
    ],
)
def test_dense_and_sparse_labels_at_integer_limits(dt, base, jump):
    labels = np.array([base + j * jump for j in range(101)], dtype=dt)
    x, y = np.indices((101, 101)).reshape((2, -1))
    edges = np.column_stack((labels[x], labels[y])).astype(dt)
    graph, ids = eg.gpu.from_edgelist(edges, relabel=True)
    edges.fill(0)
    np.testing.assert_array_equal(ids, labels)
    _same(graph, eg.gpu.from_coo(x, y))


@pytest.mark.parametrize("dtype", ["i4", "u4", "i8", "u8", ">i8", ">u8"])
def test_sparse_strided_integer_labels_round_trip(dtype):
    limits = np.iinfo(dtype)
    gen = np.random.default_rng(108)
    dt = np.dtype(dtype).newbyteorder("=")
    ids = gen.integers(limits.min, limits.max, 5107, dtype=dt)
    ids[:4] = [limits.min, limits.max, limits.max - 1, limits.min + 1]
    pairs = np.column_stack((ids, np.roll(ids, 1))).astype(dtype)
    rows = pairs[::-1]
    expected, inverse = np.unique(rows.reshape(-1), return_inverse=True)
    a, b = inverse.reshape(-1, 2).T
    graph, original = eg.gpu.from_edgelist(rows, relabel=True, duplicates="last")
    pairs.fill(0)
    np.testing.assert_array_equal(original, expected)
    _same(graph, eg.gpu.from_coo(a, b, duplicates="last"))


@pytest.mark.parametrize("dtype", ["i4", "u4", "i8", "u8"])
@pytest.mark.parametrize("outliers", [0, 2, 31, 32, 33, 61])
def test_ranked_ids_keep_both_extremes_and_the_radix_fallback(dtype, outliers):
    from easygraph.gpu._prepared_graph import _native

    rank = getattr(_native(), "_graph_relabel", None)
    if rank is None:
        pytest.skip("requires the compiled label encoder")
    limits = np.iinfo(dtype)
    middle = 0 if np.dtype(dtype).kind == "i" else int(limits.max) // 2
    raw = np.arange(26057, dtype="i8") % 2161
    values = (raw * 5 + middle - 5023).astype(dtype)
    # Make the sample uninformative about the two tails. Below and
    # above the spill limit, all IDs must still be counted in order.
    for i in range(outliers):
        values[i] = limits.min + i if i % 2 else limits.max - i
    left, right = values[-2::-2], values[::2][:-1]
    packed = rank(left, right)
    assert packed is not None
    a, b, ids = packed
    expected = np.unique(np.concatenate((left, right)))
    np.testing.assert_array_equal(ids, expected)
    assert ids.dtype == np.dtype(dtype) and a.dtype == b.dtype == np.int32
    np.testing.assert_array_equal(ids[a], left)
    np.testing.assert_array_equal(ids[b], right)


@pytest.mark.parametrize("sparse", [False, True])
def test_large_table_preserves_original_ids_on_overlapping_columns(sparse):
    from easygraph.gpu import _edgelist

    n = (1 << 17) + 7
    x = np.arange(n, dtype="i8") % 31731 - 9001
    if sparse:
        x[-2:] = [-(1 << 63), (1 << 63) - 1]
    y = x[::-1]
    a, b, ids = _edgelist._relabel(x, y)
    np.testing.assert_array_equal(np.unique(x), ids)
    np.testing.assert_array_equal(ids[a], x)
    np.testing.assert_array_equal(ids[b], y)


def _decode_numbers():
    from easygraph.gpu._prepared_graph import _native

    parse = getattr(_native(), "_graph_numeric_block", None)
    if parse is None:
        pytest.skip("requires compiled numeric table reader")
    return parse


@pytest.mark.parametrize("sep", [",", "\t"])
def test_mixed_integer_and_real_block_matches_python(sep):
    parse = _decode_numbers()
    low, high = -(2**63), 2**63 - 1
    costs = ["+2", "-0.0", "0.5", "255", "1e-310", ".125", "2.E+1", "1e-400", "0007"]
    text = "\n\t# blank\n" + "\n".join(
        "  " + sep.join([str(low + i), str(high - i), cost]) + " # ok"
        for i, cost in enumerate(costs)
    )
    x, y, w, maximum = parse(text, 3, sep == ",")
    np.testing.assert_array_equal(x, [low + i for i in range(len(costs))])
    np.testing.assert_array_equal(y, [high - i for i in range(len(costs))])
    expected = np.asarray([float(k) for k in costs])
    assert w.tobytes() == expected.tobytes()
    assert maximum == 255
    a, b, w, maximum = parse(text.splitlines()[2], 3, sep == ",")
    assert w.dtype == np.uint8 and maximum == 2
    if sep == ",":
        quoted = parse('"-10","23","0.5"\n81,"2",-0', 3, True)
        np.testing.assert_array_equal(quoted[0], [-10, 81])
        np.testing.assert_array_equal(quoted[2], [0.5, 0.0])
    a, b, w, maximum = parse("# nothing here\n \t\n", 2, sep == ",")
    assert not len(a) and not len(b) and w is None and maximum == 0


@pytest.mark.parametrize(
    "bad",
    [
        "-9223372036854775809,4,0",
        "9223372036854775808,4,0",
        "1,2,9007199254740993",
        "1,2,-1",
        "1,2,0.5x",
        "1,2,1e",
        "1,2,1e500",
        "1,2,NaN",
        "1,2,-.01",
        "1,2,0\x00",
        "1,2",
        '1,2,"0.25"x',
        '1,"2" ,"0.25"',
        '1,\t"2",0.25',
        '1,2,"1.""5"',
    ],
)
def test_numeric_decoder_returns_entire_block_to_python_on_unhandled_field(bad):
    parse = _decode_numbers()
    assert parse("-1,3,1\n" + bad + "\n4,5,6", 3, True) is None


@pytest.mark.parametrize("compressed", [False, True])
def test_file_with_signed_labels_and_comments_at_chunk_boundary(
    tmp_path, monkeypatch, compressed
):
    from easygraph.gpu import _edgelist

    _decode_numbers()
    monkeypatch.setattr(_edgelist, "_TEXT_BLOCK", 19861)
    path = tmp_path / ("sparse.csv.gz" if compressed else "sparse.csv")
    n = 7301
    low, high = -(2**63), 2**63 - 1
    header = "source,target,weight\n"
    data = [f"{low+i},{high-i},{i % 17}" for i in range(n)]
    data.insert(3958, "# gap\n" * 14074)

    def write(extra):
        raw = (header + "\n".join(data) + extra).encode()
        path.write_bytes(gzip.compress(raw) if compressed else raw)
        return io.BytesIO(raw)

    plain = write("")
    a, ids = eg.gpu.from_edgelist(path, relabel=True)
    b, ref = eg.gpu.from_edgelist(plain, relabel=True)
    _same(a, b)
    np.testing.assert_array_equal(ids, ref)
    assert a._weight.dtype == np.uint8
    a.update_weights([(0, len(a) - 1, 257.5)])
    assert a._weight[0] == 257.5 and b._weight[0] == 0
    plain = write('\n-8,9,0.5\n"-3",7,300')
    a, ids = eg.gpu.from_edgelist(path, relabel=True)
    b, ref = eg.gpu.from_edgelist(plain, relabel=True)
    _same(a, b)
    np.testing.assert_array_equal(ids, ref)
    for tail in ("\n-8,9,-2", "\n-8,9,9007199254740992"):
        write(tail)
        with pytest.raises(ValueError):
            eg.gpu.from_edgelist(path, relabel=True)


def test_quoted_header_and_id_round_trip(tmp_path, monkeypatch):
    from easygraph.gpu import _edgelist

    _decode_numbers()
    p = tmp_path / "directed.csv"
    data = ['"source","target","weight"'] + [
        f'"{-i}","{i+1}","{i % 5}"' for i in range(6600)
    ]
    text = "\n".join(data)
    p.write_text(text)
    expected, labels = eg.gpu.from_edgelist(io.StringIO(text), relabel=True)

    def reject(*args, **kw):
        pytest.fail("unexpected per-row parsing")

    monkeypatch.setattr(_edgelist, "_fallback", reject)
    result, ids = eg.gpu.from_edgelist(p, relabel=True)
    _same(result, expected)
    np.testing.assert_array_equal(ids, labels)


@pytest.mark.parametrize("kind", ["text", "records", "matrix"])
def test_byte_costs_can_widen_after_loading_signed_ids(kind):
    data = [(-7, 20, 0), (20, 300, 255)]
    if kind == "text":
        data = io.StringIO("-7,20,0\n20,300,255")
    elif kind == "matrix":
        data = np.asarray(data, dtype=">i8")
    g, ids = eg.gpu.from_edgelist(data, relabel=True)
    np.testing.assert_array_equal(ids, [-7, 20, 300])
    assert g._weight.dtype == np.uint8
    if kind == "matrix":
        data.fill(8)
    np.testing.assert_array_equal(g._weight, [0, 255])
    g.update_weights([(0, 1, 1024)])
    np.testing.assert_array_equal(g._weight, [1024, 255])
    g.update_weights([(1, 2, 0.5)])
    np.testing.assert_array_equal(g._weight, [1024, 0.5])
