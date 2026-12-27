"""Repeated compact WCC results must survive reuse of the traversal arena."""

import numpy as np
import pytest


pytestmark = pytest.mark.gpu


def _fixture(n, name):
    sparse = pytest.importorskip("scipy.sparse")
    ids = np.arange(n, dtype=np.int32)
    if name in {"connected", "threshold", "dense", "isolates"}:
        count = {
            "connected": 0,
            "threshold": n // 48,
            "dense": n // 48 + 1,
            "isolates": n - 1,
        }[name]
        x, y = ids, np.where(ids >= n - count, ids, 0)
    elif name == "boundary":
        # High-degree rows, halves of different sizes, components crossing
        # the cut and an isolated tail. Include the self-loop on zero.
        x = np.concatenate((ids[:-1], ids[:-2], ids[1:-1]))
        y = np.concatenate((ids[:-1] % 97, ids[1:-1], ids[:-2]))
    elif name == "forest":
        # Two cross-tree edges are third in their rows, outside the
        # common sample. The two row ranges supply different merges.
        a, b, c = (np.array([i, i + 1, n - 110 + i]) for i in (10, 20, 30))
        leaves = np.setdiff1d(ids, np.concatenate((a, b, c)))
        x, y = list(leaves), [0] * len(leaves)
        for group in (a, b, c):
            for item in group:
                x.extend([item] * len(group))
                y.extend(group)
        x.extend([a[0], b[-1]])
        y.extend([b[0], c[0]])
    else:
        assert name == "tiles"
        # Some arcs only get processed in the tiled tail pass.
        x, y = np.ones(n - 1, dtype=np.int32), ids[:-1]
    matrix = sparse.csr_matrix((np.ones(len(x), "i4"), (x, y)), shape=(n, n))
    if name in {"tiles", "boundary"}:
        matrix = matrix.maximum(matrix.T).tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix, name not in {"tiles", "boundary"}


def _check(native, devices, n, case, incoming):
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    graph, directed = _fixture(n, case)
    count, groups = csgraph.connected_components(graph, directed=False)
    first = np.full(count, n, dtype="i4")
    np.minimum.at(first, groups, np.arange(n, dtype="i4"))
    expected = first[groups]
    args = (graph.indptr, graph.indices, None, incoming, directed)
    ctor = native._compact_snapshot if len(devices) == 1 else native._CompactPair
    layout = ctor(*devices, *args)
    labels = layout.query("wcc")[0]
    assert labels.dtype == np.int32 and labels.flags.writeable
    np.testing.assert_array_equal(labels, expected)
    labels[0] = -17
    layout.query("bfs", 0)
    repeat = layout.query("wcc")[0]
    del layout
    assert labels[0] == -17 and not np.shares_memory(labels, repeat)
    np.testing.assert_array_equal(labels[1:], expected[1:])
    np.testing.assert_array_equal(repeat, expected)


CASES = [
    (65535, "forest", False),
    (65536, "connected", False),
    (65537, "threshold", False),
    (65538, "dense", False),
    (65539, "forest", False),
    (65543, "isolates", True),
    (131075, "tiles", False),
    (131099, "boundary", True),
    (196611, "forest", True),
]


@pytest.mark.parametrize("devices", [(0,), (1, 0)])
@pytest.mark.parametrize("n,case,incoming", CASES)
def test_snapshot_forest(devices, n, case, incoming):
    native = pytest.importorskip("cpp_easygraph")
    probe = getattr(native, "_compact_cooperative", None)
    if probe is None or not all(probe(device) for device in devices):
        pytest.skip("needs the selected cooperative CUDA devices")
    _check(native, devices, n, case, incoming)


def test_native_sample_requires_one_tree_and_valid_endpoints():
    native = pytest.importorskip("cpp_easygraph")
    probe = getattr(native, "_compact_connected", None)
    if probe is None or not native._compact_cooperative(0):
        pytest.skip("requires the compiled connectivity check on CUDA")
    rng = np.random.default_rng(917)
    for n in (1, 2, 31, 32, 33, 127, 257, 65537):
        ids = np.arange(n, dtype="i4")
        edges = np.column_stack((ids // 2, np.full(n, -1, dtype="i4")))
        assert probe(0, edges.ravel())
        if n > 1:
            edges[-1, 0] = n - 1
            assert not probe(0, edges.ravel())
            edges[-1, 1] = rng.integers(n - 1)
            assert probe(0, edges.ravel())
        for pos, bad in ((0, -1), (0, n), (1, -2), (1, 2**31 - 1)):
            broken = edges.copy()
            broken[-1, pos] = bad
            assert not probe(0, broken.ravel())
    for bad in (
        np.empty(0, "i4"),
        np.zeros(3, "i4"),
        np.zeros(4, "i8"),
        np.zeros(4, "i4")[::2],
        np.zeros((2, 2), "i4"),
    ):
        with pytest.raises((ValueError, TypeError)):
            probe(0, bad)
