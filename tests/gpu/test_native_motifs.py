"""Native ESU can return the original node objects on sparse and directed graphs."""

import pytest


@pytest.fixture(scope="module")
def cpp():
    module = pytest.importorskip("cpp_easygraph")
    # The source directory alone is an importable namespace package.
    if getattr(module, "__file__", None) is None:
        pytest.skip("requires a compiled native extension")
    return module


@pytest.mark.parametrize("directed", [False, True])
def test_motifs_keep_labels_and_skip_reverse_duplicates(cpp, directed):
    g = cpp.DiGraph() if directed else cpp.Graph()
    center = (2, "x")
    labels = [7, center, "7", 1 << 48]
    g.add_nodes_from(labels)
    g.add_edges_from([(center, 7), (center, "7"), (7, center), (7, 7)])
    expected = [{7, center, "7"}]
    assert cpp.cpp_enumerate_subgraph(g, 3) == expected
    assert cpp.cpp_random_enumerate_subgraph(g, 3, [1, 1, 1]) == expected
    assert cpp.cpp_random_enumerate_subgraph(g, 3, [1, 0, 1]) == []
    assert {frozenset(m) for m in cpp.cpp_enumerate_subgraph(g, 1)} == {
        frozenset([v]) for v in labels
    }
    assert cpp.cpp_enumerate_subgraph(g, 4) == []
    with pytest.raises(ValueError, match="positive"):
        cpp.cpp_enumerate_subgraph(g, -1)
    with pytest.raises(ValueError, match="probability"):
        cpp.cpp_random_enumerate_subgraph(g, 2, [1, float("nan")])


def test_sparse_motif_above_fixed_bitset_range(cpp):
    g = cpp.Graph()
    n = (1 << 16) + 3
    g.add_nodes_from(range(n))
    g.add_edges_from([(n - 3, n - 2), (n - 2, n - 1)])
    assert cpp.cpp_enumerate_subgraph(g, 3) == [{n - 3, n - 2, n - 1}]


def test_native_hub_has_exactly_one_result_per_pair_of_leaves(cpp):
    g = cpp.Graph()
    g.add_edges_from([(0, v) for v in range(1, 24)])
    motifs = cpp.cpp_enumerate_subgraph(g, 3)
    assert len(motifs) == 23 * 22 // 2
    assert {frozenset(m) for m in motifs} == {
        frozenset([0, u, v]) for u in range(1, 24) for v in range(1, u)
    }
