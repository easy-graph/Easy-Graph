"""Regression tests for matrix weights and incremental graph construction."""

import pytest

import easygraph as eg

from easygraph._state_tracking import subscribe


np = pytest.importorskip("numpy")


def test_parallel_integer_sum_across_int64_limit():
    pytest.importorskip("scipy.sparse")
    g = eg.MultiGraph()
    g.add_edge(0, 1, weight=2**62)
    g.add_edge(0, 1, weight=2**62)
    assert int(eg.to_numpy_array(g)[0, 1]) == 2**63
    assert int(eg.to_scipy_sparse_array(g)[0, 1]) == 2**63

    # The low bit would be lost if the sum went through a float.
    g.add_edge(0, 1, weight=np.int64(1))
    for export in (eg.to_numpy_array, eg.to_scipy_sparse_array):
        result = export(g, dtype=np.uint64)
        assert result.dtype == np.uint64
        assert int(result[0, 1]) == 2**63 + 1


def test_parallel_sum_ignores_nan_weights():
    g = eg.MultiDiGraph()
    g.add_edge(0, 1, weight=np.nan)
    g.add_edge(0, 1, weight=2.5)
    g.add_edge(1, 1, weight=np.nan)
    dense = eg.to_numpy_array(g, nonedge=-1)
    np.testing.assert_array_equal(dense, [[-1, 2.5], [-1, 0]])


def test_scipy_duplicates_publish_only_the_combined_weight():
    sp = pytest.importorskip("scipy.sparse")
    a = sp.coo_matrix(([2, 3], ([0, 0], [1, 1])), shape=(2, 2))
    g = eg.DiGraph()
    seen = []

    def observe(graph, *_):
        if graph.has_edge(0, 1):
            seen.append(graph[0][1]["weight"])

    unsubscribe = subscribe(g, observe)
    try:
        eg.from_scipy_sparse_matrix(a, create_using=g)
    finally:
        unsubscribe()
    assert seen == [5]


def test_noncanonical_coo_stream_publishes_before_next_value():
    g = eg.DiGraph()

    def weights():
        yield 2**62
        assert g.get_edge_data(0, 1) == {"cost": 2**62}
        yield 4
        assert list(g[0]) == [1, 0]
        yield 2**62 + 1

    class Stream:
        shape = (2, 2)
        format = "coo"
        has_canonical_format = False
        row = [0, 0, 0]
        col = [1, 0, 1]
        data = weights()

        def tocoo(self):
            return self

    eg.from_scipy_sparse_matrix(Stream(), create_using=g, edge_attribute="cost")
    assert g[0] == {1: {"cost": 2**63 + 1}, 0: {"cost": 4}}


def test_noncanonical_csr_subclass_keeps_prefix_on_error():
    sp = pytest.importorskip("scipy.sparse")

    class Stream(sp.csr_matrix):
        pass

    class Weights:
        def __getitem__(self, index):
            if index == 0:
                return 7
            raise RuntimeError("second weight")

    a = Stream(([7, 8], [1, 0], [0, 2, 2]), shape=(2, 2))
    a.data = Weights()
    g = eg.DiGraph()
    with pytest.raises(RuntimeError, match="second weight"):
        eg.from_scipy_sparse_matrix(a, create_using=g)
    assert g.edges == [(0, 1, {"weight": 7})]


@pytest.mark.parametrize("field", [[("n", "i4")], ("i4", (2,))])
def test_unsupported_record_field_preserves_target(field):
    a = np.ones((1, 1), dtype=[("x", field)])
    g = eg.DiGraph(name="old")
    g.add_node("a", color="blue")
    g.add_edge("a", "b", weight=7)
    before = g._mutation_generation
    with pytest.raises(TypeError) as error:
        eg.from_numpy_array(a, create_using=g)
    assert g.nodes == {"a": {"color": "blue"}, "b": {}}
    assert g.edges == [("a", "b", {"weight": 7})]
    assert g.graph == {"name": "old"}
    assert g._mutation_generation == before
    assert "x" in str(error.value)
