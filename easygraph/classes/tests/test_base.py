import sys

import pytest


np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy")

import easygraph as eg


@pytest.fixture(scope="module")
def pd():
    return pytest.importorskip("pandas")


def _assert_unit_weight_graph(graph, expected):
    assert not graph.is_directed()
    assert graph.nodes == expected.nodes
    assert sorted(graph.edges) == sorted(
        (u, v, {"weight": 1}) for u, v, _ in expected.edges
    )


class TestConvertNumpyArray:
    def test_identity_graph_array(self):
        G = eg.complete_graph(5)
        A = eg.to_numpy_array(G)
        assert A.sum() > 0
        for convert in (eg.from_numpy_array, eg.to_easygraph_graph):
            for target in (eg.Graph(), eg.Graph([(8, 9)])):
                restored = convert(A, create_using=target)
                assert restored is target
                _assert_unit_weight_graph(restored, G)


class TestConvertPandas:
    def test_from_edgelist_multi_attr(self, pd):
        df = pd.DataFrame(
            [[4, 7, "A", "D"], [7, 1, "B", "A"], [10, 9, "C", "E"]],
            columns=["weight", "cost", 0, "b"],
        )
        G = eg.from_pandas_edgelist(df, 0, "b", ["weight", "cost"])
        assert not G.is_directed()
        assert set(G.nodes) == {"A", "B", "C", "D", "E"}
        assert G.number_of_edges() == 3
        assert G["A"]["D"] == {"weight": 4, "cost": 7}
        assert G["B"]["A"] == {"weight": 7, "cost": 1}
        assert G["E"]["C"] == {"weight": 10, "cost": 9}

    def test_from_adjacency(self, pd):
        labels = ["A", "B", "C", "D"]
        df = pd.DataFrame(0, index=labels, columns=labels, dtype=np.intp)
        df.loc["A", "B"] = 1
        df.loc["B", "C"] = 1
        df = df[["A", "C", "B", "D"]]
        G = eg.from_pandas_adjacency(df, create_using=eg.DiGraph())
        assert G.is_directed()
        assert list(G.nodes) == labels
        assert G.edges == [("A", "B", {"weight": 1}), ("B", "C", {"weight": 1})]


class TestConvertScipy:
    def setup_method(self):
        self.G1 = eg.complete_graph(3)

    @pytest.mark.skipif(
        sys.version_info < (3, 8), reason="requires python3.8 or higher"
    )
    def test_from_scipy(self):
        data = sp.sparse.csr_matrix([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        G = eg.from_scipy_sparse_matrix(data)
        _assert_unit_weight_graph(G, self.G1)


def test_from_edgelist():
    edgelist = [(0, 1), (1, 2)]
    G = eg.from_edgelist(edgelist)
    assert sorted((u, v) for u, v, _ in G.edges) == [(0, 1), (1, 2)]


def test_from_dict_of_lists():
    d = {0: [1], 1: [2]}
    G = eg.to_easygraph_graph(d)
    assert sorted((u, v) for u, v, _ in G.edges) == [(0, 1), (1, 2)]


def test_from_dict_of_dicts():
    d = {0: {1: {}}, 1: {2: {}}}
    G = eg.to_easygraph_graph(d)
    assert sorted((u, v) for u, v, _ in G.edges) == [(0, 1), (1, 2)]


def test_from_numpy_array():
    G = eg.complete_graph(3)
    A = eg.to_numpy_array(G)
    G2 = eg.from_numpy_array(A)
    _assert_unit_weight_graph(G2, G)


@pytest.mark.parametrize(
    "edge_attr, expected",
    [
        (
            True,
            [(0, 1, {"weight": 0.5, "cost": 4}), (1, 2, {"weight": 0.7, "cost": 9})],
        ),
        ("weight", [(0, 1, {"weight": 0.5}), (1, 2, {"weight": 0.7})]),
    ],
)
def test_from_pandas_edgelist(pd, edge_attr, expected):
    df = pd.DataFrame(
        {"source": [0, 1], "target": [1, 2], "weight": [0.5, 0.7], "cost": [4, 9]}
    )
    G = eg.from_pandas_edgelist(
        df, source="source", target="target", edge_attr=edge_attr
    )
    assert not G.is_directed()
    assert G.edges == expected


def test_from_pandas_adjacency(pd):
    df = pd.DataFrame([[0, 1], [1, 0]], columns=["A", "B"], index=["A", "B"])
    G = eg.from_pandas_adjacency(df)
    assert not G.is_directed()
    assert G.edges == [("A", "B", {"weight": 1})]


def test_from_scipy_sparse_matrix():
    mat = sp.sparse.csr_matrix([[0, 7, 0], [7, 0, 1], [0, 1, 0]])
    G = eg.from_scipy_sparse_matrix(mat)
    assert not G.is_directed()
    assert G.edges == [(0, 1, {"weight": 7}), (1, 2, {"weight": 1})]
    G = eg.from_scipy_sparse_matrix(mat, edge_attribute="cost")
    assert G[0][1] == {"cost": 7}


def test_invalid_dict_type():
    class NotGraph:
        pass

    with pytest.raises(eg.EasyGraphError):
        eg.to_easygraph_graph(NotGraph())
