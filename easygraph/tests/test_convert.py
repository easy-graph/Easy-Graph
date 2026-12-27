import easygraph as eg
import pytest


@pytest.fixture(scope="module")
def pd():
    return pytest.importorskip("pandas", reason="DataFrame conversions require pandas")


def assert_complete_unit_graph(G, n):
    assert not G.is_directed()
    assert list(G) == list(range(n))
    assert G.edges == [
        (u, v, {"weight": 1}) for u in range(n) for v in range(u + 1, n)
    ]


class TestConvertNumpyArray:
    def test_identity_graph_array(self):
        "Conversion from graph to array to graph."
        import numpy as np

        A = eg.to_numpy_array(eg.complete_graph(5))
        np.testing.assert_array_equal(A, np.ones((5, 5)) - np.eye(5))
        for convert in (eg.from_numpy_array, eg.to_easygraph_graph):
            target = eg.Graph()
            target.add_edge(0, 0, weight=9)
            target.add_node("stale")
            assert convert(A, create_using=target) is target
            assert_complete_unit_graph(target, 5)


class TestConvertPandas:
    def test_from_edgelist_multi_attr(self, pd):
        df = pd.DataFrame(
            {
                "weight": [4, 7, 10],
                "cost": [7, 1, 9],
                0: ["A", "B", "C"],
                "b": ["D", "A", "E"],
            }
        )
        G = eg.from_pandas_edgelist(df, 0, "b", ["weight", "cost"])
        assert not G.is_directed()
        assert list(G) == ["A", "D", "B", "C", "E"]
        assert len(G.edges) == 3
        assert G["E"]["C"] == {"cost": 9, "weight": 10}
        assert G["B"]["A"] == {"cost": 1, "weight": 7}
        assert G["A"]["D"] == {"cost": 7, "weight": 4}

    def test_from_adjacency(self, pd):
        labels = ["C", "A", "B", "isolate"]
        df = pd.DataFrame(0, index=labels, columns=["A", "C", "B", "isolate"])
        df.loc["A", "B"] = 2
        df.loc["B", "C"] = 3
        G = eg.from_pandas_adjacency(df, create_using=eg.DiGraph())
        assert G.is_directed()
        assert list(G) == labels
        assert G.edges == [("A", "B", {"weight": 2}), ("B", "C", {"weight": 3})]


class TestConvertScipy:
    def test_from_scipy(self):
        from scipy.sparse import csr_matrix

        data = csr_matrix([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        assert_complete_unit_graph(eg.from_scipy_sparse_matrix(data), 3)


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
    assert_complete_unit_graph(eg.from_numpy_array(A), 3)


def test_from_pandas_edgelist(pd):
    df = pd.DataFrame({"source": [0, 1], "target": [1, 2], "weight": [0.5, 0.7]})
    G = eg.from_pandas_edgelist(df, source="source", target="target", edge_attr=True)
    assert not G.is_directed()
    assert G.edges == [(0, 1, {"weight": 0.5}), (1, 2, {"weight": 0.7})]


def test_from_pandas_adjacency(pd):
    df = pd.DataFrame([[0, 1], [1, 0]], columns=["A", "B"], index=["A", "B"])
    G = eg.from_pandas_adjacency(df)
    assert not G.is_directed()
    assert G.edges == [("A", "B", {"weight": 1})]


def test_from_scipy_sparse_matrix():
    from scipy.sparse import csr_matrix

    mat = csr_matrix([[0, 2, 0], [2, 0, 3], [0, 3, 0]])
    G = eg.from_scipy_sparse_matrix(mat)
    assert G.edges == [(0, 1, {"weight": 2}), (1, 2, {"weight": 3})]


def test_invalid_dict_type():
    class NotGraph:
        pass

    with pytest.raises(eg.EasyGraphError):
        eg.to_easygraph_graph(NotGraph())
