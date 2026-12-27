"""A None endpoint must not change topology or subsequent queries."""

import pytest

import easygraph as eg


@pytest.mark.parametrize("constructor", [eg.Graph, eg.DiGraph])
def test_invalid_single_node_and_edge_do_not_publish_the_other_endpoint(constructor):
    graph = constructor()
    with pytest.raises(AssertionError, match="None"):
        graph.add_node(None)
    for u, v in ((None, "new"), ("new", None), (None, None)):
        with pytest.raises(AssertionError, match="None"):
            graph.add_edge(u, v)
        with pytest.raises(AssertionError, match="None"):
            graph.add_weighted_edge(u, v, 5)
        assert not graph and not graph.adj
        if graph.is_directed():
            assert not graph.pred
    graph.add_weighted_edge("new", 0, 5)
    assert list(graph) == ["new", 0]
    assert graph.size(weight="weight") == 5


@pytest.mark.parametrize("constructor", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("count", [1, 1024])
def test_batch_commits_only_the_valid_prefix(constructor, count):
    graph = constructor()
    assert graph.size() == 0
    with pytest.raises(ValueError, match="None"):
        graph.add_edges_from([(0, 1), ("new", None), (2, 3)])
    assert graph.size() == 1
    assert list(graph) == [0, 1]

    # A long generator can switch to the native reader partway through.
    def records():
        for i in range(1, count + 1):
            yield i, i + 1, 2
        yield "new", None, 3
        yield "last", "valid", 4

    edges = records()
    with pytest.raises(ValueError, match="None"):
        graph.add_weighted_edges_from(edges)
    assert next(edges) == ("last", "valid", 4)
    assert graph.size(weight="weight") == 1 + count * 2
    assert list(graph) == list(graph.adj) == list(range(count + 2))
    if graph.is_directed():
        assert list(graph.pred) == list(graph)
        assert graph.pred[count + 1][count] is graph[count][count + 1]


@pytest.mark.parametrize("constructor", [eg.Graph, eg.DiGraph])
def test_add_edges_reports_invalid_record_and_continues(constructor, capsys):
    graph = constructor()
    graph.add_edges([(0, 1), ("new", None), (1, 2)])
    assert "None" in capsys.readouterr().out
    assert list(graph) == [0, 1, 2]
    assert graph.size() == 2
