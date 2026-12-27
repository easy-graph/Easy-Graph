"""Corner cases for basic Graph edge insertion."""

import pytest

import easygraph as eg


def test_iter():
    g = eg.Graph()
    with pytest.raises(AssertionError, match="Nodes can not be None"):
        g.add_edge(None, None)
    assert not len(g)
    g.add_edge(True, False)
    g.add_edge(0b1000, 100)
    assert list(g) == [True, False, 8, 100]
    assert g.has_edge(True, False)
    assert g.has_edge(8, 100)


@pytest.mark.parametrize("constructor", [eg.Graph, eg.DiGraph])
def test_cached_sizes_are_separate_and_follow_attribute_updates(constructor):
    g = constructor()
    g.add_weighted_edges_from([(1, 2, 2), (2, 1, 3), (2, 2, 5)], cost=4)
    directed = g.is_directed()
    assert g.size(weight="weight") == (10 if directed else 8)
    assert g.number_of_edges() == (3 if directed else 2)
    assert g.size(weight="cost") == (12 if directed else 8)
    assert g.degree(weight=None)[2] == (4 if directed else 3)
    g[1][2]["cost"] = 8
    assert g.size(weight="cost") == (16 if directed else 12)
    assert g.number_of_edges() == (3 if directed else 2)
    if directed:
        assert g.pred[2][1] is g[1][2]


def test_unweighted_counts_do_not_materialize_edge_tuples():
    g = eg.Graph()
    g.add_edges_from([(2, 1), (3, 2), (4, 4)])
    assert g.size() == 3
    assert g.degree(weight=None) == {2: 2, 1: 1, 3: 1, 4: 2}
    assert g.cache.get("edges") is None
