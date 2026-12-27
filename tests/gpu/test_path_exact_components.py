from math import inf
from sys import float_info

import pytest

import easygraph as eg


pytest.importorskip("cpp_easygraph")


def test_spfa_rounding_depends_only_on_reachable_edges():
    graph = eg.DiGraphC()
    graph.add_weighted_edges_from([(0, 1, 2**53), (1, 2, 1), (2, 3, 1)])
    graph.add_nodes_from([4, 5])
    before = eg.Spfa(graph, 0)
    assert before[3:] == [2**53, inf, inf]

    graph.add_edge(4, 5, weight=-1)
    assert eg.Spfa(graph, 0) == before
    graph.add_edge(5, 3, weight=0)  # Even in the same weak component.
    assert eg.Spfa(graph, 0) == before
    graph.remove_edge(4, 5)
    assert eg.Spfa(graph, 0) == before

    # A negative edge reached after both rounded additions needs their low bits.
    graph.add_edge(3, 4, weight=-(2**53))
    assert eg.Spfa(graph, 0)[4] == 2


def test_spfa_overflow_cannot_hide_a_reachable_negative_edge():
    graph = eg.DiGraphC()
    large = float_info.max
    graph.add_weighted_edges_from([(0, 1, large), (1, 2, large), (2, 3, -large)])
    assert eg.Spfa(graph, 0) == [0, large, inf, large]


def test_floyd_keeps_independent_components_at_their_own_precision():
    graph = eg.DiGraphC()
    graph.add_nodes_from([0, "a", 1, "b", 2, "c", 3, "d"])
    # Either order of the intermediate vertices loses one unit at each end.
    graph.add_weighted_edges_from([(0, 1, 1), (1, 2, 2**53), (2, 3, 1)])
    before = eg.Floyd(graph)[0]
    assert before[3] == 2**53
    # A rounded shortcut would be too cheap and survive the exact replay.
    graph.add_weighted_edges_from(
        [("a", "b", 1e20), ("b", "c", 0.1), ("c", "d", -1e20)]
    )
    rows = eg.Floyd(graph)
    assert rows[0] == before
    assert rows["a"]["d"] == 0.1
    assert rows["d"]["a"] == rows["a"][0] == inf

    graph.add_edge("d", "a", weight=-0.2)
    with pytest.raises(ValueError, match="Negative weight cycle"):
        eg.Floyd(graph)


@pytest.mark.parametrize("method", ["bellman-ford", "floyd-warshall"])
def test_mean_of_equal_fractional_distances(method):
    graph = eg.GraphC()
    graph.add_weighted_edges_from([(0, 1, 0.1), (1, 2, 0.1), (2, 0, 0.1)])
    assert eg.average_shortest_path_length(graph, "weight", method) == 0.1
