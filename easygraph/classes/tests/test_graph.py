"""Run the public graph examples as isolated tests, including on headless hosts."""

import pytest

import easygraph as eg


def test_karate_club_plots(monkeypatch):
    import matplotlib.pyplot as plt

    from easygraph.datasets import get_graph_karateclub

    # These public functions call show() internally. Do not start a GUI
    # event loop during test collection or leave figures in another test.
    before = set(plt.get_fignums())
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    try:
        graph = get_graph_karateclub()
        spanners = eg.common_greedy(graph, 5)
        assert len(set(spanners)) == 5
        eg.draw_SHS_center(graph, spanners)
        eg.plot_Followers(graph, spanners)
        assert len(shown) == 2
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


def test_mixed_labels_and_edge_attribute_updates():
    graph = eg.Graph()
    graph.add_edge(1, 2)
    graph.add_edges([(2, 3), (1, 3), (3, 4), (4, 5), ((1, 2), (3, 4))])
    graph.add_node("hello world")
    graph.add_node("Jack", node_attr={"age": 10, "gender": "M"})
    graph.remove_nodes(["hello world"])
    graph.remove_edge(4, 5)
    assert "hello world" not in graph and "Jack" in graph
    assert len(graph) == 8
    assert set(graph[1]) == {2, 3}
    assert set(graph.neighbors(2)) == {1, 3}
    assert graph.size() == 5
    graph.add_edges(
        [(1, 2), (2, 3), (1, 3), (3, 4), (4, 5)],
        edges_attr=[{"weight": w} for w in [20, 10, 15, 8, 12]],
    )
    graph.add_node(6)
    assert graph.degree() == graph.degree(weight="weight")
    assert graph.degree()[3] == 33
    assert graph.size(weight="weight") == pytest.approx(66)
    indexed, position, label = graph.to_index_node_graph()
    assert all(label[position[node]] == node for node in graph)
    assert indexed[position[3]][position[4]]["weight"] == 8
    duplicate = graph.copy()
    assert duplicate.adj == graph.adj
    duplicate[1][2]["weight"] = 2
    assert graph[1][2]["weight"] == 20
    assert set(eg.effective_size(graph)) == set(graph)
