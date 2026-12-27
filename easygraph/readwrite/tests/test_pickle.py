#!/usr/bin/env python3
"""
pickle read / write tests
"""

import pickle

import pytest

import easygraph as eg


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph])
def test_read_legacy_graph(tmp_path, kind):
    graph = kind()
    graph.add_edge("a", "b", weight=3)
    graph.add_node("isolated")
    if kind is eg.Graph:
        # Reading edges before saving also cached the old plain dictionaries.
        graph["a"]["b"] = graph["b"]["a"] = {"weight": 3}
        assert graph.edges[0][-1] is graph["a"]["b"]
    # 1.6.3 predates mutation tracking and omitted device on directed graphs.
    del graph._mutation_generation
    if graph.is_directed():
        del graph.device
    path = tmp_path / "legacy.pkl"
    eg.write_pickle(path, graph)
    restored = eg.read_pickle(path)

    assert restored.device == "cpu" and "isolated" in restored
    edge = restored["a"]["b"]
    reverse = restored.pred["b"]["a"] if restored.is_directed() else restored["b"]["a"]
    assert edge is reverse
    if restored.is_multigraph():
        edge = edge[0]
    else:
        assert eg.single_source_dijkstra(restored, "a")["b"] == 3
        assert restored.edges[0][-1] is edge
    assert restored.degree()["a"] == 3
    edge["weight"] = 7
    assert restored.degree()["a"] == 7
    if not restored.is_multigraph():
        assert eg.single_source_dijkstra(restored, "a")["b"] == 7


def test_read_legacy_hypergcn_projection():
    graph = eg.Graph()
    graph.add_edge(0, 1, weight=0.5)
    del graph._mutation_generation
    # In 1.6.3 the propagation loops existed only in this representation.
    projection = ([(0, 1), (0, 0), (1, 1)], [0.5, 1.0, 1.0])
    graph.cache["e_both_side"] = projection
    restored = pickle.loads(pickle.dumps(graph))
    assert restored.e_both_side == projection
    assert restored.number_of_edges() == 1


class TestPickle:
    @classmethod
    def setup_class(cls):
        cls.data = """*network Tralala\n*vertices 4\n   1 "A1"         0.0938 0.0896   ellipse x_fact 1 y_fact 1\n   2 "Bb"         0.8188 0.2458   ellipse x_fact 1 y_fact 1\n   3 "C"          0.3688 0.7792   ellipse x_fact 1\n   4 "D2"         0.9583 0.8563   ellipse x_fact 1\n*arcs\n1 1 1  h2 0 w 3 c Blue s 3 a1 -130 k1 0.6 a2 -130 k2 0.6 ap 0.5 l "Bezier loop" lc BlueViolet fos 20 lr 58 lp 0.3 la 360\n2 1 1  h2 0 a1 120 k1 1.3 a2 -120 k2 0.3 ap 25 l "Bezier arc" lphi 270 la 180 lr 19 lp 0.5\n1 2 1  h2 0 a1 40 k1 2.8 a2 30 k2 0.8 ap 25 l "Bezier arc" lphi 90 la 0 lp 0.65\n4 2 -1  h2 0 w 1 k1 -2 k2 250 ap 25 l "Circular arc" c Red lc OrangeRed\n3 4 1  p Dashed h2 0 w 2 c OliveGreen ap 25 l "Straight arc" lc PineGreen\n1 3 1  p Dashed h2 0 w 5 k1 -1 k2 -20 ap 25 l "Oval arc" c Brown lc Black\n3 3 -1  h1 6 w 1 h2 12 k1 -2 k2 -15 ap 0.5 l "Circular loop" c Red lc OrangeRed lphi 270 la 180"""
        cls.G = eg.MultiDiGraph()
        cls.G.add_nodes_from(["A1", "Bb", "C", "D2"])
        cls.G.add_edges_from(
            [
                ("A1", "A1"),
                ("A1", "Bb"),
                ("A1", "C"),
                ("Bb", "A1"),
                ("C", "C"),
                ("C", "D2"),
                ("D2", "Bb"),
            ]
        )

        cls.G.graph["name"] = "Tralala"

    def test_read_pickle(self, tmp_path):
        path = tmp_path / "stdlib.pkl"
        path.write_bytes(pickle.dumps(self.G))
        G = eg.read_pickle(path)
        assert G.graph == self.G.graph
        assert G.nodes == self.G.nodes
        assert G.edges == self.G.edges

    def test_write_pickle(self, tmp_path):
        G = eg.parse_pajek(self.data)
        path = tmp_path / "pajek.pkl"
        eg.write_pickle(path, G)
        Gin = eg.read_pickle(path)
        assert type(Gin) is eg.MultiDiGraph
        assert Gin.graph == G.graph == self.G.graph
        assert Gin.nodes == G.nodes
        assert Gin.edges == G.edges
