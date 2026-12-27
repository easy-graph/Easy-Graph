import unittest

import easygraph as eg


class TestEgoGraph(unittest.TestCase):
    def setUp(self):
        self.simple_graph = eg.Graph()
        self.simple_graph.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 4)])

        self.directed_graph = eg.DiGraph()
        self.directed_graph.add_edges_from([(0, 1), (1, 2), (2, 3)])

        self.weighted_graph = eg.Graph()
        self.weighted_graph.add_edges_from(
            [(0, 1, {"weight": 1}), (1, 2, {"weight": 2}), (2, 3, {"weight": 3})]
        )

        self.disconnected_graph = eg.Graph()
        self.disconnected_graph.add_edges_from([(0, 1), (2, 3)])

        self.single_node_graph = eg.Graph()
        self.single_node_graph.add_node(42)

    def test_simple_graph_radius_1(self):
        ego = eg.functions.community.ego_graph(self.simple_graph, 2, radius=1)
        self.assertSetEqual(set(ego.nodes), {1, 2, 3})

    def test_simple_graph_radius_2(self):
        ego = eg.functions.community.ego_graph(self.simple_graph, 2, radius=2)
        self.assertSetEqual(set(ego.nodes), {0, 1, 2, 3, 4})

    def test_directed_graph(self):
        ego = eg.functions.community.ego_graph(self.directed_graph, 1, radius=1)
        self.assertSetEqual(set(ego.nodes), {1, 2})

    def test_weighted_graph_with_distance(self):
        ego = eg.functions.community.ego_graph(
            self.weighted_graph, 0, radius=2, distance="weight"
        )
        self.assertSetEqual(set(ego.nodes), {0, 1})

    def test_disconnected_graph(self):
        ego = eg.functions.community.ego_graph(self.disconnected_graph, 0, radius=1)
        self.assertSetEqual(set(ego.nodes), {0, 1})

    def test_single_node_graph(self):
        ego = eg.functions.community.ego_graph(self.single_node_graph, 42, radius=1)
        self.assertSetEqual(set(ego.nodes), {42})

    def test_center_false(self):
        ego = eg.functions.community.ego_graph(
            self.simple_graph, 2, radius=1, center=False
        )
        self.assertSetEqual(set(ego.nodes), {1, 3})

    def test_empty_graph(self):
        G = eg.Graph()
        G.add_node("x")
        ego = eg.functions.community.ego_graph(G, "x", radius=1)
        self.assertSetEqual(set(ego.nodes), {"x"})

    def test_mixed_directions_and_distance_bound(self):
        for cls in (eg.DiGraph, *self._native("DiGraphC")):
            graph = cls()
            graph.add_edges_from(
                [
                    (1, 0, {"cost": 2, "weight": 10}),
                    (0, 1, {"cost": 9, "weight": 11}),
                    (1, 2, {"cost": 0, "weight": 5}),
                    (2, 3, {"cost": 1}),
                    (4, 0, {"cost": 1}),
                ]
            )
            with self.subTest(cls=cls.__name__):
                self.assertEqual(set(eg.ego_graph(graph, 0)), {0, 1})
                self.assertEqual(set(eg.ego_graph(graph, 0, radius=1.5)), {0, 1})
                self.assertEqual(
                    set(eg.ego_graph(graph, 0, undirected=True)), {0, 1, 4}
                )
                sub = eg.ego_graph(
                    graph, 0, radius=2, undirected=True, distance="cost", center=False
                )
                self.assertIs(type(sub), type(graph))
                self.assertEqual(set(sub), {1, 2, 4})
                self.assertTrue(sub.has_edge(1, 2))
                self.assertFalse(sub.has_edge(2, 1))
                self.assertEqual(sub[1][2]["weight"], 5)
                self.assertEqual(
                    set(eg.ego_graph(graph, 1, 0, distance="cost")), {1, 2}
                )
                self.assertEqual(set(eg.ego_graph(graph, 1, 0, center=False)), set())
                self.assertEqual(set(eg.ego_graph(graph, 1, -1)), set())
                self.assertEqual(set(graph), set(range(5)))

    def test_missing_center(self):
        for cls in (eg.Graph, eg.DiGraph, *self._native("GraphC", "DiGraphC")):
            graph = cls()
            graph.add_edge(1, 2)
            for center in (True, False):
                with self.subTest(cls=cls.__name__, center=center):
                    with self.assertWarnsRegex(UserWarning, "Center node '1'"):
                        result = eg.ego_graph(
                            graph, "1", center=center, undirected=True
                        )
                    self.assertIs(type(result), type(graph))
                    self.assertEqual(len(result), 0)
                    self.assertEqual(set(graph), {1, 2})

    @staticmethod
    def _native(*names):
        try:
            import cpp_easygraph
        except ImportError:
            return ()
        if not hasattr(cpp_easygraph, "cpp_dijkstra_multisource"):
            return ()
        return tuple(getattr(eg, n) for n in names)


if __name__ == "__main__":
    unittest.main()
