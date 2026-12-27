import math
import unittest

import easygraph as eg

from easygraph.utils.exception import EasyGraphNotImplemented


class Test_egobetweenness(unittest.TestCase):
    def setUp(self):
        self.graph = eg.Graph()
        self.graph.add_edges_from([(0, 1), (1, 2), (2, 3)])

        self.directed_graph = eg.DiGraph()
        self.directed_graph.add_edges_from([(0, 1), (1, 2), (2, 0)])

        self.mixed_nodes_graph = eg.Graph()
        self.mixed_nodes_graph.add_edges_from([(1, "A"), ("A", (2, 3)), ((2, 3), "B")])

        self.single_node_graph = eg.Graph()
        self.single_node_graph.add_node(42)

        self.disconnected_graph = eg.Graph()
        self.disconnected_graph.add_edges_from([(0, 1), (2, 3)])  # two components

        self.multigraph = eg.MultiGraph()
        self.multigraph.add_edges_from([(0, 1), (0, 1)])  # parallel edges

    def test_egobetweenness(self):
        graph = eg.Graph()
        graph.add_edges_from([(0, 1), (0, 2), (0, 3), (0, 4)])
        self.assertEqual(eg.ego_betweenness(graph, 0), 6.0)

    def test_small_undirected_graph(self):
        result = eg.functions.ego_betweenness(self.graph, 1)
        self.assertIsInstance(result, float)
        self.assertEqual(result, 1.0)

    def test_directed_graph(self):
        result = eg.functions.ego_betweenness(self.directed_graph, 0)
        self.assertEqual(result, 1.0)

    def test_mixed_node_types(self):
        result = eg.functions.ego_betweenness(self.mixed_nodes_graph, "A")
        self.assertIsInstance(result, float)

    def test_single_node_graph(self):
        result = eg.functions.ego_betweenness(self.single_node_graph, 42)
        self.assertEqual(result, 0.0)

    def test_disconnected_graph_component(self):
        result_0 = eg.functions.ego_betweenness(self.disconnected_graph, 0)
        result_2 = eg.functions.ego_betweenness(self.disconnected_graph, 2)
        self.assertIsInstance(result_0, float)
        self.assertIsInstance(result_2, float)

    def test_raises_on_multigraph(self):
        with self.assertRaises(EasyGraphNotImplemented):
            eg.functions.ego_betweenness(self.multigraph, 0)

    def test_two_step_paths_only_in_ego_network(self):
        # Between 1 and 2 only the shared neighbor 3 is inside the ego.
        graph = eg.Graph()
        graph.add_edges_from([(0, 1), (0, 2), (0, 3), (1, 3), (3, 2), (1, 4), (4, 2)])
        self.assertEqual(eg.ego_betweenness(graph, 0), 0.5)
        graph.add_edge(2, 2)
        graph.add_edge(0, 0)
        self.assertEqual(eg.ego_betweenness(graph, 0), 0.5)
        graph.add_edge(1, 2)
        self.assertEqual(eg.ego_betweenness(graph, 0), 0.0)

    def test_directed_fraction_and_missing_ego(self):
        graph = eg.DiGraph()
        graph.add_edges_from([(1, 0), (0, 2), (0, 3), (1, 3), (3, 2)])
        self.assertEqual(eg.ego_betweenness(graph, 0), 0.5)
        with self.assertWarnsRegex(UserWarning, "Node 4"):
            self.assertTrue(math.isnan(eg.ego_betweenness(graph, 4)))
        self.assertNotIn(4, graph)


if __name__ == "__main__":
    unittest.main()
