import os
import unittest

from unittest.mock import patch

import easygraph as eg

from easygraph.functions.centrality.pagerank import google_matrix
from easygraph.utils.exception import EasyGraphNotImplemented


class Test_pagerank(unittest.TestCase):
    def setUp(self):
        edges = [
            (1, 2),
            (2, 3),
            ("String", "Bool"),
            (2, 1),
            (0, 0),
            ((None, None), (None, None)),
        ]
        self.g = eg.classes.DiGraph(edges)
        self.directed_graph = eg.DiGraph()
        self.directed_graph.add_edges_from([(0, 1), (1, 2), (2, 0)])

        self.undirected_graph = eg.Graph()
        self.undirected_graph.add_edges_from([(0, 1), (1, 2), (2, 0)])

        self.disconnected_graph = eg.DiGraph()
        self.disconnected_graph.add_edges_from([(0, 1), (2, 3)])

        self.self_loop_graph = eg.DiGraph()
        self.self_loop_graph.add_edges_from([(0, 0), (0, 1), (1, 2)])

        self.mixed_graph = eg.DiGraph()
        self.mixed_graph.add_edges_from([("A", "B"), ("B", "C"), ("C", (1, 2))])

        self.single_node_graph = eg.DiGraph()
        self.single_node_graph.add_node("solo")

        self.multigraph = eg.MultiDiGraph()
        self.multigraph.add_edges_from([(0, 1), (0, 1)])

    def test_pagerank(self):
        self.assertEqual(eg.functions.pagerank(eg.Graph()), {})
        result = eg.functions.pagerank(self.g)
        self.assertEqual(list(result), list(self.g))
        self.assertAlmostEqual(sum(result.values()), 1.0)

    def test_dangling_node(self):
        graph = eg.DiGraph()
        graph.add_edge(0, 1)
        with patch.dict(os.environ):
            os.environ.pop("EASYGRAPH_CPU_PR_MAX_ITER", None)
            os.environ.pop("EASYGRAPH_CPU_PR_TOL", None)
            result = eg.pagerank(graph)
        self.assertAlmostEqual(result[0], 20 / 57, places=12)
        self.assertAlmostEqual(result[1], 37 / 57, places=12)
        self.assertEqual(google_matrix(graph, 0.5).tolist(), [[0.25, 0.75], [0.5, 0.5]])

    def test_directed_graph(self):
        result = eg.functions.pagerank(self.directed_graph)
        self.assertEqual(set(result.keys()), set(self.directed_graph.nodes))

    def test_undirected_graph(self):
        result = eg.functions.pagerank(self.undirected_graph)
        self.assertEqual(set(result.keys()), set(self.undirected_graph.nodes))

    def test_disconnected_graph(self):
        result = eg.functions.pagerank(self.disconnected_graph)
        self.assertEqual(set(result.keys()), set(self.disconnected_graph.nodes))

    def test_self_loop_graph(self):
        result = eg.functions.pagerank(self.self_loop_graph)
        self.assertEqual(set(result.keys()), set(self.self_loop_graph.nodes))

    def test_mixed_node_types(self):
        result = eg.functions.pagerank(self.mixed_graph)
        self.assertEqual(set(result.keys()), set(self.mixed_graph.nodes))

    def test_single_node_graph(self):
        result = eg.functions.pagerank(self.single_node_graph)
        self.assertEqual(result, {"solo": 1.0})

    def test_empty_graph(self):
        empty_graph = eg.DiGraph()
        result = eg.functions.pagerank(empty_graph)
        self.assertEqual(result, {})

    def test_multigraph_raises(self):
        with self.assertRaises(EasyGraphNotImplemented):
            eg.functions.pagerank(self.multigraph)


if __name__ == "__main__":
    unittest.main()
