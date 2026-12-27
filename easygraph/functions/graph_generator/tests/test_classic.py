import unittest

from itertools import permutations

import easygraph as eg


class test_classic(unittest.TestCase):
    def test_empty_graph_default(self):
        G = eg.empty_graph()
        self.assertEqual(len(G.nodes), 0)
        self.assertEqual(len(G.edges), 0)

    def test_empty_graph_with_n(self):
        G = eg.empty_graph(5)
        self.assertEqual(set(G.nodes), set(range(5)))
        self.assertEqual(len(G.edges), 0)

    def test_empty_graph_with_custom_nodes(self):
        G = eg.empty_graph(["a", "b", "c"])
        self.assertEqual(set(G.nodes), {"a", "b", "c"})
        self.assertEqual(len(G.edges), 0)

    def test_empty_graph_with_existing_graph(self):
        existing = eg.Graph()
        existing.add_node(999)
        G = eg.empty_graph(3, create_using=existing)
        self.assertIn(0, G.nodes)  # node 0 added
        self.assertEqual(len(G.nodes), 4)  # 999 is retained
        self.assertEqual(len(G.edges), 0)

    def test_path_graph_basic(self):
        for create_using in (None, eg.DiGraph):
            G = eg.path_graph(4, create_using)
            self.assertEqual(G.is_directed(), create_using is eg.DiGraph)
            self.assertEqual(len(G.nodes), 4)
            self.assertEqual(len(G.edges), 3)
            self.assertTrue(all(G.has_edge(u, u + 1) for u in range(3)))

    def test_path_graph_with_custom_nodes(self):
        G = eg.path_graph(["x", "y", "z"])
        self.assertEqual(len(G.nodes), 3)
        actual_edges = {(u, v) for u, v, _ in G.edges}
        expected_edges = {("x", "y"), ("y", "z")}
        self.assertEqual(actual_edges, expected_edges)

    def test_complete_graph_basic(self):
        G = eg.complete_graph(4)
        self.assertEqual(len(G.nodes), 4)
        self.assertEqual(len(G.edges), 6)  # n*(n-1)/2 for undirected

    def test_complete_graph_directed(self):
        for create_using in (eg.DiGraph, eg.DiGraph()):
            G = eg.complete_graph(3, create_using=create_using)
            self.assertTrue(G.is_directed())
            self.assertEqual(len(G.nodes), 3)
            edges = {(u, v) for u, v, _ in G.edges}
            self.assertEqual(edges, set(permutations(range(3), 2)))

    def test_complete_graph_custom_nodes(self):
        G = eg.complete_graph(["a", "b", "c"])
        self.assertEqual(set(G.nodes), {"a", "b", "c"})
        actual_edges = {(u, v) for u, v, _ in G.edges}
        expected_edges = {("a", "b"), ("a", "c"), ("b", "c")}
        self.assertEqual(actual_edges, expected_edges)

    def test_complete_graph_one_node(self):
        G = eg.complete_graph(1)
        self.assertEqual(len(G.nodes), 1)
        self.assertEqual(len(G.edges), 0)

    def test_complete_graph_zero_nodes(self):
        G = eg.complete_graph(0)
        self.assertEqual(len(G.nodes), 0)
        self.assertEqual(len(G.edges), 0)


if __name__ == "__main__":
    unittest.main()
