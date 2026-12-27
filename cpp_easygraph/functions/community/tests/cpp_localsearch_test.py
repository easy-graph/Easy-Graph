import unittest

import numpy as np

import easygraph as eg


try:
    import cpp_easygraph as cpeg
except ImportError:
    cpeg = None


def _to_undirected_cpp(G_cpp_digraph):
    import cpp_easygraph

    G_cpp = cpp_easygraph.Graph()
    G_cpp.graph.update(G_cpp_digraph.graph)
    for node, node_attr in G_cpp_digraph.nodes.items():
        G_cpp.add_node(node, **node_attr)

    seen_edges = set()
    for u, v, edge_data in G_cpp_digraph.edges:
        edge = (min(u, v), max(u, v))
        if edge not in seen_edges:
            seen_edges.add(edge)
            G_cpp.add_edge(u, v, **edge_data)

    return G_cpp


@unittest.skipUnless(hasattr(cpeg, "Graph"), "cpp_easygraph module not available")
class TestLocalsearch(unittest.TestCase):
    def setUp(self):
        self.G_simple = eg.Graph()
        self.G_simple.add_edges_from(
            [(0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (1, 3), (1, 4), (1, 5)]
        )

        self.G_disconnected = eg.Graph()
        self.G_disconnected.add_edges_from([(0, 1), (2, 3), (4, 5)])

        self.G_single = eg.Graph()
        self.G_single.add_node(42)

        self.G_empty = eg.Graph()

    def test_localsearch_simple(self):
        G_cpp = self.G_simple.cpp()
        G_cpp.generate_linkgraph("weight")
        result = cpeg.cpp_localsearch(G_cpp, seed=163)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 6)
        y_partition = result[3]
        self.assertIsInstance(y_partition, dict)

        all_nodes = set(self.G_simple.nodes)
        result_nodes = set(y_partition.keys())
        self.assertEqual(all_nodes, result_nodes)

    def test_localsearch_disconnected(self):
        G_cpp = self.G_disconnected.cpp()
        G_cpp.generate_linkgraph("weight")
        result = cpeg.cpp_localsearch(G_cpp, seed=163)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 6)
        y_partition = result[3]
        self.assertIsInstance(y_partition, dict)

        all_nodes = set(self.G_disconnected.nodes)
        result_nodes = set(y_partition.keys())
        self.assertEqual(all_nodes, result_nodes)

    def test_localsearch_single_node(self):
        G_cpp = self.G_single.cpp()
        G_cpp.generate_linkgraph("weight")
        result = cpeg.cpp_localsearch(G_cpp, seed=163)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 6)
        y_partition = result[3]
        self.assertIsInstance(y_partition, dict)
        self.assertIn(42, y_partition)

    def test_isolates_and_component_centers(self):
        for order in ([0, 1, "x"], ["x", 0, 1], [0, 1, 2, 3, "x"]):
            graph = cpeg.Graph()
            graph.add_nodes_from(order)
            graph.add_edge(0, 1)
            expected = [{0, 1}, {"x"}]
            if 2 in order:
                graph.add_edge(2, 3)
                expected.append({2, 3})
            _, centers, labels, partition, grouped, _ = cpeg.cpp_localsearch(
                graph, seed=42
            )
            self.assertEqual(set(partition), set(order))
            self.assertEqual(partition["x"], "x")
            self.assertEqual(labels, [partition[node] for node in order])
            self.assertCountEqual(centers, grouped.keys())
            self.assertCountEqual(list(map(set, grouped.values())), expected)
            for center, members in grouped.items():
                self.assertIn(center, members)
                self.assertTrue(all(partition[node] == center for node in members))

    def test_directed_sink_in_center_component(self):
        graph = cpeg.DiGraph()
        graph.add_edges_from([(0, 1), (0, 2), (1, 3), (1, 4)])
        _, centers, labels, partition, grouped, _ = cpeg.cpp_localsearch(
            graph, center_num=1, seed=42
        )
        self.assertEqual(centers, [1])
        self.assertEqual(labels, [1] * 5)
        self.assertEqual(partition, dict.fromkeys(range(5), 1))
        self.assertEqual(grouped, {1: list(range(5))})

    def test_directed_centers_sharing_a_sink(self):
        graph = cpeg.DiGraph()
        graph.add_edges_from(
            [
                (0, 1),
                (0, 2),
                (1, 3),
                (1, 4),
                (5, 6),
                (5, 2),
                (5, 7),
                (6, 3),
                (6, 8),
                (6, 9),
                (10, 6),
            ]
        )
        _, centers, _, partition, _, _ = cpeg.cpp_localsearch(graph, center_num=2)
        self.assertCountEqual(centers, [1, 6])
        self.assertEqual(partition[4], 1)
        self.assertEqual(partition[8], 6)
        # Both branches feed 2, but 7 is only reachable from 5 in the tree of 6.
        self.assertEqual(partition[5], 6)
        self.assertEqual(partition[7], 6)

    def test_directed_component_without_a_selected_center(self):
        graph = cpeg.DiGraph()
        graph.add_edges_from([(0, 1), (0, 2), (3, 4), (5, 4)])
        graph.add_node(6)
        _, centers, _, _, grouped, _ = cpeg.cpp_localsearch(graph, center_num=1)
        self.assertCountEqual(centers, grouped)
        self.assertCountEqual(
            list(map(set, grouped.values())), [{0, 1, 2}, {3, 4, 5}, {6}]
        )

    def test_self_loop_influence(self):
        graph = cpeg.Graph()
        graph.add_edges_from([(0, 1), (1, 2)])
        baseline = cpeg.cpp_localsearch(graph, center_num=1)
        self.assertEqual(baseline[1], [1])
        for node, center in ((0, 1), (2, 2)):
            with self.subTest(node=node):
                looped = graph.copy()
                looped.add_edge(node, node)
                off = cpeg.cpp_localsearch(looped, center_num=1, self_loop=False)
                self.assertEqual(off[1:5], baseline[1:5])
                on = cpeg.cpp_localsearch(looped, center_num=1, self_loop=True)
                self.assertEqual(on[1], [center])

    def test_rejects_bulk_csr(self):
        graph = cpeg.cpp_graph_from_csr_arrays(
            np.array([0, 1, 2], dtype=np.int32), np.array([1, 0], dtype=np.int32)
        )
        with self.assertRaisesRegex(ValueError, "CSR"):
            cpeg.cpp_localsearch(graph)

    def test_localsearch_empty_graph(self):
        G_cpp = self.G_empty.cpp()
        G_cpp.generate_linkgraph("weight")
        result = cpeg.cpp_localsearch(G_cpp, seed=163)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 6)
        y_partition = result[3]
        self.assertIsInstance(y_partition, dict)

    def test_localsearch_maximum_tree_true(self):
        G_cpp = self.G_simple.cpp()
        G_cpp.generate_linkgraph("weight")
        result = cpeg.cpp_localsearch(G_cpp, maximum_tree=True, seed=163)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 6)
        y_partition = result[3]
        self.assertIsInstance(y_partition, dict)

    def test_localsearch_maximum_tree_false(self):
        G_cpp = self.G_simple.cpp()
        G_cpp.generate_linkgraph("weight")
        result = cpeg.cpp_localsearch(G_cpp, maximum_tree=False, seed=163)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 6)
        y_partition = result[3]
        self.assertIsInstance(y_partition, dict)

    def test_localsearch_auto_choose_centers(self):
        G_cpp = self.G_simple.cpp()
        G_cpp.generate_linkgraph("weight")
        result = cpeg.cpp_localsearch(G_cpp, auto_choose_centers=True, seed=163)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 6)
        y_partition = result[3]
        self.assertIsInstance(y_partition, dict)

    def test_localsearch_center_num(self):
        G_cpp = self.G_simple.cpp()
        G_cpp.generate_linkgraph("weight")
        result = cpeg.cpp_localsearch(G_cpp, center_num=2, seed=163)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 6)
        y_partition = result[3]
        self.assertIsInstance(y_partition, dict)

    def test_localsearch_with_seed_reproducibility(self):
        G_cpp = self.G_simple.cpp()
        G_cpp.generate_linkgraph("weight")

        result1 = cpeg.cpp_localsearch(G_cpp, seed=42)
        result2 = cpeg.cpp_localsearch(G_cpp, seed=42)

        self.assertIsInstance(result1, tuple)
        self.assertIsInstance(result2, tuple)
        y_partition1 = result1[3]
        y_partition2 = result2[3]
        self.assertEqual(y_partition1.keys(), y_partition2.keys())


if __name__ == "__main__":
    unittest.main()
