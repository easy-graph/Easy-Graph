import os
import unittest

from queue import Queue
from tempfile import TemporaryDirectory
from unittest.mock import patch

import easygraph as eg

from easygraph import LS_degree_communities


class TestLSDetection(unittest.TestCase):
    def setUp(self):
        self.graph_simple = eg.Graph()
        self.graph_simple.add_edges_from(
            [(0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (1, 3), (1, 4), (1, 5)]
        )

        self.graph_disconnected = eg.Graph()
        self.graph_disconnected.add_edges_from([(0, 1), (2, 3), (4, 5), (6, 7)])

        self.graph_single_node = eg.Graph()
        self.graph_single_node.add_node(42)

        self.graph_empty = eg.Graph()

    def test_local_bfs_boundaries_and_ties(self):
        g = eg.Graph()
        g.add_edges_from([("s", 1), ("s", 2), (1, 3), (1, 4), (2, 5), (2, 6), (2, 7)])
        g.add_node(8)
        with self.assertWarnsRegex(UserWarning, "Source node '1'"):
            self.assertEqual(eg.BFS_from_s(g, "1", [1]), ("1", -1))
        with self.assertWarnsRegex(UserWarning, "Leader 9"):
            self.assertEqual(eg.BFS_from_s(g, "s", iter([1, 9, 2])), (2, 1))
        self.assertEqual(eg.BFS_from_s(g, 8, [1, 2]), (8, -1))
        self.assertEqual(eg.BFS_from_s(g, 3, [2]), (2, 3))

    def test_loop_and_non_numeric_labels(self):
        g = eg.Graph()
        g.add_edges_from([("x", "y"), ("y", ("a", 1)), ("x", "x")])
        before = list(g.edges)
        _, _, _, labels, _, _ = LS_degree_communities(
            g, isdraw=False, seed=17, self_loop=True, auto_choose_centers=True
        )
        self.assertEqual(set(labels), set(g))
        self.assertEqual(list(g.edges), before)
        self.assertTrue(eg.max_degree_hierarchy_dag(g).has_node("y"))

    def test_LS_simple(self):
        _, _, _, _, communities, _ = LS_degree_communities(
            self.graph_simple, maximum_tree=True, isdraw=False, seed=163
        )
        flat = set().union(*communities.values())
        self.assertSetEqual(flat, set(self.graph_simple.nodes))

    def test_LS_disconnected(self):
        for count in (None, 4):
            _, centers, _, _, groups, _ = LS_degree_communities(
                self.graph_disconnected, center_num=count, isdraw=False, seed=163
            )
            self.assertEqual(centers, [7, 5, 3, 1])
            self.assertEqual(groups, {1: [0, 1], 3: [2, 3], 5: [4, 5], 7: [6, 7]})

    def test_reversed_edge_with_negative_isolate(self):
        graph = eg.Graph()
        graph.add_edge(1, 0)
        graph.add_node(-1)
        _, centers, labels, partition, groups, _ = eg.hierarchical_degree_communities(
            graph
        )
        self.assertEqual(centers, [0, -1])
        self.assertEqual(labels, [0, 0, -1])
        self.assertEqual(partition, {1: 0, 0: 0, -1: -1})
        self.assertEqual(groups, {0: [1, 0], -1: [-1]})

    def test_zero_score_component_and_coarser_cut(self):
        graph = eg.Graph()
        graph.add_edges_from([(0, 1), (0, 2), (0, 3), (3, 4), (4, 5), (4, 6), (8, -1)])
        _, centers, _, _, groups, _ = eg.hierarchical_degree_communities(graph, seed=42)
        self.assertEqual(centers, [4, 0, -1])
        self.assertEqual(groups[-1], [8, -1])
        for count in (1, 2):
            _, centers, _, _, groups, _ = eg.hierarchical_degree_communities(
                graph, center_num=count, seed=42
            )
            self.assertEqual(centers, [4, -1])
            self.assertEqual(groups, {4: list(range(7)), -1: [8, -1]})

    def test_LS_default_without_matplotlib(self):
        graph = eg.Graph()
        graph.add_edge(0, 1)
        with TemporaryDirectory(dir=".") as path, patch.dict(
            "sys.modules", {"matplotlib": None, "matplotlib.pyplot": None}
        ):
            _, _, _, _, groups, _ = eg.LS_degree_communities(graph, plot_filepath=path)
            self.assertEqual(groups, {1: [0, 1]})
            self.assertEqual(os.listdir(path), [])

    def test_fine_cut_and_mixed_order(self):
        graph = eg.Graph()
        graph.add_edges_from([(1, 0), (2, "s")])
        graph.add_node(-1)
        _, centers, _, _, groups, _ = eg.LS_degree_communities(graph, center_num=1)
        self.assertEqual(centers, [0, "s", -1])
        self.assertEqual(groups, {0: [1, 0], "s": [2, "s"], -1: [-1]})
        _, _, _, _, groups, _ = eg.LS_degree_communities(graph, center_num=4)
        self.assertEqual(groups, {n: [n] for n in graph})

    def test_LS_single_node(self):
        _, _, labels, partition, communities, _ = LS_degree_communities(
            self.graph_single_node, isdraw=False, seed=163
        )
        self.assertEqual(labels, [42])
        self.assertEqual(partition, {42: 42})
        self.assertEqual(communities, {42: [42]})

    def test_isolates_with_attributes(self):
        graph = eg.Graph()
        graph.add_node(42, name="a")
        graph.add_node("b", name="other")
        _, centers, labels, partition, groups, _ = eg.hierarchical_degree_communities(
            graph
        )
        self.assertEqual(centers, {42, "b"})
        self.assertEqual(labels, [42, "b"])
        self.assertEqual(partition, {42: 42, "b": "b"})
        self.assertEqual(groups, {42: [42], "b": ["b"]})
        graph.add_edge(1, 2)
        _, _, _, partition, groups, _ = LS_degree_communities(graph, isdraw=False)
        for node in (42, "b"):
            self.assertEqual(partition[node], node)
            self.assertEqual(groups[node], [node])
        self.assertEqual(graph.nodes[42], {"name": "a"})

    def test_tied_shortest_paths_do_not_expand_repeatedly(self):
        graph = eg.Graph()
        graph.add_edges_from(
            (4 * level + i, 4 * (level + 1) + j)
            for level in range(31)
            for i in range(4)
            for j in range(4)
        )
        queued = 0
        put = Queue.put

        def bounded_put(queue, item):
            nonlocal queued
            queued += 1
            self.assertLessEqual(queued, 500)
            put(queue, item)

        with patch.object(Queue, "put", bounded_put), patch(
            "random.Random.random", return_value=0.75
        ):
            tree, _, _, partition, groups, _ = eg.hierarchical_degree_communities(
                graph, seed=163
            )
        self.assertEqual(tree.nodes[0]["distancetoroot"], 30)
        self.assertEqual(tree.nodes[0]["parentnode"], 7)
        self.assertEqual(set(partition), set(graph))
        self.assertCountEqual([u for group in groups.values() for u in group], graph)

    def test_directed_tie_cycle_has_a_root(self):
        graph = eg.DiGraph()
        graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
        _, _, _, partition, groups, _ = eg.hierarchical_degree_communities(graph)
        self.assertEqual(len(groups), 1)
        self.assertIn(partition[0], graph)
        self.assertCountEqual([u for group in groups.values() for u in group], graph)

        graph = eg.DiGraph()
        graph.add_nodes_from([3, 2, 1, 0])
        graph.add_edges_from([(0, 1), (1, 2), (2, 3)])
        self.assertTrue(eg.max_degree_hierarchy_dag(graph).has_edge(1, 2))

    def test_LS_empty_graph(self):
        _, _, _, _, communities, _ = LS_degree_communities(
            self.graph_empty, maximum_tree=True, isdraw=False, seed=163
        )
        self.assertEqual(communities, {})

    def test_LS_partitions_progressive_size(self):
        _, _, _, _, communities, _ = LS_degree_communities(
            self.graph_simple, maximum_tree=True, isdraw=False, seed=163
        )
        total_nodes = sum(len(members) for center, members in communities.items())
        self.assertEqual(total_nodes, len(self.graph_simple.nodes))
        flat = [node for _, members in communities.items() for node in members]
        self.assertEqual(len(flat), len(set(flat)))


if __name__ == "__main__":
    unittest.main()
