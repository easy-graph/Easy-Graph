import unittest

from time import process_time
from timeit import repeat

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


@unittest.skipUnless(hasattr(cpeg, "Graph"), "cpp_easygraph extension not available")
class TestGreedyModularity(unittest.TestCase):
    def setUp(self):
        self.G_simple = eg.Graph()
        self.G_simple.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0)])

        self.G_disconnected = eg.Graph()
        self.G_disconnected.add_edges_from([(0, 1), (2, 3), (4, 5)])

        self.G_weighted = eg.Graph()
        self.G_weighted.add_edge(0, 1, weight=5)
        self.G_weighted.add_edge(1, 2, weight=3)
        self.G_weighted.add_edge(2, 0, weight=2)
        self.G_weighted.add_edge(3, 4, weight=1)

        self.G_single = eg.Graph()
        self.G_single.add_node(42)

        self.G_empty = eg.Graph()

    def test_greedy_simple(self):
        communities = cpeg.cpp_greedy_modularity_communities(self.G_simple.cpp())
        self.assertIsInstance(communities, list)
        flat = {node for comm in communities for node in comm}
        self.assertSetEqual(flat, set(self.G_simple.nodes))

    def test_greedy_weighted(self):
        communities = cpeg.cpp_greedy_modularity_communities(
            self.G_weighted.cpp(), weight="weight"
        )
        self.assertIsInstance(communities, list)
        flat = {node for comm in communities for node in comm}
        self.assertSetEqual(flat, set(self.G_weighted.nodes))

    def test_greedy_disconnected(self):
        communities = cpeg.cpp_greedy_modularity_communities(self.G_disconnected.cpp())
        self.assertIsInstance(communities, list)
        flat = {node for comm in communities for node in comm}
        self.assertSetEqual(flat, set(self.G_disconnected.nodes))

    def test_weighted_path_merge_gains(self):
        for weights, expected in (((2, 2, 1), 0.08), ((3, 3, 2), 15 / 128)):
            graph = eg.Graph()
            for i, w in enumerate(weights):
                graph.add_edge(i, i + 1, weight=w)
            groups = cpeg.cpp_greedy_modularity_communities(graph.cpp())
            self.assertCountEqual(groups, [{0, 1}, {2, 3}])
            self.assertAlmostEqual(eg.modularity(graph, groups), expected, places=14)

    def test_loop_contributes_to_total_weight(self):
        graph = cpeg.Graph()
        graph.add_edges_from([(0, 1), (0, 0)])
        self.assertEqual(cpeg.cpp_greedy_modularity_communities(graph), [{0, 1}])

    def test_zero_and_small_positive_gains(self):
        # With loop weights 1 and 36 the gain has the sign of w**2 - 144.
        for scale in (1.0, 1e-170, 1e170):
            graph = cpeg.Graph()
            graph.add_edge(0, 0, weight=scale)
            graph.add_edge(1, 1, weight=36 * scale)
            for w, expected in ((12, [{0}, {1}]), (12 + 1e-10, [{0, 1}])):
                with self.subTest(scale=scale, w=w):
                    graph.add_edge(0, 1, weight=w * scale)
                    self.assertCountEqual(
                        cpeg.cpp_greedy_modularity_communities(graph), expected
                    )

    def test_heaviest_leaf_precedes_bridge(self):
        graph = cpeg.Graph()
        graph.add_nodes_from([0, 1, 2, 3, 4])
        # Only leaf 0 beats the bridge (2, 3). It also becomes the new hub ID.
        for u, v, w in [(2, 0, 4), (2, 1, 1), (2, 3, 4), (3, 4, 2), (2, -1, 0)]:
            graph.add_edge(u, v, weight=w)
        self.assertEqual(
            cpeg.cpp_greedy_modularity_communities(graph), [{0, 1, 2}, {3, 4}, {-1}]
        )

    def test_star_scaling(self):
        times = []
        detect = cpeg.cpp_greedy_modularity_communities
        for leaves in (256, 2048):
            graph = cpeg.Graph()
            graph.add_edges_from((0, i) for i in range(1, leaves + 1))
            self.assertEqual(detect(graph), [set(range(leaves + 1))])
            samples = repeat(
                lambda: detect(graph), timer=process_time, number=3, repeat=3
            )
            times.append(min(samples))
        # Eight times as many leaves would require 64x the quadratic updates.
        self.assertLess(times[1], 32 * times[0])

    def test_greedy_single_node(self):
        communities = cpeg.cpp_greedy_modularity_communities(self.G_single.cpp())
        self.assertEqual(len(communities), 1)
        self.assertIn(42, communities[0])

    def test_greedy_empty_graph(self):
        communities = cpeg.cpp_greedy_modularity_communities(self.G_empty.cpp())
        self.assertEqual(communities, [])

    def test_python_cpp_consistency(self):
        communities_cpp = cpeg.cpp_greedy_modularity_communities(self.G_simple.cpp())
        communities_py = eg.functions.community.greedy_modularity_communities(
            self.G_simple
        )

        self.assertEqual(len(communities_cpp), len(communities_py))

        flat_cpp = {node for comm in communities_cpp for node in comm}
        flat_py = {node for comm in communities_py for node in comm}
        self.assertEqual(flat_cpp, flat_py)


if __name__ == "__main__":
    unittest.main()
