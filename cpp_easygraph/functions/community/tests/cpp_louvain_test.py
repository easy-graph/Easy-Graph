import unittest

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
class TestLouvainCommunities(unittest.TestCase):
    def setUp(self):
        self.G_simple = eg.Graph()
        self.G_simple.add_edges_from([(0, 1), (1, 2), (3, 4)])

        self.G_weighted = eg.Graph()
        self.G_weighted.add_edge(0, 1, weight=5)
        self.G_weighted.add_edge(1, 2, weight=3)
        self.G_weighted.add_edge(3, 4, weight=2)

        self.G_disconnected = eg.Graph()
        self.G_disconnected.add_edges_from([(0, 1), (2, 3), (4, 5)])

        self.G_single = eg.Graph()
        self.G_single.add_node(42)

        self.G_empty = eg.Graph()

    def test_louvain_simple(self):
        communities = cpeg.cpp_louvain_communities(self.G_simple.cpp())
        self.assertIsInstance(communities, list)
        flat = {node for comm in communities for node in comm}
        self.assertSetEqual(flat, set(self.G_simple.nodes))

    def test_louvain_weighted(self):
        communities = cpeg.cpp_louvain_communities(
            self.G_weighted.cpp(), weight="weight"
        )
        self.assertIsInstance(communities, list)
        flat = {node for comm in communities for node in comm}
        self.assertSetEqual(flat, set(self.G_weighted.nodes))

    def test_louvain_disconnected(self):
        communities = cpeg.cpp_louvain_communities(self.G_disconnected.cpp())
        self.assertIsInstance(communities, list)
        flat = {node for comm in communities for node in comm}
        self.assertSetEqual(flat, set(self.G_disconnected.nodes))

    def test_louvain_single_node(self):
        communities = cpeg.cpp_louvain_communities(self.G_single.cpp())
        self.assertEqual(len(communities), 1)
        self.assertIn(42, communities[0])

    def test_louvain_empty_graph(self):
        communities = cpeg.cpp_louvain_communities(self.G_empty.cpp())
        self.assertEqual(communities, [])

    def test_louvain_resolution_parameter(self):
        communities1 = cpeg.cpp_louvain_communities(self.G_simple.cpp(), resolution=1.0)
        communities2 = cpeg.cpp_louvain_communities(self.G_simple.cpp(), resolution=0.5)

        self.assertIsInstance(communities1, list)
        self.assertIsInstance(communities2, list)

        flat1 = {node for comm in communities1 for node in comm}
        flat2 = {node for comm in communities2 for node in comm}
        self.assertEqual(flat1, flat2)

    def test_python_cpp_consistency(self):
        communities_cpp = cpeg.cpp_louvain_communities(self.G_simple.cpp())
        communities_py = eg.functions.community.louvain_communities(self.G_simple)

        self.assertEqual(len(communities_cpp), len(communities_py))

        flat_cpp = {node for comm in communities_cpp for node in comm}
        flat_py = {node for comm in communities_py for node in comm}
        self.assertEqual(flat_cpp, flat_py)


@unittest.skipUnless(hasattr(cpeg, "Graph"), "cpp_easygraph extension not available")
class TestLouvainCommunitiesSerial(unittest.TestCase):
    def setUp(self):
        self.G_simple = eg.Graph()
        self.G_simple.add_edges_from([(0, 1), (1, 2), (3, 4)])

        self.G_weighted = eg.Graph()
        self.G_weighted.add_edge(0, 1, weight=5)
        self.G_weighted.add_edge(1, 2, weight=3)
        self.G_weighted.add_edge(3, 4, weight=2)

    def test_louvain_serial_simple(self):
        communities = cpeg.cpp_louvain_communities_serial(self.G_simple.cpp())
        self.assertIsInstance(communities, list)
        flat = {node for comm in communities for node in comm}
        self.assertSetEqual(flat, set(self.G_simple.nodes))

    def test_louvain_serial_weighted(self):
        communities = cpeg.cpp_louvain_communities_serial(
            self.G_weighted.cpp(), weight="weight"
        )
        self.assertIsInstance(communities, list)
        flat = {node for comm in communities for node in comm}
        self.assertSetEqual(flat, set(self.G_weighted.nodes))

    def test_parallel_vs_serial_consistency(self):
        communities_parallel = cpeg.cpp_louvain_communities(self.G_simple.cpp())
        communities_serial = cpeg.cpp_louvain_communities_serial(self.G_simple.cpp())

        flat_parallel = {frozenset(comm) for comm in communities_parallel}
        flat_serial = {frozenset(comm) for comm in communities_serial}

        self.assertEqual(flat_parallel, flat_serial)

    def test_singletons_and_disconnected_pairs(self):
        graph = cpeg.Graph()
        graph.add_edge(0, 1)
        methods = (cpeg.cpp_louvain_communities, cpeg.cpp_louvain_communities_serial)
        for method in methods:
            self.assertEqual(method(graph), [{0, 1}])
        graph.add_edges_from((i, i + 1) for i in range(2, 1024, 2))
        graph.add_node("alone")
        expected = {frozenset((i, i + 1)) for i in range(0, 1024, 2)}
        expected.add(frozenset(("alone",)))
        for method in methods:
            groups = method(graph)
            self.assertEqual(len(groups), len(expected))
            self.assertEqual(set(map(frozenset, groups)), expected)

    def test_threshold_keeps_completed_level(self):
        graph = cpeg.Graph()
        graph.add_edge(0, 1, weight=1)
        methods = (cpeg.cpp_louvain_communities, cpeg.cpp_louvain_communities_serial)
        for method in methods:
            with self.subTest(method=method.__name__, threshold=0.5):
                self.assertEqual(method(graph, threshold=0.5), [{0, 1}])
        # At 1e20, subtracting two whole-graph scores also loses the gain.
        for loop in (100000, 1e20):
            graph.add_edge(2, 2, weight=loop)
            for method in methods:
                with self.subTest(method=method.__name__, loop=loop):
                    self.assertCountEqual(method(graph), [{0, 1}, {2}])

    def test_weighted_second_level(self):
        # Two pairs have Q = -0.1. Only merging both pairs brings Q to zero.
        for scale in (0.01, 1.0, 1e-14):
            graph = cpeg.Graph()
            for u in range(4):
                for v in range(u + 1, 4):
                    w = 4 if u // 2 == v // 2 else 3
                    graph.add_edge(u, v, cost=scale * w)
            for method in (
                cpeg.cpp_louvain_communities,
                cpeg.cpp_louvain_communities_serial,
            ):
                self.assertEqual(method(graph, weight="cost"), [{0, 1, 2, 3}])
                self.assertCountEqual(
                    method(graph, weight="cost", threshold=0.2), [{0, 1}, {2, 3}]
                )
                self.assertCountEqual(
                    method(graph, weight="cost", resolution=1.4), [{0, 1}, {2, 3}]
                )
                self.assertCountEqual(
                    method(graph, weight=None, resolution=1.4), [{0}, {1}, {2}, {3}]
                )

    def test_directed_strength_and_loops(self):
        graph = cpeg.DiGraph()
        graph.add_nodes_from([0, 1])
        graph.add_edge(1, 0)
        methods = (cpeg.cpp_louvain_communities, cpeg.cpp_louvain_communities_serial)
        for method in methods:
            # One arc has zero gain at unit resolution.
            self.assertCountEqual(method(graph), [{0}, {1}])
            self.assertEqual(method(graph, resolution=0.5), [{0, 1}])
        graph.add_edges_from([(0, 0), (1, 1)])
        for method in methods:
            groups = method(graph)
            self.assertCountEqual(groups, [{0}, {1}])
            self.assertAlmostEqual(cpeg.cpp_modularity(graph, groups), 2 / 9)


if __name__ == "__main__":
    unittest.main()
