import math
import unittest

import easygraph as eg


try:
    import cpp_easygraph as cpeg
except ImportError:
    cpeg = None


def _to_undirected_cpp(G_cpp_digraph):
    """将C++ DiGraph转换为C++ Graph无向图"""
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


def _communities_to_membership(G, communities):
    if not isinstance(communities, list):
        communities = list(communities)

    N = G.number_of_nodes()
    membership = [-1] * N
    node_index = G.node_index

    for comm_id, community in enumerate(communities):
        for node in community:
            if node in node_index:
                node_id = node_index[node]
                membership[node_id] = comm_id

    return membership


@unittest.skipUnless(hasattr(cpeg, "Graph"), "cpp_easygraph extension not available")
class TestModularity(unittest.TestCase):
    def setUp(self):
        self.G = eg.Graph()
        self.G.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0)])

        self.DG = eg.DiGraph()
        self.DG.add_edges_from([(0, 1), (1, 2), (2, 0)])

        self.G_weighted = eg.Graph()
        self.G_weighted.add_edge(0, 1, weight=2)
        self.G_weighted.add_edge(1, 2, weight=3)
        self.G_weighted.add_edge(2, 0, weight=1)

        self.G_selfloop = eg.Graph()
        self.G_selfloop.add_edges_from([(0, 0), (1, 1), (0, 1)])

        self.G_empty = eg.Graph()

        self.config = type("Config", (), {"is_directed": False})()

    def test_undirected_modularity(self):
        communities = [{0, 1}, {2, 3}]
        membership = _communities_to_membership(self.G, communities)
        q = cpeg.cpp_modularity(self.G.cpp(), membership)
        self.assertIsInstance(q, float)
        self.assertGreaterEqual(q, -1.0)
        self.assertLessEqual(q, 1.0)

    def test_directed_modularity(self):
        communities = [{0, 1, 2}]
        membership = _communities_to_membership(self.DG, communities)
        q = cpeg.cpp_modularity(self.DG.cpp(), membership)
        self.assertIsInstance(q, float)

    def test_weighted_graph(self):
        communities = [{0, 1}, {2}]
        membership = _communities_to_membership(self.G_weighted, communities)
        q = cpeg.cpp_modularity(self.G_weighted.cpp(), membership, weight="weight")
        self.assertIsInstance(q, float)

    def test_self_loops(self):
        communities = [{0, 1}]
        membership = _communities_to_membership(self.G_selfloop, communities)
        q = cpeg.cpp_modularity(self.G_selfloop.cpp(), membership)
        self.assertIsInstance(q, float)

    def test_single_community(self):
        communities = [{0, 1, 2, 3}]
        membership = _communities_to_membership(self.G, communities)
        q = cpeg.cpp_modularity(self.G.cpp(), membership)
        self.assertIsInstance(q, float)

    def test_each_node_its_own_community(self):
        communities = [{0}, {1}, {2}, {3}]
        membership = _communities_to_membership(self.G, communities)
        q = cpeg.cpp_modularity(self.G.cpp(), membership)
        self.assertIsInstance(q, float)

    def test_empty_community_list(self):
        q = cpeg.cpp_modularity(self.G.cpp(), [])
        self.assertEqual(q, 0.0)

    def test_partition_validation_and_sparse_labels(self):
        graph = cpeg.Graph()
        graph.add_edge(0, 1)
        for groups in (
            [{0}],
            [0],
            [0, 1, 2],
            [-1, 1],
            [[0, 0], [1]],
            [{0}, {0, 1}],
            [{0}, {1, 2}],
            [[0], [1, []]],
            [0, -1],
            [0.5, 1],
            [1, 0.5],
            [{0}, 1],
            [0, {1}],
            0.5,
        ):
            with self.subTest(groups=groups), self.assertWarns(UserWarning):
                self.assertTrue(math.isnan(cpeg.cpp_modularity(graph, groups)))
        self.assertEqual(cpeg.cpp_modularity(graph, [0, 0]), 0.0)
        for groups in ([[], {0}, {1}], [{0}, [], {1}], [0, 1], [7, 2**80]):
            self.assertEqual(cpeg.cpp_modularity(graph, groups), -0.5)
        groups = (iter(part) for part in ([0], [], [1]))
        self.assertEqual(cpeg.cpp_modularity(graph, groups), -0.5)

    def test_partition_iterator_errors_propagate(self):
        def broken():
            yield 0
            raise TypeError("iterator failed")

        for groups in (broken(), [broken(), {1, 2, 3}]):
            with self.assertRaisesRegex(TypeError, "iterator failed"):
                cpeg.cpp_modularity(self.G.cpp(), groups)

    def test_bulk_csr_requires_native_adjacency(self):
        import numpy as np

        graph = cpeg.cpp_graph_from_csr_arrays(
            np.array([0, 1, 2], dtype=np.int32), np.array([1, 0], dtype=np.int32)
        )
        for method, args in (
            (cpeg.cpp_louvain_communities, ()),
            (cpeg.cpp_louvain_communities_serial, ()),
            (cpeg.cpp_greedy_modularity_communities, ()),
            (cpeg.cpp_modularity, ([{0}, {1}],)),
        ):
            with self.subTest(method=method.__name__), self.assertRaisesRegex(
                ValueError, "CSR"
            ):
                method(graph, *args)

    def test_weight_selection(self):
        for cls in (cpeg.Graph, cpeg.DiGraph):
            graph = cls()
            graph.add_edge("a", -7, attr=9, weight=1)
            graph.add_edge(("b", 2), 0, attr=9, weight=3, cost=4)
            groups = [{"a", -7}, {("b", 2), 0}]
            # Two disjoint edges have Q = 2*w1*w2 / (w1 + w2)**2.
            self.assertAlmostEqual(cpeg.cpp_modularity(graph, groups), 3 / 8)
            self.assertAlmostEqual(cpeg.cpp_modularity(graph, groups, None), 1 / 2)
            self.assertAlmostEqual(cpeg.cpp_modularity(graph, groups, "cost"), 8 / 25)

    def test_python_cpp_consistency(self):
        communities_py = [{0, 1}, {2, 3}]

        q_py = eg.functions.community.modularity(self.G, communities_py)
        q_cpp = cpeg.cpp_modularity(self.G.cpp(), communities_py)

        self.assertAlmostEqual(q_py, q_cpp, places=5)


if __name__ == "__main__":
    unittest.main()
