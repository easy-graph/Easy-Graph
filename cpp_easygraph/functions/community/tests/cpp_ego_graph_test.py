import unittest

import easygraph as eg
import numpy as np

try:
    import cpp_easygraph as cpeg
except ImportError:
    cpeg = None

requires_cpp = unittest.skipUnless(hasattr(cpeg, "Graph"), "cpp_easygraph module not available")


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


def _csr_dict_to_graph(csr_dict):
    import cpp_easygraph

    if not csr_dict or 'nodes' not in csr_dict:
        return cpp_easygraph.Graph()

    G = cpp_easygraph.Graph()
    
    nodes = csr_dict['nodes']
    for node in nodes:
        G.add_node(node)
    
    V = csr_dict['V']
    E = csr_dict['E']
    W = csr_dict.get('W', [1.0] * len(E))
    
    for u in range(len(V) - 1):
        start = V[u]
        end = V[u + 1]
        for i in range(start, end):
            v_idx = E[i]
            weight = W[i] if i < len(W) else 1.0
            G.add_edge(nodes[u], nodes[v_idx], weight=weight)
    
    return G


@requires_cpp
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

    def test_ego_graph_simple_radius_1(self):
        G_cpp = self.simple_graph.cpp()
        ego = cpeg.cpp_ego_graph(G_cpp, 2, radius=1)
        self.assertIsInstance(ego, type(G_cpp))
        self.assertIn(2, ego.nodes)
        self.assertIn(1, ego.nodes)
        self.assertIn(3, ego.nodes)

    def test_ego_graph_simple_radius_2(self):
        G_cpp = self.simple_graph.cpp()
        ego = cpeg.cpp_ego_graph(G_cpp, 2, radius=2)
        self.assertIsInstance(ego, type(G_cpp))
        self.assertIn(0, ego.nodes)
        self.assertIn(1, ego.nodes)
        self.assertIn(2, ego.nodes)
        self.assertIn(3, ego.nodes)
        self.assertIn(4, ego.nodes)

    def test_ego_graph_directed(self):
        G_cpp = self.directed_graph.cpp()
        ego = cpeg.cpp_ego_graph(G_cpp, 1, radius=1)
        self.assertIsInstance(ego, type(G_cpp))
        self.assertIn(1, ego.nodes)
        self.assertIn(2, ego.nodes)

    def test_ego_graph_weighted_with_distance(self):
        G_cpp = self.weighted_graph.cpp()
        G_cpp.generate_linkgraph('weight')
        ego = cpeg.cpp_ego_graph(G_cpp, 0, radius=2, distance="weight")
        self.assertIsInstance(ego, type(G_cpp))
        self.assertIn(0, ego.nodes)
        self.assertIn(1, ego.nodes)

    def test_ego_graph_disconnected(self):
        G_cpp = self.disconnected_graph.cpp()
        ego = cpeg.cpp_ego_graph(G_cpp, 0, radius=1)
        self.assertIsInstance(ego, type(G_cpp))
        self.assertIn(0, ego.nodes)
        self.assertIn(1, ego.nodes)

    def test_infinite_radius_only_includes_reachable_nodes(self):
        graph = self.disconnected_graph.cpp()
        for method in (cpeg.cpp_ego_graph, cpeg.cpp_ego_graph_csr):
            with self.subTest(method=method.__name__):
                result = method(graph, 0, radius=float("inf"))
                nodes = result["nodes"] if isinstance(result, dict) else result.nodes
                self.assertEqual(set(nodes), {0, 1})

    def test_ego_graph_single_node(self):
        G_cpp = self.single_node_graph.cpp()
        ego = cpeg.cpp_ego_graph(G_cpp, 42, radius=1)
        self.assertIsInstance(ego, type(G_cpp))
        self.assertIn(42, ego.nodes)

    def test_ego_graph_center_false(self):
        G_cpp = self.simple_graph.cpp()
        ego = cpeg.cpp_ego_graph(G_cpp, 2, radius=1, center=False)
        self.assertIsInstance(ego, type(G_cpp))
        self.assertNotIn(2, ego.nodes)
        self.assertIn(1, ego.nodes)
        self.assertIn(3, ego.nodes)

    def test_missing_center(self):
        for cls in (cpeg.Graph, cpeg.DiGraph):
            graph = cls()
            graph.add_edge(0, 1)
            for method in (cpeg.cpp_ego_graph, cpeg.cpp_ego_graph_csr):
                with self.assertRaisesRegex(KeyError, "not in the graph"):
                    method(graph, "missing")
            with self.assertWarnsRegex(UserWarning, "Center node"):
                empty = eg.ego_graph(graph, "missing")
            self.assertIs(type(empty), cls)
            self.assertEqual(len(empty), 0)
            self.assertEqual(set(graph), {0, 1})

    def test_rejects_bulk_csr(self):
        offsets = np.array([0, 1, 2], dtype=np.int32)
        indices = np.array([1, 0], dtype=np.int32)
        for directed in (False, True):
            graph = cpeg.cpp_graph_from_csr_arrays(offsets, indices, directed=directed)
            for method in (cpeg.cpp_ego_graph, cpeg.cpp_ego_graph_csr):
                with self.subTest(method=method.__name__, directed=directed):
                    with self.assertRaisesRegex(ValueError, "CSR"):
                        method(graph, 0)

    def test_python_cpp_consistency(self):
        G_cpp = self.simple_graph.cpp()
        ego_py = eg.functions.community.ego_graph(self.simple_graph, 2, radius=1)
        ego_cpp = cpeg.cpp_ego_graph(G_cpp, 2, radius=1)

        self.assertEqual(set(ego_py.nodes), set(ego_cpp.nodes))


@requires_cpp
class TestEgoGraphCSR(unittest.TestCase):
    def setUp(self):
        self.simple_graph = eg.Graph()
        self.simple_graph.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 4)])

        self.disconnected_graph = eg.Graph()
        self.disconnected_graph.add_edges_from([(0, 1), (2, 3)])

        self.single_node_graph = eg.Graph()
        self.single_node_graph.add_node(42)

    def test_ego_graph_csr_simple(self):
        G_cpp = self.simple_graph.cpp()
        G_cpp.generate_linkgraph('weight')
        ego_csr_dict = cpeg.cpp_ego_graph_csr(G_cpp, 2, radius=1)
        
        ego = _csr_dict_to_graph(ego_csr_dict)
        
        self.assertTrue(hasattr(ego, 'nodes'))
        self.assertIn(2, ego.nodes)

    def test_undirected_search_keeps_directed_edges_and_costs(self):
        graph = cpeg.DiGraph()
        graph.add_edge(1, 0, cost=2)
        graph.add_edge(2, 0, cost=1)
        graph.add_edge(0, 2, cost=9)
        graph.add_edge(1, 2, weight=5)
        graph.add_edge(0, 3, cost=3)
        csr = cpeg.cpp_ego_graph_csr(graph, 0, radius=2, undirected=True, distance="cost")
        nodes, offsets = csr["nodes"], csr["V"]
        self.assertCountEqual(nodes, [0, 1, 2])
        edges = [
            (node, nodes[csr["E"][i]], csr["W"][i])
            for u, node in enumerate(nodes)
            for i in range(offsets[u], offsets[u + 1])
        ]
        self.assertCountEqual(edges, [(1, 0, 2), (2, 0, 1), (0, 2, 9), (1, 2, 1)])

    def test_ego_graph_csr_disconnected(self):
        G_cpp = self.disconnected_graph.cpp()
        G_cpp.generate_linkgraph('weight')
        ego_csr_dict = cpeg.cpp_ego_graph_csr(G_cpp, 0, radius=1)
        
        ego = _csr_dict_to_graph(ego_csr_dict)
        
        self.assertTrue(hasattr(ego, 'nodes'))
        self.assertIn(0, ego.nodes)
        self.assertIn(1, ego.nodes)

    def test_ego_graph_csr_single_node(self):
        G_cpp = self.single_node_graph.cpp()
        G_cpp.generate_linkgraph('weight')
        ego_csr_dict = cpeg.cpp_ego_graph_csr(G_cpp, 42, radius=1)
        
        ego = _csr_dict_to_graph(ego_csr_dict)
        
        self.assertTrue(hasattr(ego, 'nodes'))
        self.assertIn(42, ego.nodes)

    def test_csr_vs_original_consistency(self):
        G_cpp = self.simple_graph.cpp()
        G_cpp.generate_linkgraph('weight')

        ego_original = cpeg.cpp_ego_graph(G_cpp, 2, radius=1, undirected=False)
        ego_csr_dict = cpeg.cpp_ego_graph_csr(G_cpp, 2, radius=1)
        
        ego_csr = _csr_dict_to_graph(ego_csr_dict)

        self.assertIn(2, ego_original.nodes)
        self.assertIn(2, ego_csr.nodes)
        
        self.assertTrue(set(ego_csr.nodes).issubset(set(ego_original.nodes) | {4}))


if __name__ == "__main__":
    unittest.main()
