import unittest

import easygraph as eg

from easygraph import connected_component_of_node
from easygraph import connected_components
from easygraph import connected_components_directed
from easygraph import is_connected
from easygraph import number_connected_components
from easygraph.classes._native_graphs import _cpp
from easygraph.utils.exception import EasyGraphNotImplemented


class TestConnected(unittest.TestCase):
    def setUp(self):
        self.edges = [(1, 2), (2, 3), (0, 4), (2, 1), (0, 0), (-99, 256)]
        self.test_graphs = [eg.Graph([(4, -4)]), eg.DiGraph([(4, -4)])]
        self.test_graphs.append(eg.classes.DiGraph(self.edges))
        self.partitions = [[{4, -4}], [{4, -4}], [{1, 2, 3}, {0, 4}, {-99, 256}]]

    def test_is_connected(self):
        for G, parts in zip(self.test_graphs, self.partitions):
            self.assertEqual(is_connected(G), len(parts) == 1)

    def test_number_connected_components(self):
        for G, parts in zip(self.test_graphs, self.partitions):
            self.assertEqual(number_connected_components(G), len(parts))

    def test_connected_components(self):
        for G, parts in zip(self.test_graphs, self.partitions):
            self.assertCountEqual(connected_components(G), parts)
        if hasattr(_cpp, "Graph"):
            G = self.test_graphs[0].cpp()
            G.add_node("alone")
            self.assertEqual(connected_components(G), [{4, -4}, {"alone"}])
            with self.assertRaises(EasyGraphNotImplemented):
                eg.weakly_connected_components(G)

    def test_connected_components_directed(self):
        for G, parts in zip(self.test_graphs, self.partitions):
            self.assertCountEqual(connected_components_directed(G), parts)

    def test_connected_component_of_node(self):
        for G, parts in zip(self.test_graphs, self.partitions):
            expected = next(part for part in parts if 4 in part)
            self.assertEqual(connected_component_of_node(G, 4), expected)

    def test_empty_graph(self):
        G = eg.Graph()
        with self.assertRaises(AssertionError):
            is_connected(G)
        self.assertEqual(number_connected_components(G), 0)
        self.assertEqual(list(connected_components(G)), [])

    def test_single_node(self):
        G = eg.Graph()
        G.add_node(1)
        self.assertTrue(is_connected(G))
        self.assertEqual(number_connected_components(G), 1)
        self.assertEqual(list(connected_components(G)), [{1}])
        self.assertEqual(connected_component_of_node(G, 1), {1})

    def test_disconnected_graph(self):
        G = eg.Graph()
        G.add_edges_from([(0, 1), (2, 3)])
        self.assertFalse(is_connected(G))
        self.assertEqual(number_connected_components(G), 2)
        comps = list(connected_components(G))
        self.assertTrue({0, 1} in comps and {2, 3} in comps)

    def test_connected_graph(self):
        G = eg.path_graph(5)
        self.assertTrue(is_connected(G))
        self.assertEqual(number_connected_components(G), 1)
        comps = list(connected_components(G))
        self.assertEqual(len(comps), 1)
        self.assertEqual(comps[0], set(range(5)))

    def test_node_component_lookup(self):
        G = eg.Graph()
        G.add_edges_from([(0, 1), (2, 3)])
        comp = connected_component_of_node(G, 0)
        self.assertEqual(comp, {0, 1})
        with self.assertWarnsRegex(UserWarning, "Node 999 is not in the graph"):
            self.assertEqual(connected_component_of_node(G, 999), set())

    def test_undirected_with_self_loops(self):
        G = eg.Graph()
        G.add_edges_from([(1, 1), (2, 2), (1, 2)])
        self.assertTrue(is_connected(G))
        self.assertEqual(number_connected_components(G), 1)
        self.assertEqual(list(connected_components(G))[0], {1, 2})

    def test_directed_components(self):
        G = eg.DiGraph()
        G.add_edges_from([(0, 1), (2, 3)])
        self.assertEqual(number_connected_components(G), 2)
        components = list(connected_components_directed(G))
        self.assertTrue({0, 1} in components and {2, 3} in components)

    def test_directed_strong_vs_weak(self):
        G = eg.DiGraph([(0, 1), (1, 0), (2, 3)])
        comps = list(connected_components_directed(G))
        self.assertTrue({0, 1} in comps)
        self.assertTrue({2, 3} in comps)

    def test_directed_partition_and_mutation(self):
        classes = [eg.DiGraph]
        if hasattr(_cpp, "DiGraph"):
            classes.append(eg.DiGraphC)
        for cls in classes:
            for order in ((0, 1, 2), (2, 1, 0), (1, 0, 2)):
                G = cls()
                G.add_nodes_from(order)
                G.add_edges_from([(0, 1), (2, 1)])
                for components in (
                    connected_components,
                    connected_components_directed,
                    eg.weakly_connected_components,
                ):
                    self.assertEqual(list(components(G)), [{0, 1, 2}])
                self.assertEqual(number_connected_components(G), 1)
                self.assertTrue(is_connected(G))
                self.assertTrue(eg.is_weakly_connected(G))
                self.assertEqual(connected_component_of_node(G, 1), {0, 1, 2})
                self.assertCountEqual(
                    eg.strongly_connected_components(G), [{0}, {1}, {2}]
                )
                self.assertFalse(eg.is_strongly_connected(G))
                G.add_edges_from([(1, 0), (1, 2)])
                self.assertTrue(eg.is_strongly_connected(G))
                G.add_node("alone")
                self.assertFalse(is_connected(G))
                self.assertFalse(eg.is_weakly_connected(G))
                self.assertFalse(eg.is_strongly_connected(G))
                self.assertEqual(number_connected_components(G), 2)
                parts = connected_components_directed(G)
                if G.cflag:
                    self.assertIsInstance(parts, list)
                self.assertCountEqual(parts, [{0, 1, 2}, {"alone"}])

    def test_multigraph_blocked(self):
        G = eg.MultiGraph([(1, 2), (2, 3)])
        with self.assertRaises(EasyGraphNotImplemented):
            is_connected(G)
        with self.assertRaises(EasyGraphNotImplemented):
            number_connected_components(G)
        with self.assertRaises(EasyGraphNotImplemented):
            list(connected_components(G))
        with self.assertRaises(EasyGraphNotImplemented):
            list(connected_components_directed(G))
        with self.assertRaises(EasyGraphNotImplemented):
            connected_component_of_node(G, 1)


def test_repeated_isolate_queries_only_transpose_topology(monkeypatch):
    from scipy.sparse import csr_matrix

    graph = eg.gpu.from_csr([0, 1, 1, 1], [1], [2.5], directed=True)
    transposes = []
    transpose = csr_matrix.transpose

    def counted(matrix, *args, **kwargs):
        transposes.append(matrix.data.nbytes)
        return transpose(matrix, *args, **kwargs)

    monkeypatch.setattr(csr_matrix, "transpose", counted)
    for _ in range(2):
        assert connected_component_of_node(graph, 2) == {2}
    assert transposes == [1]  # One byte for the single arc, no float64 costs.


def test_component_predicates_with_backend_collections(monkeypatch):
    from easygraph.utils import gpu_eggpu_backend as backend

    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "1")
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "1")
    monkeypatch.setattr(backend, "eggpu_backend_enabled", lambda: True)

    def components(G, directed):
        return backend._components_from_dense_labels(
            {"nodes": range(len(G)), "bulk_csr": bulk},
            strong if directed else weak,
        )

    monkeypatch.setattr(backend, "connected_components", components)
    for bulk in (False, True):
        for edges, strong, weak in (
            ([], [0], [0]),
            ([(0, 1)], [0, 1], [0, 0]),
            ([(0, 1), (1, 0)], [0, 0], [0, 0]),
            ([(0, 1)], [0, 1, 2], [0, 0, 2]),
        ):
            G = eg.DiGraph()
            G.add_nodes_from(range(len(weak)))
            G.add_edges_from(edges)
            assert eg.is_strongly_connected(G) == (len(set(strong)) == 1)
            assert eg.is_weakly_connected(G) == (len(set(weak)) == 1)
            if len(set(weak)) == 1:
                assert next(connected_components_directed(G)) == set(G)


if __name__ == "__main__":
    unittest.main()
