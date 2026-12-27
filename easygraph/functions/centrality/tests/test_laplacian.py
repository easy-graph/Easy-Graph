import unittest

import easygraph as eg

from easygraph.utils.exception import EasyGraphNotImplemented


class Test_laplacian(unittest.TestCase):
    def setUp(self):
        self.edges = [
            (1, 2),
            (2, 3),
            ("String", "Bool"),
            (2, 1),
            (0, 0),
            (-99, 256),
            ((None, None), (None, None)),
        ]
        self.test_graphs = [eg.Graph(), eg.DiGraph()]
        self.test_graphs.append(eg.classes.DiGraph(self.edges))
        self.weighted_graph = eg.Graph()
        self.weighted_graph.add_edges_from(
            [
                (0, 1, {"weight": 2}),
                (1, 2, {"weight": 3}),
                (2, 3, {"weight": 4}),
                (3, 0, {"weight": 1}),
            ]
        )

        self.unweighted_graph = eg.Graph()
        self.unweighted_graph.add_edges_from(
            [
                (0, 1),
                (1, 2),
                (2, 3),
            ]
        )

        self.directed_graph = eg.DiGraph()
        self.directed_graph.add_edges_from(
            [
                (0, 1, {"weight": 2}),
                (1, 2, {"weight": 1}),
                (2, 0, {"weight": 3}),
            ]
        )

        self.self_loop_graph = eg.Graph()
        self.self_loop_graph.add_edges_from(
            [
                (0, 0, {"weight": 2}),
                (0, 1, {"weight": 1}),
            ]
        )

        self.mixed_type_graph = eg.Graph()
        self.mixed_type_graph.add_edges_from(
            [
                ("A", "B"),
                ("B", (1, 2)),
            ]
        )

        self.single_node_graph = eg.Graph()
        self.single_node_graph.add_node(42)

        self.multigraph = eg.MultiGraph()
        self.multigraph.add_edges_from([(0, 1), (0, 1)])

    def test_laplacian(self):
        for i in self.test_graphs:
            print(i.edges)
            print(eg.functions.laplacian(i))

    def test_weighted_graph(self):
        result = eg.functions.laplacian(self.weighted_graph)
        self.assertEqual(set(result.keys()), set(self.weighted_graph.nodes))

    def test_unweighted_graph(self):
        result = eg.functions.laplacian(self.unweighted_graph)
        self.assertEqual(set(result.keys()), set(self.unweighted_graph.nodes))

    def test_directed_graph(self):
        result = eg.functions.laplacian(self.directed_graph)
        self.assertEqual(result, {0: 26 / 28, 1: 10 / 28, 2: 20 / 28})

    def test_self_loop_graph(self):
        edge = eg.DiGraph()
        edge.add_edge(0, 1)
        for workers in (None, 2):
            self.assertEqual(eg.laplacian(edge, n_workers=workers), {0: 1, 1: 1})
            result = eg.laplacian(self.self_loop_graph, n_workers=workers)
            self.assertEqual(result, {0: 1, 1: 0.5})

    def test_object_label(self):
        node = object()
        graph = eg.DiGraph()
        graph.add_edge(0, node)
        for workers in (None, 1, 2):
            self.assertEqual(eg.laplacian(graph, n_workers=workers), {0: 1, node: 1})

    def test_nan_self_loop(self):
        node = float("nan")
        graph = eg.DiGraph()
        graph.add_edge(node, node, weight=1)
        graph.add_node("isolate")
        for workers in (None, 2):
            result = eg.laplacian(graph, n_workers=workers)
            self.assertEqual(result, {node: 1, "isolate": 0})

    def test_extreme_weights(self):
        for weight in (1e200, 1e-200, 0):
            graph = eg.DiGraph()
            graph.add_edge(0, 1, weight=weight)
            for workers in (None, 2):
                with self.subTest(weight=weight, workers=workers):
                    result = eg.laplacian(graph, n_workers=workers)
                    self.assertEqual(result, {0: 1, 1: 1} if weight else {})

    def test_common_scale_across_workers(self):
        graph = eg.DiGraph()
        graph.add_edge(0, 1, weight=1e200)
        graph.add_edge(2, 3, weight=2e200)
        # The two disconnected edges contribute energy in a 1:4 ratio.
        for workers in (None, 2):
            result = eg.laplacian(graph, n_workers=workers)
            for node, score in enumerate((0.2, 0.2, 0.8, 0.8)):
                self.assertAlmostEqual(result[node], score)

    def test_energy_after_deleting_each_vertex(self):
        graph = self.directed_graph
        graph.add_node("isolate")
        graph.add_edge(1, 1, weight=4)
        graph.add_edge(0, 2)

        def energy(g):
            total = 0
            for row in g.adj.values():
                weights = [edge.get("weight", 1) for edge in row.values()]
                total += sum(weights) ** 2 + sum(w ** 2 for w in weights)
            return total

        original = energy(graph)
        result = eg.laplacian(graph)
        self.assertEqual(list(result), list(graph))
        for node in graph:
            smaller = graph.copy()
            smaller.remove_node(node)
            self.assertEqual(result[node], (original - energy(smaller)) / original)

    def test_mixed_node_types(self):
        result = eg.functions.laplacian(self.mixed_type_graph)
        self.assertEqual(set(result.keys()), set(self.mixed_type_graph.nodes))

    def test_single_node_graph(self):
        result = eg.functions.laplacian(self.single_node_graph)
        self.assertEqual(result, {})

    def test_multigraph_raises(self):
        with self.assertRaises(EasyGraphNotImplemented):
            eg.functions.laplacian(self.multigraph)


if __name__ == "__main__":
    unittest.main()
