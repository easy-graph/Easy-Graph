import math
import threading
import unittest

import easygraph as eg

from easygraph.functions.centrality.flowbetweenness import NumberOfFlow
from easygraph.functions.centrality.flowbetweenness import bfs
from easygraph.functions.centrality.flowbetweenness import edmonds_karp
from easygraph.utils.exception import EasyGraphNotImplemented


class Test_flowbetweenness(unittest.TestCase):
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
        self.mixed_components = eg.DiGraph(self.edges)

        self.directed_graph = eg.DiGraph()
        self.directed_graph.add_edges_from(
            [
                (0, 1, {"weight": 3}),
                (1, 2, {"weight": 1}),
                (0, 2, {"weight": 1}),
                (2, 3, {"weight": 2}),
                (1, 3, {"weight": 4}),
            ]
        )

        self.graph_with_self_loop = eg.DiGraph()
        self.graph_with_self_loop.add_edges_from([(0, 1), (1, 2), (2, 2), (2, 3)])

        self.disconnected_graph = eg.DiGraph()
        self.disconnected_graph.add_edges_from([(0, 1), (2, 3)])

        self.undirected_graph = eg.Graph()
        self.undirected_graph.add_edges_from([(0, 1), (1, 2)])

        self.single_node_graph = eg.DiGraph()
        self.single_node_graph.add_node(0)

        self.mixed_type_graph = eg.DiGraph()
        self.mixed_type_graph.add_edges_from([(1, "A"), ("A", (2, 3)), ((2, 3), "B")])

        self.multigraph = eg.MultiDiGraph()
        self.multigraph.add_edges_from([(0, 1), (0, 1)])

    def test_flowbetweenness_centrality(self):
        self.assertEqual(eg.flowbetweenness_centrality(eg.DiGraph()), {})
        expected = dict.fromkeys(self.mixed_components, 0)
        # The two independent maximum-flow legs may overlap on a cycle.
        expected[1] = expected[2] = 1
        self.assertEqual(eg.flowbetweenness_centrality(self.mixed_components), expected)

    def test_flowbetweenness_on_directed(self):
        result = eg.functions.flowbetweenness_centrality(self.directed_graph)
        self.assertEqual(result, {0: 0, 1: 1.25, 2: 0.7, 3: 0})

    def test_flowbetweenness_on_self_loop(self):
        result = eg.functions.flowbetweenness_centrality(self.graph_with_self_loop)
        self.assertEqual(result, {0: 0, 1: 2, 2: 2, 3: 0})

    def test_flowbetweenness_on_disconnected(self):
        result = eg.functions.flowbetweenness_centrality(self.disconnected_graph)
        self.assertEqual(result, dict.fromkeys(range(4), 0))

    def test_flowbetweenness_on_single_node(self):
        result = eg.functions.flowbetweenness_centrality(self.single_node_graph)
        self.assertIsInstance(result, dict)
        self.assertEqual(result, {0: 0})

    def test_flowbetweenness_on_mixed_types(self):
        result = eg.functions.flowbetweenness_centrality(self.mixed_type_graph)
        self.assertEqual(result, {1: 0, "A": 2, (2, 3): 2, "B": 0})

    def test_endpoints_and_no_path(self):
        graph = self.directed_graph
        for source, sink, message in [
            (9, 0, "Source"),
            (0, "1", "Target"),
            (1, 1, "distinct"),
        ]:
            with self.subTest(source=source, sink=sink):
                with self.assertWarnsRegex(UserWarning, message):
                    self.assertTrue(math.isnan(edmonds_karp(graph, source, sink)))
        with self.assertWarnsRegex(UserWarning, "Target"):
            self.assertFalse(bfs(graph, 0, "1", {}, graph.adj))
        self.assertEqual(edmonds_karp(graph, 3, 0), 0)

    def test_residual_path_and_immutable_input(self):
        # The first path s-a-x-t must give back a-x so b can use x-t.
        graph = eg.DiGraph()
        graph.add_edges_from(
            [
                ("s", "a"),
                ("s", "b"),
                ("a", "x"),
                ("a", "y"),
                ("b", "x"),
                ("x", "t"),
                ("y", "t"),
            ]
        )
        graph.add_edge("x", "a", weight=0)
        note = threading.Lock()
        graph["x"]["a"]["note"] = note
        before = graph._mutation_generation
        self.assertEqual(edmonds_karp(graph, "s", "t"), 2)
        flows = NumberOfFlow(graph)
        self.assertEqual((flows["s"]["t"], flows["t"]["s"]), (2, 0))
        self.assertNotIn("s", flows["s"])
        self.assertEqual(set(eg.flowbetweenness_centrality(graph)), set(graph))
        self.assertIs(graph["x"]["a"]["note"], note)
        self.assertEqual(graph._mutation_generation, before)

    def test_nonfinite_or_negative_capacity(self):
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value):
                self.directed_graph[0][1]["weight"] = value
                with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                    eg.flowbetweenness_centrality(self.directed_graph)

    def test_flowbetweenness_on_undirected_warns(self):
        with self.assertWarnsRegex(UserWarning, "directed graph"):
            result = eg.functions.flowbetweenness_centrality(self.undirected_graph)
        self.assertIsNone(result)

    def test_flowbetweenness_raises_on_multigraph(self):
        with self.assertRaises(EasyGraphNotImplemented):
            eg.functions.flowbetweenness_centrality(self.multigraph)


if __name__ == "__main__":
    unittest.main()
