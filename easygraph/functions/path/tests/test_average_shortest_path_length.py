import unittest

from fractions import Fraction
from sys import float_info
from unittest.mock import patch

import easygraph as eg

from easygraph import average_shortest_path_length
from easygraph.utils.exception import EasyGraphError
from easygraph.utils.exception import EasyGraphPointlessConcept


class TestAverageShortestPathLength(unittest.TestCase):
    @staticmethod
    def _backends(graph):
        yield graph
        try:
            import cpp_easygraph
        except ImportError:
            return
        if hasattr(cpp_easygraph, "cpp_average_shortest_path_length"):
            yield graph.cpp()

    def test_wide_paths_and_totals(self):
        large = 1e308
        tiny = float.fromhex("0x1p-1074")
        # A three-node chain has four one-hop and two two-hop ordered paths.
        # A redundant heavy shortcut must not round a tiny chain down to zero.
        for costs, expected in (
            ([large], large),
            ([large, large, large], large),
            ([large, large], float(4 * Fraction(large) / 3)),
            ([tiny, tiny, large], float(4 * Fraction(tiny) / 3)),
            ([float_info.max, float_info.max], float("inf")),
        ):
            graph = eg.Graph()
            graph.add_weighted_edges_from(
                (i, (i + 1) % 3, w) for i, w in enumerate(costs)
            )
            for g in self._backends(graph):
                for method in (
                    None,
                    "dijkstra",
                    "bellman-ford",
                    "floyd-warshall",
                    "Floyd",
                    "Floyed",
                    "floyd-warshall-numpy",
                ):
                    with self.subTest(kind=type(g), costs=costs, method=method):
                        self.assertEqual(
                            average_shortest_path_length(g, "weight", method), expected
                        )

    def test_one_callback_per_arc_even_when_paths_overflow(self):
        graph = eg.DiGraph()
        costs = [1e308, 1e308, 1.0]
        graph.add_weighted_edges_from((i, (i + 1) % 3, w) for i, w in enumerate(costs))
        # On a directed cycle each edge appears in half of the ordered paths.
        expected = float(sum(map(Fraction, costs)) / 2)
        for g in self._backends(graph):
            for method in ("dijkstra", "bellman-ford", "Floyd"):
                calls = []

                def cost(u, v, data):
                    calls.append((u, v))
                    return data.pop("weight")

                with self.subTest(kind=type(g), method=method):
                    self.assertEqual(
                        average_shortest_path_length(g, cost, method), expected
                    )
                    self.assertCountEqual(calls, [(0, 1), (1, 2), (2, 0)])
                    self.assertEqual(g[0][1]["weight"], costs[0])

    def test_signed_cycle_keeps_subnormal_residual(self):
        graph = eg.DiGraph()
        costs = [1e308, float.fromhex("0x1p-1073"), -1e308, 0.0]
        graph.add_weighted_edges_from((i, (i + 1) % 4, w) for i, w in enumerate(costs))
        expected = float(sum(map(Fraction, costs)) / 2)
        for g in self._backends(graph):
            for method in ("bellman-ford", "floyd-warshall"):
                with self.subTest(kind=type(g), method=method):
                    self.assertEqual(
                        average_shortest_path_length(g, "weight", method), expected
                    )

    def test_unweighted_path_graph(self):
        G = eg.path_graph(5)
        for method in (
            None,
            "unweighted",
            "single_source_bfs",
            "dijkstra",
            "bellman-ford",
            "floyd-warshall",
            "floyd-warshall-numpy",
            "Floyed",
            "Floyd",
        ):
            with self.subTest(method=method):
                self.assertEqual(average_shortest_path_length(G, method=method), 2.0)

    def test_directional_weights(self):
        graph = eg.Graph()
        graph.add_edge("a", 2, cost=2)
        seen = set()

        def weight(u, v, data):
            seen.add((u, v))
            return data["cost"] * (4 if v == "a" else 1)

        self.assertEqual(average_shortest_path_length(graph, lambda u, v, d: 7), 7)
        for method in (None, "dijkstra", "bellman-ford", "floyd-warshall"):
            with self.subTest(method=method):
                seen.clear()
                self.assertEqual(average_shortest_path_length(graph, weight, method), 5)
                self.assertEqual(seen, {("a", 2), (2, "a")})
                self.assertEqual(average_shortest_path_length(graph, "cost", method), 2)
                self.assertEqual(
                    average_shortest_path_length(graph, "missing", method), 1
                )
        self.assertEqual(average_shortest_path_length(graph, weight, "unweighted"), 1)
        self.assertEqual(eg.eccentricity(graph, weight=weight), {"a": 2, 2: 8})
        self.assertEqual(eg.diameter(graph, weight=weight), 8)

    def test_signed_directed_distances(self):
        graph = eg.DiGraph()
        graph.add_weighted_edges_from([(0, 1, -3), (1, 2, 5), (2, 0, 2)])
        for method in ("bellman-ford", "floyd-warshall", "Floyed"):
            # Ordered distances are -3, 2, 7, 5, 2 and -1.
            self.assertEqual(average_shortest_path_length(graph, "weight", method), 2)
        with self.assertRaisesRegex(ValueError, "finite nonnegative"):
            average_shortest_path_length(graph, "weight")

    @patch.dict(
        "os.environ",
        EASYGRAPH_ENABLE_GPU="1",
        CUDA_VISIBLE_DEVICES="-1",
        EASYGRAPH_GPU_STRICT_ERRORS="0",
    )
    def test_bellman_ford_cpu_fallback_keeps_unrounded_totals(self):
        from easygraph.utils import gpu_eggpu_backend as backend

        graph = eg.DiGraph()
        graph.add_weighted_edges_from([(0, 1, 1e20), (1, 2, 1), (2, 0, -1e20)])
        self.assertEqual(
            average_shortest_path_length(graph, "weight", "bellman-ford"), 0.5
        )
        with patch.object(backend, "eggpu_backend_enabled", return_value=True):
            with patch.object(
                backend, "connected_components", side_effect=RuntimeError
            ), patch.object(
                backend, "single_source_bellman_ford", side_effect=RuntimeError
            ) as run:
                result = average_shortest_path_length(graph, "weight", "bellman-ford")
                self.assertEqual(result, 0.5)
                result = average_shortest_path_length(
                    graph, lambda u, v, d: d["weight"], "bellman-ford"
                )
                self.assertEqual(result, 0.5)
                self.assertEqual(run.call_count, len(graph))

    def test_weighted_graph(self):
        G = eg.Graph()
        G.add_edge(0, 1, weight=1)
        G.add_edge(1, 2, weight=2)
        G.add_edge(2, 3, weight=3)
        result = average_shortest_path_length(G, weight="weight", method="dijkstra")
        self.assertAlmostEqual(result, 3.333, places=3)

    def test_trivial_graph(self):
        G = eg.Graph()
        G.add_node(1)
        self.assertEqual(average_shortest_path_length(G), 0)

    def test_disconnected_graph_undirected(self):
        G = eg.Graph([(1, 2), (3, 4)])
        with self.assertRaises(EasyGraphError):
            average_shortest_path_length(G)

    def test_disconnected_graph_directed(self):
        G = eg.DiGraph([(0, 1), (2, 3)])
        with self.assertRaises(EasyGraphError):
            average_shortest_path_length(G)

    def test_null_graph(self):
        G = eg.Graph()
        with self.assertRaises(EasyGraphPointlessConcept):
            average_shortest_path_length(G)

    def test_directed_strongly_connected(self):
        G = eg.DiGraph([(0, 1), (1, 2), (2, 0)])
        result = average_shortest_path_length(G)
        self.assertEqual(result, 1.5)

    def test_unsupported_method(self):
        G = eg.path_graph(5)
        with self.assertRaises(ValueError):
            average_shortest_path_length(G, method="unsupported_method")


if __name__ == "__main__":
    unittest.main()
