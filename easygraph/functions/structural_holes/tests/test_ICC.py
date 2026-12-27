import unittest

from importlib.util import find_spec

import easygraph as eg

from easygraph.functions.structural_holes.ICC import AP_BICC
from easygraph.functions.structural_holes.ICC import BICC
from easygraph.functions.structural_holes.ICC import ICC


class TestICCBICCFunctions(unittest.TestCase):
    def setUp(self):
        self.G = eg.Graph()
        self.G.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 3), (2, 4)])

    def test_icc_basic(self):
        result = ICC(self.G, k=2)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(node in self.G.nodes for node in result))

    def test_icc_k_exceeds_nodes(self):
        result = ICC(self.G, k=10)
        self.assertLessEqual(len(result), len(self.G.nodes))

    def test_bicc_basic(self):
        result = BICC(self.G, k=2, K=4, l=2)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(node in self.G.nodes for node in result))

    def test_ap_bicc_basic(self):
        result = AP_BICC(self.G, k=2, K=4, l=2)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(node in self.G.nodes for node in result))

    def test_icc_disconnected_graph(self):
        G = eg.Graph()
        G.add_edges_from([(0, 1), (2, 3)])
        result = ICC(G, k=2)
        self.assertTrue(all(node in G.nodes for node in result))

    def test_bicc_disconnected_graph(self):
        G = eg.Graph()
        G.add_edges_from([(0, 1), (2, 3)])
        result = BICC(G, k=1, K=2, l=1)
        self.assertTrue(all(node in G.nodes for node in result))

    def test_ap_bicc_disconnected_graph(self):
        G = eg.Graph()
        G.add_edges_from([(0, 1), (2, 3)])
        result = AP_BICC(G, k=1, K=2, l=1)
        self.assertTrue(all(node in G.nodes for node in result))

    def test_icc_single_node(self):
        G = eg.Graph()
        G.add_node(1)
        result = ICC(G, k=1)
        self.assertEqual(result, [1])

    def test_bicc_single_node(self):
        G = eg.Graph()
        G.add_node(1)
        result = BICC(G, k=1, K=1, l=1)
        self.assertEqual(result, [1])

    def test_ap_bicc_single_node(self):
        G = eg.Graph()
        G.add_node(1)
        result = AP_BICC(G, k=1, K=1, l=1)
        self.assertEqual(result, [1])

    def test_hop_limit_and_cut_priority_are_distinct(self):
        # With l=1 the hub has the largest bounded score (2). With l=2
        # either leaf scores 1+2. AP_BICC must still choose the hub.
        hub = ("a", 1)
        graph_types = [eg.Graph]
        spec = find_spec("cpp_easygraph")
        if spec is not None and spec.origin is not None:
            graph_types.append(eg.GraphC)
        for graph_type in graph_types:
            G = graph_type()
            G.add_nodes_from([hub, "left", 7])
            G.add_edge(hub, hub)
            G.add_edge(hub, "left", weight=-1)
            G.add_edge(hub, 7, weight=9)
            leaf = next(v for v in G if v != hub)
            self.assertEqual(BICC(G, 1, 1, 1), [hub])
            self.assertEqual(BICC(G, 1, 1, 2), [leaf])
            self.assertEqual(AP_BICC(G, 1, 1, 2), [hub])
            self.assertEqual(AP_BICC(G, 2, 2, 2), [hub, leaf])
            self.assertEqual(ICC(G, 1), [hub])

    def test_oversized_top_k_never_returns_missing_or_duplicate_labels(self):
        G = eg.Graph()
        for labels in ([], ["single"], [1, 2, 3]):
            G.add_nodes_from(labels)
            for algorithm in (BICC, AP_BICC):
                self.assertEqual(algorithm(G, 0, 0, 1), [])
                self.assertCountEqual(algorithm(G, 10, 10, 1), list(G))
                with self.assertRaisesRegex(ValueError, "hop"):
                    algorithm(G, 1, 1, 0)
        with self.assertRaisesRegex(ValueError, "K"):
            BICC(G, 3, 1, 2)

    def test_disconnected_paths_and_unreachable_vertices(self):
        G = eg.Graph()
        G.add_node("alone")
        G.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 4)])
        # Deleting 2 separates eight ordered pairs. Deleting 1 or 3
        # separates only six. The isolate already had no paths.
        for result in (ICC(G, 1), BICC(G, 1, 6, 2), AP_BICC(G, 1, 1, 1)):
            self.assertEqual(result, [2])
        self.assertEqual(ICC(G, 6)[-1], "alone")

    def test_missing_source_in_individual_distance_scores(self):
        import math

        from easygraph.functions.structural_holes.ICC import (
            bounded_inverse_closeness_centrality,
        )
        from easygraph.functions.structural_holes.ICC import (
            inverse_closeness_centrality,
        )

        for fn, args in (
            (inverse_closeness_centrality, ()),
            (bounded_inverse_closeness_centrality, (1,)),
        ):
            with self.assertWarnsRegex(UserWarning, "Source node '1'"):
                self.assertTrue(math.isnan(fn(self.G, "1", *args)))

    def test_batches_clear_partial_frontiers(self):
        G = eg.Graph()
        # Two source batches intersect across the 512-bit boundary.
        G.add_nodes_from(range(521))
        G.add_edges_from([(i, (i + 1) % 521) for i in G])
        G.add_edge(520, 2)
        balls = {v: eg.single_source_bfs(G, v) for v in G}
        shortlist = sorted(
            G, key=lambda v: -sum(d for d in balls[v].values() if d <= 2)
        )[:6]
        expected = sorted(shortlist, key=lambda v: (sum(balls[v].values()), v))
        self.assertEqual(BICC(G, 3, 6, 2), expected[:3])

    def test_long_chain_uses_iterative_traversals(self):
        G = eg.Graph()
        G.add_edges_from([(i, i + 1) for i in range(3000)])
        self.assertEqual(ICC(G, 1), [1500])
        self.assertEqual(AP_BICC(G, 1, 3, 1), [1500])


if __name__ == "__main__":
    unittest.main()
