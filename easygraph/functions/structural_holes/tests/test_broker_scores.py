"""Numerical regression tests for structural-hole and incidence scores."""

import unittest

from importlib.util import find_spec

import easygraph as eg

from easygraph.functions.structural_holes.AP_Greedy import procedure1
from easygraph.functions.structural_holes.AP_Greedy import procedure2


class TestBrokerScores(unittest.TestCase):
    def test_unreachable_pairs_survive_bound_and_rank(self):
        graph = eg.Graph()
        graph.add_nodes_from(range(5))
        graph.add_edges_from([(0, 2), (0, 4), (1, 2), (1, 3)])
        # Removing 2 gives two size-two components. Eight ordered pairs
        # cost 4**3 and four adjacent pairs cost one each.
        split = graph.copy()
        split.remove_node(2)
        self.assertEqual(procedure2(split), 516)
        self.assertGreaterEqual(procedure1(split), 516)
        for algorithm in (eg.common_greedy, eg.AP_Greedy):
            self.assertEqual(algorithm(graph, 1), [2])
            self.assertIn(algorithm(graph, 1, c=0)[0], {3, 4})
            self.assertEqual(set(algorithm(graph, 5)), set(range(5)))
            self.assertEqual(len(graph), 5)
            with self.assertRaises(ValueError):
                algorithm(graph, 6)

    def test_multiple_rounds_mixed_labels(self):
        graph = eg.Graph()
        graph.add_edges_from([("left", 2), (2, "middle"), ("middle", 4), (4, 5)])
        graph.add_node("alone")
        for algorithm in (eg.AP_Greedy, eg.common_greedy):
            chosen = algorithm(graph, 3, c=1.25)
            current = graph.copy()
            for pick in chosen:
                values = {}
                for candidate in list(current.nodes):
                    remaining = current.copy()
                    remaining.remove_node(candidate)
                    values[candidate] = procedure2(remaining, 1.25)
                self.assertEqual(values[pick], max(values.values()))
                current.remove_node(pick)

    def test_segment_boundaries_and_isolates(self):
        graph = eg.Graph()
        graph.add_nodes_from(["isolated", "left", "gap", "right", "other"])
        graph.add_edge("left", "right")
        groups = [frozenset(["left"]), frozenset(["right"])]
        subsets, influence, holes = eg.get_structural_holes_HIS(
            graph, groups, epsilon=1e-11
        )
        self.assertEqual(subsets, [(0, 1)])
        for key in ["isolated", "gap", "other"]:
            self.assertEqual(influence[key], {0: 0, 1: 0})
            self.assertEqual(holes[key], {0: 0})
        # Each cross-group influence converges to x = 0.3 + 0.25 x.
        self.assertAlmostEqual(holes["left"][0], 0.4, places=10)
        self.assertAlmostEqual(holes["right"][0], 0.4, places=10)
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                eg.get_structural_holes_HIS(graph, groups, epsilon=invalid)

    @unittest.skipIf(find_spec("torch") is None, "Hypergraph requires PyTorch")
    def test_distinct_hypergraph_neighbors(self):
        graph = eg.Hypergraph(num_v=6, e_list=[(0, 1, 2), (0, 1), (2, 3), (4,)])
        for kind, first, third in [
            ("union", 2 / 3, 7 / 18),
            ("min", 3 / 4, 2 / 3),
            ("max", 3 / 4, 1 / 2),
        ]:
            values = eg.hypergraph_two_node_clustering_coefficient(graph, kind)
            self.assertAlmostEqual(values[0], first)
            self.assertAlmostEqual(values[2], third)
            self.assertEqual(values[4], 0)
            self.assertEqual(values[5], 0)
