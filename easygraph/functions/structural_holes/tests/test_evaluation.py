import math
import unittest

import numpy as np

import easygraph as eg

from easygraph.functions.structural_holes import constraint
from easygraph.functions.structural_holes import effective_size
from easygraph.functions.structural_holes import efficiency
from easygraph.functions.structural_holes import hierarchy
from easygraph.utils.gpu_runtime import call_without_gpu


class TestStructuralHoleMetrics(unittest.TestCase):
    def setUp(self):
        self.G = eg.Graph()
        self.G.add_edges_from(
            [
                (0, 1, {"weight": 1.0}),
                (0, 2, {"weight": 2.0}),
                (1, 2, {"weight": 1.0}),
                (2, 3, {"weight": 3.0}),
                (3, 4, {"weight": 1.0}),
            ]
        )
        self.G.add_node(5)  # isolated node

    def test_effective_size_unweighted(self):
        result = effective_size(self.G)
        self.assertIn(0, result)
        self.assertTrue(math.isnan(result[5]))

    def test_effective_size_weighted(self):
        result = effective_size(self.G, weight="weight")
        self.assertIn(0, result)
        self.assertTrue(math.isnan(result[5]))

    def test_constraint_unweighted(self):
        result = constraint(self.G)
        self.assertIn(0, result)
        self.assertTrue(math.isnan(result[5]))

    def test_constraint_weighted(self):
        result = constraint(self.G, weight="weight")
        self.assertIn(0, result)
        self.assertTrue(math.isnan(result[5]))

    def test_mutual_weights_accumulate_before_normalization(self):
        for scalar in (int, np.int8):
            graph = eg.Graph()
            graph.add_edge("hub", 1, weight=scalar(64))
            graph.add_edge("hub", 2, weight=scalar(32))
            with np.errstate(over="raise"):
                scores = call_without_gpu(lambda: constraint(graph, weight="weight"))
            # Only direct ties contribute, with shares 2/3 and 1/3.
            self.assertAlmostEqual(scores["hub"], 5 / 9)
            self.assertEqual(scores[1], 1)
            self.assertEqual(scores[2], 1)

    def test_hierarchy_unweighted(self):
        result = hierarchy(self.G)
        self.assertIn(0, result)
        self.assertEqual(result[5], 0)

    def test_hierarchy_weighted(self):
        result = hierarchy(self.G, weight="weight")
        self.assertIn(0, result)
        self.assertEqual(result[5], 0)

    def test_disconnected_components(self):
        G = eg.Graph()
        G.add_edges_from([(0, 1), (2, 3)])  # 2 components
        for func in [effective_size, efficiency, constraint, hierarchy]:
            result = func(G)
            self.assertEqual(set(result.keys()), set(G.nodes))

    def test_directed_graph_support(self):
        DG = eg.DiGraph()
        DG.add_edges_from([(0, 1), (1, 2)])
        result = effective_size(DG)
        self.assertIsInstance(result, dict)
        self.assertTrue(all(node in result for node in DG.nodes))

    def test_independent_contacts_and_single_tie(self):
        g = eg.Graph()
        g.add_edges_from([("hub", k) for k in range(4)])
        g.add_node("isolated")
        self.assertEqual(effective_size(g)["hub"], 4.0)
        self.assertEqual(efficiency(g)["hub"], 1.0)
        self.assertTrue(math.isnan(efficiency(g)["isolated"]))
        self.assertAlmostEqual(constraint(g)["hub"], 0.25)
        g.add_edge(0, 1)
        self.assertEqual(effective_size(g, nodes=["hub"]), {"hub": 3.5})
        self.assertAlmostEqual(constraint(g)["hub"], (2 * 1.5**2 + 2) / 16)

    def test_scores_across_independent_graphs_and_weights(self):
        import itertools

        g = eg.Graph()
        g.add_nodes_from(range(4))
        pairs = list(itertools.combinations(range(4), 2))
        for mask in range(1 << len(pairs)):
            graph = g.copy()
            graph.add_edges_from([e for k, e in enumerate(pairs) if mask & (1 << k)])
            size, cost = effective_size(graph), constraint(graph)
            for u in graph:
                contacts = set(graph[u])
                d = len(contacts)
                if d == 0:
                    self.assertTrue(math.isnan(size[u]) and math.isnan(cost[u]))
                    continue
                ties = sum(
                    y in graph[x] for x, y in itertools.combinations(contacts, 2)
                )
                direct = 1 / d
                self.assertAlmostEqual(size[u], d - 2 * ties / d)
                self.assertAlmostEqual(
                    cost[u],
                    sum(
                        (
                            direct
                            + sum(
                                direct / len(graph[w])
                                for w in contacts
                                if v in graph[w]
                            )
                        )
                        ** 2
                        for v in contacts
                    ),
                )
        # An incoming-only endpoint has a contact through the reverse arc.
        dig = eg.DiGraph()
        dig.add_edge(0, 1, weight=2)
        self.assertEqual(effective_size(dig, weight="weight")[1], 1.0)
        self.assertEqual(constraint(dig, weight="weight")[1], 1.0)


if __name__ == "__main__":
    unittest.main()
