import unittest

from unittest.mock import patch

import easygraph as eg

from easygraph.functions.structural_holes import weakTie as weak_tie_module
from easygraph.functions.structural_holes.weakTie import weakTie
from easygraph.functions.structural_holes.weakTie import weakTieLocal
from easygraph.tests import require_cpp


class TestWeakTieFunctions(unittest.TestCase):
    def setUp(self):
        self.G = eg.DiGraph()
        self.G.add_edges_from(
            [
                (1, 5),
                (1, 4),
                (2, 1),
                (2, 6),
                (2, 9),
                (3, 4),
                (3, 1),
                (4, 3),
                (4, 1),
                (4, 5),
                (5, 4),
                (5, 8),
                (6, 1),
                (6, 2),
                (7, 2),
                (7, 3),
                (7, 10),
                (8, 4),
                (8, 5),
                (9, 6),
                (9, 10),
                (10, 7),
                (10, 9),
            ]
        )
        self.threshold = 0.2
        self.k = 3

    def test_weak_tie_returns_top_k(self):
        SHS_list, score_dict = weakTie(self.G.copy(), self.threshold, self.k)
        self.assertEqual(len(SHS_list), self.k)
        self.assertTrue(all(node in self.G.nodes for node in SHS_list))

    def test_weak_tie_zero_k(self):
        SHS_list, _ = weakTie(self.G.copy(), self.threshold, 0)
        self.assertEqual(SHS_list, [])

    def test_with_isolated_node(self):
        self.G.add_node(99)
        SHS_list, score_dict = weakTie(self.G.copy(), self.threshold, self.k)
        self.assertIn(99, score_dict)
        self.assertIsInstance(score_dict[99], (int, float))

    def test_local_add_and_remove(self):
        for n in (2, 3):
            graph = eg.DiGraph()
            graph.add_nodes_from(range(n))
            _, scores = weakTie(graph, 0.75, 1)
            self.assertEqual(weakTieLocal(graph, [(0, 1)], [], 0.75, scores, 1), [1])
            self.assertEqual(scores[1], 0.25)
            self.assertEqual(weakTieLocal(graph, [], [(0, 1)], 0.75, scores, 1), [0])
            self.assertEqual(scores, dict.fromkeys(graph, 0))
            self.assertEqual(graph.edges, [])

    def test_local_score_includes_both_incoming_contacts(self):
        graph = eg.DiGraph()
        graph.add_edge(1, 3)
        _, scores = weakTie(graph, 0.8, 1)
        self.assertEqual(weakTieLocal(graph, [(2, 3)], [], 0.8, scores, 1), [3])
        self.assertAlmostEqual(scores[3], 0.6)
        weakTieLocal(graph, [], [(2, 3)], 0.8, scores, 1)
        self.assertAlmostEqual(scores[3], 0.3)

    def test_native_local_update_with_scores_from_copy(self):
        require_cpp()
        graph = eg.DiGraphC()
        graph.add_edge(1, 3)
        _, scores = weakTie(graph.copy(), 0.8, 1)
        self.assertEqual(weakTieLocal(graph, [(2, 3)], [], 0.8, scores, 1), [3])
        self.assertAlmostEqual(scores[3], 0.6)
        self.assertEqual(graph[1][3]["strength"], 0.5)
        self.assertEqual(weakTieLocal(graph, [], [(2, 3)], 0.8, scores, 1), [3])
        self.assertAlmostEqual(scores[3], 0.3)

    def test_local_in_star_skips_leaf_traversals(self):
        graph = eg.DiGraph()
        graph.add_edges_from([(leaf, 0) for leaf in range(1, 33)])
        _, scores = weakTie(graph, 0.8, 1)
        before = scores[0]
        with patch.object(
            weak_tie_module,
            "_strongly_connected_components",
            wraps=weak_tie_module._strongly_connected_components,
        ) as components:
            top = weakTieLocal(graph, [(33, 0)], [], 0.8, scores, 1)
        self.assertEqual(top, [0])
        self.assertAlmostEqual(scores[0], before + 0.3)
        self.assertTrue(all(scores[leaf] == 0 for leaf in range(1, 34)))
        self.assertEqual(components.call_count, 1)

    def test_local_component_size_changes_two_hops_away(self):
        graph = eg.DiGraph()
        graph.add_edges_from([(1, 0), (1, 2)])
        _, scores = weakTie(graph, 0.5, 1)
        # Closing the cycle doubles the size of the component pointing at 2.
        weakTieLocal(graph, [(0, 1)], [], 0.5, scores, 1)
        self.assertAlmostEqual(scores[2], (0.5 - 1 / 3) / 2)
        weakTieLocal(graph, [], [(0, 1)], 0.5, scores, 1)
        self.assertAlmostEqual(scores[2], 0.5 - 1 / 3)

    def test_local_rejects_multigraph_before_editing(self):
        graph = eg.MultiDiGraph()
        with self.assertRaises(eg.EasyGraphNotImplemented):
            weakTieLocal(graph, [(0, 1)], [], 0.75, {}, 1)
        self.assertEqual(len(graph), 0)


if __name__ == "__main__":
    unittest.main()
