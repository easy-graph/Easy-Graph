import random
import unittest

from itertools import combinations
from unittest.mock import patch

import numpy as np

import easygraph as eg

from easygraph.exception import EasyGraphAlgorithmError


class TestLabelPropagationAlgorithms(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.graph_simple = eg.Graph()
        self.graph_simple.add_edges_from([(0, 1), (1, 2), (3, 4)])

        self.graph_weighted = eg.Graph()
        self.graph_weighted.add_edges_from(
            [
                (0, 1, {"weight": 3}),
                (1, 2, {"weight": 2}),
                (2, 0, {"weight": 4}),
                (3, 4, {"weight": 1}),
            ]
        )

        self.graph_disconnected = eg.Graph()
        self.graph_disconnected.add_edges_from([(0, 1), (2, 3), (4, 5)])

        self.graph_single_node = eg.Graph()
        self.graph_single_node.add_node(42)

        self.graph_empty = eg.Graph()

    def test_lpa(self):
        self.assertEqual(eg.functions.community.LPA(self.graph_single_node), {1: [42]})
        self.assertTrue(eg.functions.community.LPA(self.graph_simple))
        self.assertTrue(eg.functions.community.LPA(self.graph_weighted))
        self.assertTrue(eg.functions.community.LPA(self.graph_disconnected))

    def test_directed_oscillation(self):
        graph = eg.DiGraph()
        # Nodes 0..2 each see three votes for their own sink, two for the
        # previous sink and two for the previous node. An odd cycle cannot
        # alternate between adopting its own sink and the previous sink.
        for i in range(3):
            prev = (i - 1) % 3
            graph.add_edges_from([(3 + i, 6 + i), (9 + i, 6 + i), (12 + i, i)])
            voters = (6 + i, 3 + i, 9 + i, 6 + prev, 3 + prev, prev, 12 + prev)
            graph.add_edges_from((i, voter) for voter in voters)
        for seed in (0, 7, 13):
            random.seed(seed)
            with self.subTest(seed=seed), self.assertRaisesRegex(
                EasyGraphAlgorithmError, "did not converge"
            ):
                eg.LPA(graph)

    def test_directed_in_star(self):
        graph = eg.DiGraph()
        graph.add_edges_from((leaf, "sink") for leaf in range(2000))
        groups = eg.LPA(graph)
        self.assertEqual(len(groups), 1)
        self.assertCountEqual(groups[1], graph)

    def test_shared_connectivity_with_isolate(self):
        graph = eg.DiGraph()
        graph.add_edges_from([(0, 1), (2, 1)])
        graph.add_node("alone")
        for method, args in (
            (eg.LPA, ()),
            (eg.SLPA, (10, 0.1)),
            (eg.HANP, (0.1, 0.05)),
            (eg.BMLPA, (0.1,)),
        ):
            with self.subTest(method=method.__name__):
                groups = method(graph, *args)
                self.assertCountEqual(
                    [set(group) for group in groups.values()], [{0, 1, 2}, {"alone"}]
                )

    def test_bmlpa_propagates_to_the_end_of_a_long_chain(self):
        graph = eg.DiGraph()
        graph.add_edges_from((i, i + 1) for i in range(60))
        groups = eg.BMLPA(graph, p=0.1)
        self.assertEqual(len(groups), 1)
        self.assertCountEqual(groups[1], graph)

    def test_bmlpa_clique_and_overlapping_cores(self):
        graph = eg.complete_graph(4)
        groups = eg.BMLPA(graph, p=0.8)
        self.assertEqual(len(groups), 1)
        self.assertCountEqual(groups[1], graph)

        graph.add_edges_from(combinations((0, 4, 5, 6), 2))
        groups = eg.BMLPA(graph, p=0.8)
        self.assertCountEqual(
            [set(group) for group in groups.values()], [{0, 1, 2, 3}, {0, 4, 5, 6}]
        )

    def test_bmlpa_overlapping_groups_with_stable_sizes(self):
        graph = eg.DiGraph()
        graph.add_edges_from([(0, 0), (0, 1), (0, 2)])
        groups = eg.BMLPA(graph, p=0.1)
        self.assertCountEqual(
            [set(group) for group in groups.values()], [{0, 1}, {0, 2}]
        )

    def test_bmlpa_propagates_small_coefficients(self):
        graph = eg.DiGraph()
        graph.add_edge("x", "h")
        graph.add_edges_from(("h", sink) for sink in range(201))
        groups = eg.BMLPA(graph, p=0.1)
        self.assertCountEqual(
            [frozenset(group) for group in groups.values()],
            [frozenset(("x", "h", sink)) for sink in range(201)],
        )

    def test_slpa_frequency_threshold(self):
        graph = eg.DiGraph()
        graph.add_edge(0, 1)
        groups = eg.SLPA(graph, T=5, r=5 / 6)
        self.assertEqual(len(groups), 1)
        self.assertCountEqual(groups[1], [0, 1])
        self.assertEqual(eg.SLPA(graph, T=2, r=0.67), {1: [1]})

    def test_slpa_speaker_probabilities(self):
        graph = eg.DiGraph()
        graph.add_edges_from([(0, 1), (1, 2)])
        # Node 1 has heard node 2 twice when it speaks in round three.
        with patch.object(random, "shuffle", list.sort), patch.object(
            np.random, "multinomial", wraps=np.random.multinomial
        ) as draw:
            groups = eg.SLPA(graph, T=3, r=2 / 3)
        draw.assert_any_call(1, [1 / 3, 2 / 3])
        self.assertIn({1, 2}, [set(group) for group in groups.values()])

    def test_slpa_disjoint_groups_and_isolates(self):
        graph = eg.DiGraph()
        graph.add_nodes_from(range(2000))
        graph.add_edges_from([(0, 1), (2, 3)])
        groups = eg.SLPA(graph, T=1, r=0.5)
        self.assertCountEqual(
            [tuple(sorted(group)) for group in groups.values()],
            [(0, 1), (2, 3)] + [(node,) for node in range(4, 2000)],
        )

    def test_slpa(self):
        self.assertEqual(
            eg.functions.community.SLPA(self.graph_single_node, T=5, r=0.01), {1: [42]}
        )
        self.assertTrue(eg.functions.community.SLPA(self.graph_simple, T=10, r=0.1))
        self.assertTrue(
            eg.functions.community.SLPA(self.graph_disconnected, T=15, r=0.1)
        )

    def test_hanp(self):
        self.assertEqual(
            eg.functions.community.HANP(self.graph_single_node, m=0.1, delta=0.05),
            {1: [42]},
        )
        self.assertTrue(
            eg.functions.community.HANP(self.graph_simple, m=0.3, delta=0.1)
        )
        self.assertTrue(
            eg.functions.community.HANP(self.graph_weighted, m=0.5, delta=0.2)
        )

    def test_hanp_zero_weight(self):
        graph = eg.Graph()
        graph.add_edge(0, 1, weight=0)
        for m, hier in ((-0.1, 0), (0.1, 1)):
            with self.subTest(m=m, hier=hier):
                groups = eg.HANP(
                    graph, m=m, delta=0.05, hier_open=hier, combine_open=hier
                )
                self.assertEqual(len(groups), 1)
                self.assertCountEqual(groups[1], [0, 1])

    def test_bmlpa(self):
        self.assertEqual(
            eg.functions.community.BMLPA(self.graph_single_node, p=0.1), {1: [42]}
        )
        self.assertTrue(eg.functions.community.BMLPA(self.graph_simple, p=0.3))
        self.assertTrue(eg.functions.community.BMLPA(self.graph_weighted, p=0.2))


if __name__ == "__main__":
    unittest.main()
