import random
import unittest

from itertools import chain
from itertools import repeat
from unittest.mock import patch

import numpy as np

import easygraph as eg


class TestMaxBlockMethods(unittest.TestCase):
    def setUp(self):
        self.G = eg.DiGraph()
        self.G.add_edges_from(
            [
                (0, 1),
                (1, 2),
                (2, 0),  # Strongly connected
                (2, 3),
                (3, 4),
                (4, 2),  # Another cycle
            ]
        )
        for e in self.G.edges:
            self.G[e[0]][e[1]]["weight"] = 0.9

        self.f_set = {node: 0.5 for node in self.G.nodes}

    def test_maxBlockFast_single_node(self):
        G = eg.DiGraph()
        G.add_node(0)
        result = eg.maxBlockFast(G, k=1, f_set={0: 1.0}, L=1)
        self.assertEqual(result, [0])
        self.assertEqual(eg.maxBlock(G, k=1), [0])
        self.assertEqual(eg.maxBlockFast(G, k=1), [0])

    def test_maxBlockFast_disconnected_graph(self):
        G = eg.DiGraph()
        G.add_nodes_from([0, 1, 2])
        result = eg.maxBlockFast(G, k=2, f_set={0: 0.2, 1: 0.3, 2: 0.5}, L=2)
        self.assertEqual(len(result), 2)

    def test_maxBlock_basic(self):
        result = eg.maxBlock(
            self.G.copy(),
            k=2,
            f_set=self.f_set,
            delta=1,
            eps=0.5,
            c=1,
            flag_weight=True,
        )
        self.assertEqual(len(result), 2)

    def test_maxBlock_unweighted_graph(self):
        G = self.G.copy()
        for e in G.edges:
            del G[e[0]][e[1]]["weight"]
        result = eg.maxBlock(G, k=2, f_set=self.f_set)
        self.assertEqual(len(result), 2)

    def test_maxBlock_random_f_set(self):
        result = eg.maxBlock(self.G.copy(), k=2, f_set=None, flag_weight=True)
        self.assertEqual(len(result), 2)

    def test_maxBlock_invalid_k(self):
        for method in (eg.maxBlock, eg.maxBlockFast):
            with patch.object(
                random, "random", side_effect=AssertionError
            ), patch.object(self.G, "copy", side_effect=AssertionError):
                with self.assertRaisesRegex(IndexError, "number of nodes"):
                    method(self.G, k=100, f_set=self.f_set)

    def test_random_thresholds_leave_input_unchanged(self):
        for method in (eg.maxBlock, eg.maxBlockFast):
            for attrs in ({}, {"weight": 0.01}):
                graph = eg.DiGraph()
                graph.add_edges_from([(0, 1), (1, 2)], kind="link", **attrs)
                before = [(u, v, dict(d)) for u, v, d in graph.edges]
                generation = graph._mutation_generation
                cache = graph.cache
                # Two fixed edge thresholds, then all trials activate both.
                draws = chain([0.9, 0.9], repeat(0.0))
                with patch.object(random, "random", draws.__next__), patch.object(
                    random, "choice", lambda nodes: nodes[0]
                ):
                    self.assertEqual(method(graph, 1, f_set={0: 1, 1: 0, 2: 0}), [1])
                self.assertEqual(graph.edges, before)
                self.assertEqual(graph._mutation_generation, generation)
                self.assertIs(graph.cache, cache)

    def test_live_edge_thresholds(self):
        rates = {0: 1, 1: 0, 2: 0}
        for weight, draw, expected in [
            (0.1, 0.0, [0]),
            (1, 0.89, [1]),
            (1, 0.9, [0]),
            (1, 0.95, [0]),
        ]:
            graph = eg.DiGraph()
            graph.add_edges_from([(0, 1), (1, 2)], weight=weight)
            with self.subTest(weight=weight, draw=draw), patch.object(
                random, "random", lambda: draw
            ):
                result = eg.maxBlockFast(graph, 1, rates, L=1, flag_weight=True)
                self.assertEqual(result, expected)

    def test_integer_rates_do_not_overflow(self):
        graph = eg.DiGraph()
        graph.add_edges_from([(0, 1), (1, 2)], weight=1)
        with np.errstate(over="raise"), patch.object(
            random, "random", lambda: 0
        ), patch.object(random, "choice", lambda nodes: nodes[0]):
            for scalar in (int, np.int8):
                rates = {v: scalar(v == 0) for v in graph}
                for trials in (64, 128):
                    result = eg.maxBlockFast(
                        graph, 1, rates, L=trials, flag_weight=True
                    )
                    self.assertEqual(result, [1])
                self.assertEqual(eg.maxBlock(graph, 1, rates, flag_weight=True), [1])
                self.assertIsInstance(rates[0], scalar)

    def test_no_blockable_path_skips_sampling(self):
        for edges in (
            [(0, 1)],
            [(0, i) for i in range(1, 1024)],
            [(0, 1), (1, 0), (1, 1)],
        ):
            graph = eg.DiGraph()
            graph.add_nodes_from(range(1024))
            graph.add_edges_from(edges)
            rates = dict.fromkeys(graph, 1)
            with patch.object(random, "random", side_effect=AssertionError):
                for method in (eg.maxBlock, eg.maxBlockFast):
                    self.assertEqual(method(graph, 2, rates), [0, 1])

    def test_inactive_path_skips_estimation(self):
        graph = eg.DiGraph()
        graph.add_edge(0, 1, weight=1)
        graph.add_edge(1, 2, weight=0.1)
        rates = dict.fromkeys(graph, 1)
        with patch.object(random, "choice", side_effect=AssertionError):
            self.assertEqual(eg.maxBlock(graph, 1, rates, flag_weight=True), [0])

    def test_zero_rate_source_counts_as_an_empty_trial(self):
        graph = eg.DiGraph()
        graph.add_edges_from([(0, 1), (1, 2)], weight=1)
        rates = {0: 1, 1: 0, 2: 0}
        with patch.object(random, "choice", lambda nodes: nodes[1]), patch.object(
            random, "random", side_effect=AssertionError
        ), self.assertWarnsRegex(UserWarning, "OPT"):
            self.assertEqual(eg.maxBlock(graph, 1, rates, flag_weight=True), [0])

    def test_low_propagation_still_samples_the_chain(self):
        graph = eg.DiGraph()
        graph.add_edges_from([(0, 1), (1, 2)], weight=1)
        # The first guess is 0.5, but even sampling only source 0 gives 0.375.
        rates = {0: 0.125, 1: 0.125, 2: 0.25}
        with patch.object(random, "random", lambda: 0), patch.object(
            random, "choice", lambda nodes: nodes[0]
        ):
            for delta in (1, 2):
                with self.assertWarnsRegex(UserWarning, "OPT"):
                    result = eg.maxBlock(graph, 1, rates, delta=delta, flag_weight=True)
                self.assertEqual(result, [1])

    def test_live_edge_blockers(self):
        # Each score counts targets that become unreachable after removal,
        # excluding the removed node and the source itself.
        cases = [
            ([(0, 1), (1, 2)], {0: 1}, [1]),
            ([(0, 1), (1, 2), (3, 4), (4, 5)], {0: 0.5, 3: 1}, [4, 1]),
            ([(0, 1), (1, 2), (2, 0)], {0: 1}, [1]),
            ([(0, 1), (1, 2), (2, 3)], {0: 1, 1: 0.5}, [1, 2]),
            ([(0, 1), (1, 2), (2, 3), (3, 1)], {0: 1}, [1, 2]),
            # The two paths to 3 bypass each other. Node 1 only blocks 7.
            # Scores of 4, 3, 5 and 1 are 5, 4.5, 2.5 and 1 respectively.
            (
                [(0, 1), (0, 2), (1, 3), (2, 3), (1, 7), (3, 4), (4, 5), (5, 6)],
                {0: 1, 1: 0.25, 2: 0.25, 3: 1},
                [4, 3, 5, 1],
            ),
        ]
        for edges, sources, expected in cases:
            graph = eg.DiGraph()
            graph.add_edges_from(edges, weight=1)
            rates = {node: sources.get(node, 0) for node in graph}
            with self.subTest(edges=edges), patch.object(random, "random", lambda: 0):
                result = eg.maxBlockFast(
                    graph, len(expected), rates, L=1, flag_weight=True
                )
                self.assertEqual(result, expected)

    def test_partial_sharing_rates(self):
        graph = eg.DiGraph()
        graph.add_edges_from([("source", 4), (4, "end")], weight=1)
        rates = {"source": 1}
        with patch.object(random, "random", lambda: 0):
            with self.assertWarnsRegex(UserWarning, "sharing rates"):
                result = eg.maxBlockFast(graph, 1, rates, L=1, flag_weight=True)
        self.assertEqual(result, [4])
        self.assertEqual(rates, {"source": 1})

    def test_empty_rates_warn_before_early_return(self):
        for edges in ([], [(0, 1), (1, 2)]):
            graph = eg.DiGraph()
            graph.add_nodes_from(range(3))
            graph.add_edges_from(edges)
            for method in (eg.maxBlock, eg.maxBlockFast):
                with self.assertWarnsRegex(UserWarning, "sharing rates"):
                    self.assertEqual(method(graph, 1, {}), [0])

    def test_invalid_sampling_parameters(self):
        single = eg.DiGraph()
        single.add_node(0)
        isolates = eg.DiGraph()
        isolates.add_nodes_from(range(3))
        for graph in (self.G, single, isolates):
            for count in (0, -1):
                with self.assertRaisesRegex(ValueError, "L must be positive"):
                    eg.maxBlockFast(graph, 1, L=count)
            with self.assertRaisesRegex(ValueError, "delta"):
                eg.maxBlock(graph, 1, delta=0)


if __name__ == "__main__":
    unittest.main()
