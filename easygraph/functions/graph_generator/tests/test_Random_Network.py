import os
import random
import tempfile
import unittest

from collections import Counter
from functools import partial
from itertools import combinations
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import easygraph as eg


class test_random_network(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(work.name)
        self.addCleanup(random.setstate, random.getstate())
        random.seed(18)

    def test_erdos_renyi_M(self):
        for directed, maximum in ((False, 28), (True, 56)):
            for count in (0, 1, 5, maximum - 1, maximum, maximum + 1):
                G = eg.erdos_renyi_M(8, count, directed)
                self.assertEqual(list(G), list(range(8)))
                self.assertEqual(G.is_directed(), directed)
                self.assertEqual(len(G.edges), min(count, maximum))
                self.assertTrue(all(u != v for u, v, _ in G.edges))

    def test_erdos_renyi_P(self):
        self.assertEqual(list(eg.erdos_renyi_P(8, 0.2)), list(range(8)))

    def test_fast_erdos_renyi_P(self):
        self.assertEqual(list(eg.fast_erdos_renyi_P(8, 0.2)), list(range(8)))
        for directed in (False, True):
            G = eg.fast_erdos_renyi_P(8, 5e-324, directed)
            self.assertEqual(list(G), list(range(8)))
            self.assertEqual(G.edges, [])

    def test_WS_Random(self):
        self.assertEqual(len(eg.WS_Random(8, 1, 0.5).edges), 8)
        ring = eg.WS_Random(8, 2, 0)
        self.assertEqual(set(ring[0]), {1, 2, 6, 7})
        for k in (0, 1, 3, 4, 7):
            G = eg.WS_Random(8, k, 1)
            self.assertEqual(list(G), list(range(8)))
            self.assertEqual(len(G.edges), min(8 * k, 28))
            self.assertTrue(all(u != v for u, v, _ in G.edges))

    def test_WS_Random_reuses_released_endpoint(self):
        # Only 3 is available for 0-1. After that swap, only 1 is free for 0-2.
        for swaps, neighbors in ((1, {2, 3, 4, 5}), (2, {1, 3, 4, 5})):
            # Pick the sole alternative for each swap, then keep the old endpoints.
            draws = iter([0] * swaps)
            with patch.object(
                random, "randrange", lambda stop: next(draws, stop - 1)
            ):
                G = eg.WS_Random(6, 2, 1)
            self.assertEqual(set(G[0]), neighbors)
            self.assertEqual(len(G.edges), 12)

    def test_graph_Gnm(self):
        for n, m in ((0, 0), (1, 0), (8, 5), (8, 28)):
            G = eg.graph_Gnm(n, m)
            self.assertEqual(list(G), list(range(n)))
            self.assertEqual(len(G.edges), m)
            self.assertTrue(all(d["weight"] == 1.0 for _, _, d in G.edges))

    def test_fixed_edge_set_probabilities(self):
        # Six possible edges give 15 equally likely graphs for both m=2 and m=4.
        trials = 1200
        for generate, n, pairs in (
            (eg.erdos_renyi_M, 4, combinations),
            (eg.graph_Gnm, 4, combinations),
            (partial(eg.erdos_renyi_M, directed=True), 3, permutations),
        ):
            edges = list(pairs(range(n), 2))
            for m in (2, 4):
                with self.subTest(generate=generate, m=m):
                    counts = Counter()
                    for _ in range(trials):
                        G = generate(n, m)
                        sample = tuple(e for e in edges if G.has_edge(*e))
                        counts[sample] += 1
                    expected = set(combinations(edges, m))
                    self.assertEqual(set(counts), expected)
                    for count in counts.values():
                        self.assertAlmostEqual(
                            count / trials, 1 / len(expected), delta=0.04
                        )

    def test_erdos_renyi_M_max_edges(self):
        n = 5
        max_edges = n * (n - 1) // 2
        G = eg.erdos_renyi_M(n, max_edges)
        self.assertEqual(len(G.edges), max_edges)

    def test_erdos_renyi_P_extreme_p(self):
        for generate in (eg.erdos_renyi_P, eg.fast_erdos_renyi_P):
            for n in (0, 1, 3, 10):
                for directed in (False, True):
                    G0 = generate(n, 0.0, directed)
                    G1 = generate(n, 1.0, directed)
                    self.assertEqual(list(G0), list(range(n)))
                    self.assertEqual(list(G1), list(range(n)))
                    self.assertEqual(G0.edges, [])
                    expected = {
                        (u, v) for u, v in permutations(range(n), 2)
                        if directed or u < v
                    }
                    self.assertEqual({(u, v) for u, v, _ in G1.edges}, expected)

    def test_directed_edge_probabilities(self):
        # Crossing the diagonal must not give any edge two chances to appear.
        trials, p = 1200, 0.5
        for generate in (eg.erdos_renyi_P, eg.fast_erdos_renyi_P):
            counts = Counter()
            reciprocal = 0
            for _ in range(trials):
                G = generate(3, p, directed=True)
                counts.update((u, v) for u, v, _ in G.edges)
                reciprocal += G.has_edge(0, 1) and G.has_edge(1, 0)
            self.assertEqual(set(counts), set(permutations(range(3), 2)))
            for count in counts.values():
                self.assertAlmostEqual(count / trials, p, delta=0.07)
            self.assertAlmostEqual(reciprocal / trials, p * p, delta=0.06)

    def test_output_is_opt_in(self):
        cases = (
            (eg.erdos_renyi_M, (5, 3)),
            (eg.erdos_renyi_M, (3, 3)),
            (eg.erdos_renyi_M, (3, 6, True)),
            (eg.erdos_renyi_P, (5, 0.4, True)),
            (eg.fast_erdos_renyi_P, (5, 0.4)),
            (eg.fast_erdos_renyi_P, (5, 0)),
            (eg.WS_Random, (8, 2, 1)),
            (eg.WS_Random, (5, 4, 1)),
        )
        for generate, args in cases:
            generate(*args)
        self.assertEqual(os.listdir(), [])
        default = Path("RandomNetwork.txt")
        default.write_text("keep")
        output = Path("output.txt")
        for generate, args in cases:
            generate(*args, FilePath=None)
            G = generate(*args, FilePath=output)
            pairs = [(u, v) for u, v, _ in G.edges]
            if not G.is_directed():
                pairs += [(v, u) for u, v in pairs]
            expected = "".join(f"{u} {v}\n" for u, v in sorted(pairs))
            self.assertEqual(output.read_text(), expected)
            self.assertEqual(default.read_text(), "keep")

    def test_fast_erdos_renyi_P_large_p(self):
        G = eg.fast_erdos_renyi_P(10, 0.9)
        self.assertEqual(len(G.nodes), 10)

    def test_WS_Random_structure(self):
        G = eg.WS_Random(10, 2, 0.1)
        self.assertEqual(len(G.nodes), 10)
        self.assertTrue(all(0 <= u < 10 and 0 <= v < 10 for u, v, *_ in G.edges))

    def test_WS_Random_invalid_k(self):
        G = eg.WS_Random(5, 5, 0.1)
        self.assertIsNone(G)

    def test_graph_Gnm_basic(self):
        G = eg.graph_Gnm(10, 15)
        self.assertEqual(len(G.nodes), 10)
        self.assertEqual(len(G.edges), 15)

    def test_graph_Gnm_invalid_inputs(self):
        with self.assertRaises(AssertionError):
            eg.graph_Gnm(1, 1)
        with self.assertRaises(AssertionError):
            eg.graph_Gnm(5, 11)  # 5*4/2 = 10 max


if __name__ == "__main__":
    unittest.main()
