import unittest

import easygraph as eg


class TestMotif:
    @classmethod
    def setup_class(self):
        self.G = eg.Graph()
        self.G.add_nodes_from([1, 2, 3, 4, 5])
        self.G.add_edges_from([(1, 3), (2, 3), (3, 4), (4, 5), (3, 5)])

    def test_esu(self):
        res = eg.enumerate_subgraph(self.G, 3)
        res = [list(x) for x in res]
        exp_res = [{1, 3, 4}, {1, 2, 3}, {1, 3, 5}, {2, 3, 5}, {2, 3, 4}, {3, 4, 5}]
        exp_res = [list(x) for x in exp_res]
        assert sorted(res) == sorted(exp_res)


class TestMotifEnumeration(unittest.TestCase):
    def setUp(self):
        # Triangle plus a tail
        self.G = eg.Graph()
        self.G.add_edges_from(
            [(1, 2), (2, 3), (3, 1), (3, 4), (4, 5)]  # triangle  # tail
        )
        self.triples = [{1, 2, 3}, {1, 3, 4}, {2, 3, 4}, {3, 4, 5}]

    def test_esu_enumeration_correct(self):
        motifs = eg.enumerate_subgraph(self.G, 3)
        self.assertCountEqual(motifs, self.triples)

    def test_empty_graph(self):
        G = eg.Graph()
        motifs = eg.enumerate_subgraph(G, 3)
        self.assertEqual(motifs, [])

    def test_graph_smaller_than_k(self):
        G = eg.Graph()
        G.add_edges_from([(1, 2)])
        motifs = eg.enumerate_subgraph(G, 3)
        self.assertEqual(motifs, [])

    def test_k_equals_1(self):
        G = eg.Graph()
        G.add_nodes_from([1, 2, 3])
        motifs = eg.enumerate_subgraph(G, 1)
        expected = [{1}, {2}, {3}]
        motifs = [set(m) for m in motifs]
        self.assertEqual(sorted(motifs), sorted(expected))

    def test_random_enumerate_cut_prob_valid(self):
        cut_prob = [1.0] * 3
        motifs = eg.random_enumerate_subgraph(self.G, 3, cut_prob)
        self.assertCountEqual(motifs, self.triples)

    def test_random_enumerate_cut_prob_invalid_length(self):
        cut_prob = [1.0, 0.9]
        with self.assertRaises(eg.EasyGraphError):
            eg.random_enumerate_subgraph(self.G, 3, cut_prob)

    def test_random_enumerate_zero_cut_prob(self):
        cut_prob = [0.0, 0.0, 0.0]
        motifs = eg.random_enumerate_subgraph(self.G, 3, cut_prob)
        self.assertEqual(motifs, [])

    def test_directed_graph_enumeration(self):
        DG = eg.DiGraph()
        DG.add_edges_from([(1, 2), (2, 3), (3, 1)])
        motifs = eg.enumerate_subgraph(DG, 3)
        motifs = [set(m) for m in motifs]
        self.assertIn({1, 2, 3}, motifs)

    def test_multigraph_error(self):
        MG = eg.MultiGraph()
        MG.add_edges_from([(1, 2), (2, 3)])
        with self.assertRaises(eg.EasyGraphNotImplemented):
            eg.enumerate_subgraph(MG, 3)
        with self.assertRaises(eg.EasyGraphNotImplemented):
            eg.random_enumerate_subgraph(MG, 3, [1.0] * 3)

    def test_incoming_paths_and_incomparable_labels(self):
        g = eg.DiGraph()
        center = (2, "x")
        g.add_nodes_from([1, center, "1", 9])
        g.add_edges_from([(center, 1), (center, "1"), (1, center), (center, center)])
        expected = [{1, center, "1"}]
        self.assertEqual(eg.enumerate_subgraph(g, 3), expected)
        self.assertEqual(eg.random_enumerate_subgraph(g, 3, [1] * 3), expected)
        self.assertEqual(eg.random_enumerate_subgraph(g, 3, [1, 0, 1]), [])
        self.assertIn({9}, eg.enumerate_subgraph(g, 1))

    def test_validate_size_and_probabilities_before_search(self):
        for k in (-1, 0):
            with self.assertRaises(ValueError):
                eg.enumerate_subgraph(self.G, k)
        for p in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                eg.random_enumerate_subgraph(self.G, 2, [1, p])

    def test_long_path_does_not_use_python_recursion(self):
        g = eg.path_graph(1100)
        self.assertEqual(eg.enumerate_subgraph(g, 1100), [set(g)])
