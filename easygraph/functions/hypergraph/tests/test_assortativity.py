import unittest

from importlib.util import find_spec

import numpy as np

import easygraph as eg

from easygraph.utils.exception import EasyGraphError


@unittest.skipIf(find_spec("torch") is None, "Hypergraph requires PyTorch")
class test_assortativity(unittest.TestCase):
    def setUp(self):
        self.edges = [(8, 9), (1, 2), (8, 4), (3, 6), (1, 3), (6, 4)]
        self.hg = [
            eg.Hypergraph(num_v=10, e_list=self.edges, e_property=None),
            eg.Hypergraph(num_v=2, e_list=[(0, 1)]),
        ]
        # Valid uniform hypergraph
        self.hg_uniform = eg.Hypergraph(
            num_v=5,
            e_list=[
                (0, 1, 2),
                (1, 2, 3),
                (2, 3, 4),
            ],
        )

        # Non-uniform hypergraph
        self.hg_non_uniform = eg.Hypergraph(
            num_v=4,
            e_list=[
                (0, 1),
                (2, 3, 0),
            ],
        )

        # Singleton edge hypergraph (still needs num_v > 0)
        self.hg_singleton = eg.Hypergraph(
            num_v=3,
            e_list=[
                (0,),
                (1, 2),
            ],
        )

        # "Empty" hypergraph (has 1 node but no edges)
        self.hg_empty = eg.Hypergraph(
            num_v=1,
            e_list=[],
        )

    def test_dynamical_assortativity(self):
        # Five degree-two nodes, two leaves and three isolates.
        self.assertAlmostEqual(eg.dynamical_assortativity(self.hg[0]), -1 / 121)
        self.assertEqual(eg.dynamical_assortativity(self.hg[1]), 0.0)

    def test_degree_assortativity(self):
        for i in self.hg:
            self.assertLessEqual(abs(eg.degree_assortativity(i)), 1.0)

    def test_dynamical_assortativity_valid(self):
        result = eg.dynamical_assortativity(self.hg_uniform)
        self.assertIsInstance(result, float)

    def test_dynamical_assortativity_raises_on_empty(self):
        with self.assertRaises(EasyGraphError):
            eg.dynamical_assortativity(self.hg_empty)

    def test_dynamical_assortativity_raises_on_singleton(self):
        with self.assertRaises(EasyGraphError):
            eg.dynamical_assortativity(self.hg_singleton)

    def test_dynamical_assortativity_raises_on_nonuniform(self):
        with self.assertRaises(EasyGraphError):
            eg.dynamical_assortativity(self.hg_non_uniform)

    def test_degree_assortativity_raises_on_invalid_kind(self):
        with self.assertRaises(EasyGraphError):
            eg.degree_assortativity(self.hg_uniform, kind="invalid")

    def test_degree_assortativity_raises_on_singleton(self):
        with self.assertRaises(EasyGraphError):
            eg.degree_assortativity(self.hg_singleton)

    def test_degree_assortativity_raises_on_empty(self):
        with self.assertRaises(EasyGraphError):
            eg.degree_assortativity(self.hg_empty)

    def test_pairs_handle_constant_degrees_without_dividing_by_zero(self):
        pair = eg.Hypergraph(num_v=2, e_list=[(0, 1)])
        single = eg.Hypergraph(num_v=1, e_list=[(0,)])
        with np.errstate(all="raise"):
            for exact in (True, False):
                self.assertEqual(eg.degree_assortativity(pair, exact=exact), 0.0)
                with self.assertRaisesRegex(EasyGraphError, "two or more"):
                    eg.degree_assortativity(single, exact=exact)
            self.assertEqual(
                eg.degree_assortativity(self.hg_singleton, exact=True), 0.0
            )

    def test_sample_is_validated_before_drawing_even_one_edge(self):
        with self.assertRaisesRegex(EasyGraphError, "exact=True"):
            eg.degree_assortativity(self.hg_singleton, num_samples=1)
        with self.assertRaisesRegex(EasyGraphError, "num_samples"):
            eg.degree_assortativity(self.hg_uniform, num_samples=0)


if __name__ == "__main__":
    unittest.main()
