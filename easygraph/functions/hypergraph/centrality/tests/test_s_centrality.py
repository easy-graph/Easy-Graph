import unittest

from importlib.util import find_spec

import numpy as np

import easygraph as eg


@unittest.skipIf(find_spec("torch") is None, "Hypergraph requires PyTorch")
class TestHypergraphSCentrality(unittest.TestCase):
    def setUp(self):
        # Simple test hypergraph
        self.hg = eg.Hypergraph(num_v=5, e_list=[(0, 1), (1, 2, 3), (3, 4)])
        self.empty_hg = eg.Hypergraph(num_v=1, e_list=[])
        self.singleton_hg = eg.Hypergraph(num_v=3, e_list=[(0,), (1,), (2,)])

    def test_s_betweenness_normal(self):
        result = eg.s_betweenness(self.hg)
        self.assertIsInstance(result, (list, dict))
        self.assertTrue(all(isinstance(x, (int, float)) for x in result))

    def test_s_closeness_normal(self):
        result = eg.s_closeness(self.hg)
        self.assertIsInstance(result, (list, dict))
        self.assertTrue(all(isinstance(x, (int, float)) for x in result))

    def test_s_eccentricity_all(self):
        result = eg.s_eccentricity(self.hg)
        self.assertIsInstance(result, dict)
        for v in result.values():
            self.assertIsInstance(v, (int, float, np.integer, np.floating))

    def test_s_eccentricity_edges_false(self):
        result = eg.s_eccentricity(self.hg, edges=False)
        self.assertIsInstance(result, dict)

    def test_s_eccentricity_invalid_source(self):
        with self.assertWarnsRegex(UserWarning, "Source hyperedge"):
            self.assertTrue(np.isnan(eg.s_eccentricity(self.hg, source=(999, 888))))
        with self.assertWarnsRegex(UserWarning, "Source node"):
            self.assertTrue(
                np.isnan(eg.s_eccentricity(self.hg, source=-1, edges=False))
            )

    def test_zero_id_and_vertex_projection(self):
        self.assertEqual(eg.s_eccentricity(self.hg, source=0), 2)
        self.assertEqual(eg.s_eccentricity(self.hg, edges=False, source=0), 3)
        self.assertEqual(eg.s_eccentricity(self.hg), {0: 2, 1: 1, 2: 2})
        self.assertEqual(
            eg.s_eccentricity(self.hg, edges=False), {0: 3, 1: 2, 2: 2, 3: 2, 4: 3}
        )

    def test_threshold_counts_hops_and_retains_isolates(self):
        h = eg.Hypergraph(num_v=4, e_list=[(0, 1, 2), (1, 2, 3)])
        self.assertEqual(eg.s_eccentricity(h, s=2), {0: 1, 1: 1})
        self.assertEqual(eg.s_eccentricity(h, s=3), {0: np.inf, 1: np.inf})
        self.assertEqual(eg.s_eccentricity(self.empty_hg), {})
        self.assertEqual(eg.s_eccentricity(self.empty_hg, edges=False), {0: 0})


if __name__ == "__main__":
    unittest.main()
