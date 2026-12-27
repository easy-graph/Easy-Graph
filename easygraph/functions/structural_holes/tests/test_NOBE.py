import unittest

from importlib.util import find_spec

import easygraph as eg


requires_sklearn = unittest.skipIf(
    find_spec("sklearn") is None, "NOBE spanner detection requires scikit-learn"
)


class TestNOBESpanners(unittest.TestCase):
    def setUp(self):
        self.G = eg.datasets.get_graph_karateclub()

    @requires_sklearn
    def test_nobe_sh_basic(self):
        result = eg.NOBE_SH(self.G, K=2, topk=3)
        self.assertEqual(len(result), 3)
        self.assertTrue(all(node in self.G.nodes for node in result))

    @requires_sklearn
    def test_nobe_ga_sh_basic(self):
        result = eg.NOBE_GA_SH(self.G, K=2, topk=3)
        self.assertEqual(len(result), 3)

    @requires_sklearn
    def test_nobe_sh_topk_equals_n(self):
        result = eg.NOBE_SH(self.G, K=2, topk=self.G.number_of_nodes())
        self.assertEqual(len(result), self.G.number_of_nodes())

    @requires_sklearn
    def test_nobe_ga_sh_topk_greater_than_n(self):
        result = eg.NOBE_GA_SH(self.G, K=2, topk=self.G.number_of_nodes() + 5)
        self.assertEqual(len(result), self.G.number_of_nodes())

    @requires_sklearn
    def test_nobe_sh_k_equals_1(self):
        result = eg.NOBE_SH(self.G, K=1, topk=2)
        self.assertEqual(len(result), 2)

    @requires_sklearn
    def test_nobe_ga_sh_k_equals_1(self):
        result = eg.NOBE_GA_SH(self.G, K=1, topk=2)
        self.assertEqual(len(result), 2)

    @requires_sklearn
    def test_nobe_sh_disconnected_graph(self):
        G = eg.Graph()
        G.add_edges_from([(1, 2), (3, 4)])
        result = eg.NOBE_SH(G, K=2, topk=2)
        self.assertEqual(len(result), 2)

    @requires_sklearn
    def test_nobe_ga_sh_disconnected_graph(self):
        G = eg.Graph()
        G.add_edges_from([(1, 2), (3, 4)])
        result = eg.NOBE_GA_SH(G, K=2, topk=2)
        self.assertEqual(len(result), 2)

    def test_nobe_sh_empty_graph(self):
        G = eg.Graph()
        with self.assertRaises(ValueError):
            eg.NOBE_SH(G, K=2, topk=1)

    def test_nobe_ga_sh_empty_graph(self):
        G = eg.Graph()
        with self.assertRaises(ValueError):
            eg.NOBE_GA_SH(G, K=2, topk=1)

    def test_nobe_sh_invalid_k(self):
        with self.assertRaises(ValueError):
            eg.NOBE_SH(self.G, K=0, topk=3)

    def test_nobe_ga_sh_invalid_k(self):
        with self.assertRaises(ValueError):
            eg.NOBE_GA_SH(self.G, K=0, topk=3)

    def test_nobe_sh_invalid_topk(self):
        with self.assertRaises(ValueError):
            eg.NOBE_SH(self.G, K=2, topk=0)

    def test_nobe_ga_sh_invalid_topk(self):
        with self.assertRaises(ValueError):
            eg.NOBE_GA_SH(self.G, K=2, topk=0)

    def test_spanner_inputs_are_checked_before_importing_the_clusterer(self):
        from unittest.mock import patch

        with patch.dict("sys.modules", {"sklearn": None, "sklearn.cluster": None}):
            for detect in (eg.NOBE_SH, eg.NOBE_GA_SH):
                with self.assertRaisesRegex(ValueError, "clusters"):
                    detect(self.G, K=len(self.G) + 1, topk=3)
                with self.assertRaises(TypeError):
                    detect(self.G, K=2, topk=1.5)

    def test_relative_deviation_handles_zero_radius(self):
        import numpy as np

        from easygraph.functions.structural_holes.NOBE import RDS

        labels = {0: "a", 1: "b", 2: "b"}
        centers = {"a": [0], "b": [1, 2]}
        points = {i: np.array([float(i)]) for i in labels}
        with np.errstate(all="raise"):
            self.assertEqual(RDS(labels, centers, points, 1), {0: 0.0, 1: 1.0, 2: 1.0})


if __name__ == "__main__":
    unittest.main()
