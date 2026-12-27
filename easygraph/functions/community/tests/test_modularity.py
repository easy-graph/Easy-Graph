import math
import unittest

import easygraph as eg


class TestModularity(unittest.TestCase):
    def setUp(self):
        self.G = eg.Graph()
        self.G.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0)])

        self.DG = eg.DiGraph()
        self.DG.add_edges_from([(0, 1), (1, 2), (2, 0)])

        self.G_weighted = eg.Graph()
        self.G_weighted.add_edge(0, 1, weight=2)
        self.G_weighted.add_edge(1, 2, weight=3)
        self.G_weighted.add_edge(2, 0, weight=1)

        self.G_selfloop = eg.Graph()
        self.G_selfloop.add_edges_from([(0, 0), (1, 1), (0, 1)])

        self.G_empty = eg.Graph()

    def test_undirected_modularity(self):
        communities = [{0, 1}, {2, 3}]
        q = eg.functions.community.modularity(self.G, communities)
        self.assertIsInstance(q, float)

    def test_directed_modularity(self):
        communities = [{0, 1, 2}]
        q = eg.functions.community.modularity(self.DG, communities)
        self.assertIsInstance(q, float)

    def test_weighted_graph(self):
        communities = [{0, 1}, {2}]
        q = eg.functions.community.modularity(
            self.G_weighted, communities, weight="weight"
        )
        self.assertIsInstance(q, float)

    def test_self_loops(self):
        communities = [{0, 1}]
        q = eg.functions.community.modularity(self.G_selfloop, communities)
        self.assertIsInstance(q, float)

    def test_single_community(self):
        communities = [{0, 1, 2, 3}]
        q = eg.functions.community.modularity(self.G, communities)
        self.assertIsInstance(q, float)

    def test_each_node_its_own_community(self):
        communities = [{0}, {1}, {2}, {3}]
        q = eg.functions.community.modularity(self.G, communities)
        self.assertIsInstance(q, float)

    def test_empty_graph(self):
        for graph, groups in ((self.G_empty, []), (eg.Graph(), [{1}])):
            if groups:
                graph.add_node(1)
            with self.assertWarnsRegex(UserWarning, "zero total edge weight"):
                self.assertTrue(math.isnan(eg.modularity(graph, groups)))

    def test_invalid_partition(self):
        for groups in (
            [[0, 1, "9"], [2, 3]],
            [[0, [1]], [2, 3]],
            [[0, 1], [1, 2, 3]],
            [[0, 1], [2]],
        ):
            with self.subTest(groups=groups), self.assertWarns(UserWarning):
                self.assertTrue(math.isnan(eg.modularity(self.G, groups)))

    def test_single_pass_groups_and_loops(self):
        groups = (iter(members) for members in ([0, 1], [], [2, 3]))
        self.assertAlmostEqual(eg.modularity(self.G, groups), 0.0)
        self.assertAlmostEqual(eg.modularity(self.G_selfloop, [{0}, {1}]), 1 / 6)

    def test_directed_strength(self):
        graph = eg.DiGraph()
        for u, v, w in [(0, 1, 8), (2, 3, 8), (1, 2, 1)]:
            graph.add_edge(u, v, cost=w)
        score = eg.modularity(graph, [{0, 1}, {2, 3}], weight="cost")
        self.assertAlmostEqual(score, 128 / 289)

    def test_small_unsigned_edge_weights(self):
        import numpy as np

        graph = eg.Graph()
        for u, v in ((0, 1), (1, 2), (1, 3), (1, 1)):
            graph.add_edge(u, v, weight=np.uint8(200))
        self.assertAlmostEqual(eg.modularity(graph, [{u} for u in graph]), -0.1875)

    def test_csr_hub_and_empty_rows(self):
        import numpy as np

        # The first row crosses the per-block edge limit. All but two rows
        # are empty. The two sources sit on opposite sides of the cut.
        n = (1 << 18) + 11
        row = np.full(n + 1, n + 3, dtype=np.int32)
        row[0:2] = (0, n)
        col = np.arange(n + 3, dtype=np.int32)
        col[-3:] = (0, 1, n - 1)
        graph = eg.gpu.from_csr(row, col, np.ones(n + 3, dtype=np.uint8), directed=True)
        groups = [[0], range(1, n)]
        for w in (1, 200):
            if w != 1:
                graph.update_weights([(0, 0, w)])
            total = n + 2 + w
            expected = (w + 2) / total - (
                (n - 1 + w) * (w + 1) + 3 * (n + 1)
            ) / total**2
            self.assertAlmostEqual(eg.modularity(graph, groups), expected, places=13)

    def test_empty_community_list(self):
        q = eg.functions.community.modularity(self.G, [])
        self.assertEqual(q, 0.0)

    def test_non_list_communities(self):
        communities = ({0, 1}, {2, 3})
        q = eg.functions.community.modularity(self.G, communities)
        self.assertIsInstance(q, float)


if __name__ == "__main__":
    unittest.main()
