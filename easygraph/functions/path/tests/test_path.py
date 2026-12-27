import unittest

import easygraph as eg


class test_path(unittest.TestCase):
    def setUp(self):
        self.g1 = eg.get_graph_karateclub()

        # source graph: https://zh.wikipedia.org/zh-cn/%E6%88%B4%E5%85%8B%E6%96%AF%E7%89%B9%E6%8B%89%E7%AE%97%E6%B3%95#/media/File:Dijkstra_Animation.gif
        edges = [(1, 2), (1, 3), (1, 6), (2, 3), (2, 4), (3, 4), (3, 6), (4, 5), (5, 6)]
        self.g2 = eg.Graph(edges)
        self.g2.add_edges(
            edges,
            edges_attr=[
                {"weight": 7},
                {"weight": 9},
                {"weight": 14},
                {"weight": 10},
                {"weight": 15},
                {"weight": 11},
                {"weight": 2},
                {"weight": 6},
                {"weight": 9},
            ],
        )

        # source graph: https://static.javatpoint.com/tutorial/daa/images/dijkstra-algorithm.png
        self.g3 = eg.Graph()
        edges = [
            (0, 1),
            (0, 4),
            (1, 4),
            (1, 2),
            (4, 5),
            (4, 8),
            (2, 3),
            (2, 6),
            (2, 8),
            (5, 6),
            (5, 8),
            (3, 6),
            (3, 7),
            (6, 7),
        ]

        self.g3.add_edges(
            edges,
            edges_attr=[
                {"weight": 4},
                {"weight": 1},
                {"weight": 11},
                {"weight": 8},
                {"weight": 1},
                {"weight": 7},
                {"weight": 7},
                {"weight": 4},
                {"weight": 2},
                {"weight": 2},
                {"weight": 6},
                {"weight": 14},
                {"weight": 9},
                {"weight": 10},
            ],
        )
        self.g4 = eg.Graph()
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]
        self.g4.add_edges(
            edges,
            edges_attr=[
                {"weight": -1},
                {"weight": -2},
                {"weight": -3},
                {"weight": -4},
                {"weight": -5},
                {"weight": -6},
            ],
        )

    def test_Dijkstra(self):
        self.assertEqual(
            eg.Dijkstra(self.g2, node=1), {1: 0, 2: 7, 3: 9, 4: 20, 5: 20, 6: 11}
        )
        self.assertEqual(eg.Dijkstra(self.g3, node=0)[6], 4)

    def test_Floyd(self):
        for g in (self.g2, self.g3):
            rows = eg.Floyd(g)
            for source in g:
                self.assertEqual(rows[source], eg.single_source_dijkstra(g, source))

    def test_spanning_tree_costs(self):
        for g, total in ((self.g2, 33), (self.g3, 30), (self.g4, -15)):
            for fn in (eg.Prim, eg.Kruskal):
                with self.subTest(algorithm=fn.__name__, total=total):
                    tree = fn(g)
                    self.assertEqual(sum(map(len, tree.values())), len(g) - 1)
                    self.assertEqual(
                        sum(sum(row.values()) for row in tree.values()), total
                    )

    def test_single_source_bfs(self):
        self.assertEqual(
            eg.single_source_bfs(self.g2, 1, target=5),
            {1: 0, 2: 1, 3: 1, 6: 1, 4: 2, 5: 2},
        )
        self.assertEqual(eg.single_source_bfs(self.g3, 0, target=6)[6], 3)
        self.assertEqual(eg.single_source_bfs(self.g4, 0, target=3), {0: 0, 1: 1, 3: 1})

    def test_missing_source_from_text_input(self):
        # Reading an identifier from input() produces text, even for a digit.
        with self.assertWarnsRegex(UserWarning, "Source node '1' is not in the graph"):
            self.assertEqual(eg.single_source_bfs(self.g2, "1"), {})
        self.assertNotIn("1", self.g2)
        self.assertEqual(eg.single_source_bfs(self.g2, 1)[5], 2)

    def test_single_source_dijkstra(self):
        self.assertEqual(
            eg.single_source_dijkstra(self.g3, 0, target=6),
            {0: 0, 4: 1, 5: 2, 1: 4, 6: 4},
        )

    def test_multi_source_dijkstra(self):
        self.assertEqual(
            eg.multi_source_dijkstra(self.g2, list(self.g2)), eg.Floyd(self.g2)
        )
        with self.assertRaises(ValueError):
            eg.multi_source_dijkstra(self.g4, list(self.g4))

    def test_dijkstra_negative_weights_raises(self):
        with self.assertRaises(ValueError):
            eg.Dijkstra(self.g4, node=0)

    def test_dijkstra_disconnected_graph(self):
        g = eg.Graph()
        g.add_edges([(1, 2)], edges_attr=[{"weight": 3}])
        g.add_node(3)  # disconnected
        result = eg.Dijkstra(g, node=1)
        self.assertIn(3, g.nodes)
        self.assertNotIn(3, result)

    def test_floyd_disconnected_graph(self):
        g = eg.Graph()
        g.add_edges([(1, 2)], edges_attr=[{"weight": 3}])
        g.add_node(3)
        result = eg.Floyd(g)
        self.assertEqual(result[1][3], float("inf"))
        self.assertEqual(result[3][3], 0)

    def test_prim_disconnected_graph(self):
        g = eg.Graph()
        g.add_edges([(0, 1), (2, 3)], edges_attr=[{"weight": 1}, {"weight": 1}])
        result = eg.Prim(g)
        count = sum(len(v) for v in result.values())
        self.assertLess(
            count, len(g.nodes) - 1
        )  # not enough edges to connect all nodes

    def test_kruskal_disconnected_graph(self):
        g = eg.Graph()
        g.add_edges([(0, 1), (2, 3)], edges_attr=[{"weight": 1}, {"weight": 1}])
        result = eg.Kruskal(g)
        count = sum(len(v) for v in result.values())
        self.assertLess(count, len(g.nodes) - 1)

    def test_spfa_requires_native_graph(self):
        with self.assertRaises(eg.EasyGraphError):
            eg.Spfa(self.g2, 0)

    def test_single_source_bfs_no_target(self):
        result = eg.single_source_bfs(self.g2, 1)
        self.assertIn(0, result.values())  # BFS level exists
        self.assertIsInstance(result, dict)

    def test_single_source_bfs_unreachable_target(self):
        g = eg.Graph()
        g.add_edges([(1, 2)], edges_attr=[{"weight": 1}])
        g.add_node(99)
        result = eg.single_source_bfs(g, 1, target=99)
        self.assertEqual(result, {1: 0, 2: 1})

    def test_single_source_bfs_missing_target(self):
        with self.assertWarnsRegex(UserWarning, "Target node 99"):
            result = eg.single_source_bfs(self.g2, 1, target=99)
        self.assertEqual(result, eg.single_source_bfs(self.g2, 1))

    def test_multi_source_dijkstra_empty_sources(self):
        result = eg.multi_source_dijkstra(self.g2, sources=[])
        self.assertEqual(result, {})

    def test_multi_source_dijkstra_matches_single(self):
        sources = [1, 2]
        multi = eg.multi_source_dijkstra(self.g2, sources)
        for s in sources:
            single = eg.single_source_dijkstra(self.g2, s)
            self.assertEqual(multi[s], single)


if __name__ == "__main__":
    unittest.main()
