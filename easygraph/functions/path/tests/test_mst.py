import unittest

import numpy as np

import easygraph as eg


class test_mst(unittest.TestCase):
    def setUp(self):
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

        self.g4 = eg.DiGraph()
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
        self.nan_graph = eg.Graph()
        self.nan_graph.add_edges(
            [(0, 1), (1, 2)], edges_attr=[{"weight": float("nan")}, {"weight": 1}]
        )

        self.no_weight_graph = eg.Graph()
        self.no_weight_graph.add_edges([(0, 1), (1, 2)])

        self.negative_weight_graph = eg.Graph()
        self.negative_weight_graph.add_edges(
            [(0, 1), (1, 2), (2, 3)],
            edges_attr=[{"weight": -1}, {"weight": -2}, {"weight": -3}],
        )

        self.disconnected_graph = eg.Graph()
        self.disconnected_graph.add_edges(
            [(0, 1), (2, 3)], edges_attr=[{"weight": 1}, {"weight": 2}]
        )

        self.G = eg.Graph()
        self.G.add_edges(
            [(0, 1), (1, 2), (2, 3), (3, 0)],
            edges_attr=[{"weight": 1}, {"weight": 2}, {"weight": 3}, {"weight": 4}],
        )

    def assert_cost(self, edges, count, total):
        weights = [attrs["weight"] for _, _, attrs in edges]
        self.assertEqual(len(weights), count)
        self.assertEqual(sum(weights), total)

    def test_minimum_spanning_edges(self):
        self.assert_cost(eg.minimum_spanning_edges(self.g2), 5, 33)
        self.assert_cost(eg.minimum_spanning_edges(self.g4), 3, -15)

    def test_maximum_spanning_edges(self):
        self.assert_cost(eg.maximum_spanning_edges(self.g2), 5, 58)
        self.assert_cost(eg.maximum_spanning_edges(self.g4), 3, -6)

    def test_minimum_spanning_tree(self):
        self.assert_cost(eg.minimum_spanning_tree(self.g2).edges, 5, 33)
        self.assert_cost(eg.minimum_spanning_tree(self.g4).edges, 3, -15)

    def test_maximum_spanning_tree(self):
        self.assert_cost(eg.maximum_spanning_tree(self.g2).edges, 5, 58)
        self.assert_cost(eg.maximum_spanning_tree(self.g4).edges, 3, -6)

    def test_integer_extremes_and_forest_attributes(self):
        for low, one, two in (
            (np.int64(-(2**63)), np.int64(1), np.int64(2)),
            (np.uint32(0), np.uint32(1), np.uint32(2)),
            (np.array(-(2**63), dtype=np.int64), 1, 2),
        ):
            graph = eg.Graph(name="triangle")
            graph.add_node("isolated", color="red")
            graph.add_weighted_edges_from(
                [(0, 1, low), (1, 2, one), (2, 0, two)],
                weight="cost",
                tag="original",
            )
            for algorithm in ("kruskal", "prim", "boruvka"):
                for build, expected in (
                    (eg.maximum_spanning_tree, [1, 2]),
                    (eg.minimum_spanning_tree, [int(low), 1]),
                ):
                    with self.subTest(
                        dtype=type(low), algorithm=algorithm, build=build
                    ):
                        with np.errstate(over="raise"):
                            tree = build(graph, weight="cost", algorithm=algorithm)
                        self.assertEqual(
                            sorted(int(d["cost"]) for _, _, d in tree.edges), expected
                        )
                        self.assertEqual(tree.name, "triangle")
                        self.assertEqual(list(tree), list(graph))
                        self.assertEqual(tree.nodes["isolated"], {"color": "red"})
                        self.assertEqual(tree["isolated"], {})
                        for u, v, d in tree.edges:
                            self.assertIs(d["cost"], graph[u][v]["cost"])
                            self.assertEqual(d, graph[u][v])
                            d["tag"] = "edited"
                            self.assertEqual(graph[u][v]["tag"], "original")
                        tree.graph["name"] = "edited"
                        tree.nodes["isolated"]["color"] = "blue"
                        self.assertEqual(graph.name, "triangle")
                        self.assertEqual(graph.nodes["isolated"]["color"], "red")

    def test_boruvka_forest_with_ties_and_isolates(self):
        graph = eg.Graph()
        graph.add_nodes_from(["isolated", 1, 2, "c", 4, 5])
        graph.add_weighted_edges_from(
            [(1, 2, 4), (1, "c", 0), ("c", 2, 4), (4, 5, -1), (2, 2, -5)],
            weight="cost",
        )
        for algorithm in ("boruvka", "borůvka", "kruskal", "prim"):
            with self.subTest(algorithm=algorithm):
                tree = eg.minimum_spanning_tree(
                    graph, weight="cost", algorithm=algorithm
                )
                self.assertEqual(set(tree.nodes), set(graph.nodes))
                self.assertEqual(len(tree.edges), 3)
                self.assertEqual(tree.size(weight="cost"), 3)
                tree = eg.maximum_spanning_tree(
                    graph, weight="cost", algorithm=algorithm
                )
                self.assertEqual(tree.size(weight="cost"), 7)
                edges = eg.minimum_spanning_edges(
                    self.nan_graph, algorithm=algorithm, ignore_nan=True, data=False
                )
                self.assertEqual([frozenset(e) for e in edges], [frozenset((1, 2))])
                with self.assertRaises(ValueError):
                    list(eg.minimum_spanning_edges(self.nan_graph, algorithm=algorithm))

    def test_nan_handling(self):
        with self.assertRaises(ValueError):
            list(eg.minimum_spanning_edges(self.nan_graph))
        edges = list(eg.minimum_spanning_edges(self.nan_graph, ignore_nan=True))
        self.assertEqual(len(edges), 1)

    def test_missing_weight_defaults_to_one(self):
        edges = list(eg.minimum_spanning_edges(self.no_weight_graph))
        self.assertEqual(len(edges), 2)

    def test_negative_weights(self):
        edges = list(eg.minimum_spanning_edges(self.negative_weight_graph))
        weights = [attr["weight"] for _, _, attr in edges]
        self.assertIn(-3, weights)
        self.assertEqual(len(edges), 3)

    def test_disconnected_graph(self):
        edges = list(eg.minimum_spanning_edges(self.disconnected_graph))
        self.assertEqual(len(edges), 2)

    def test_maximum_vs_minimum_edges(self):
        min_edges = list(eg.minimum_spanning_edges(self.G))
        max_edges = list(eg.maximum_spanning_edges(self.G))
        min_set = {(min(u, v), max(u, v)) for u, v, _ in min_edges}
        max_set = {(min(u, v), max(u, v)) for u, v, _ in max_edges}
        self.assertNotEqual(min_set, max_set)

    def test_invalid_algorithm_name(self):
        with self.assertRaises(ValueError):
            list(eg.minimum_spanning_edges(self.G, algorithm="invalid_algo"))


if __name__ == "__main__":
    unittest.main()
