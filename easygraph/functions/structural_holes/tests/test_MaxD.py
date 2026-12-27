import unittest

import easygraph as eg


class TestStructuralHolesMaxD(unittest.TestCase):
    def setUp(self):
        # Small undirected graph with a bridge between communities
        self.G = eg.Graph()
        self.G.add_edges_from(
            [
                (1, 2),
                (2, 3),  # Community A
                (4, 5),
                (5, 6),  # Community B
                (3, 4),  # Bridge edge
            ]
        )
        self.communities = [frozenset([1, 2, 3]), frozenset([4, 5, 6])]

    def test_candidate_trials_do_not_share_residual_flow(self):
        # After removing 1 only 0--4 connects the kernels. Removing any
        # other vertex still permits at least two edge-disjoint paths.
        graph = eg.Graph()
        graph.add_nodes_from(range(5))
        graph.add_edges_from([(0, 4), (1, 2), (1, 3), (2, 3), (2, 4)])
        selected = eg.get_structural_holes_MaxD(graph, 5, [{0, 1}, {3, 4}])
        self.assertEqual(selected[0], 1)
        self.assertCountEqual(selected, graph)
        self.assertEqual(graph.number_of_edges(), 5)

    def test_oversized_request_and_invalid_community(self):
        with self.assertWarnsRegex(UserWarning, "only 6"):
            selected = eg.get_structural_holes_MaxD(self.G, 99, self.communities)
        self.assertCountEqual(selected, self.G)
        for groups in ([], [{1}], [{1}, set()]):
            with self.assertWarnsRegex(UserWarning, "two nonempty"):
                self.assertEqual(eg.get_structural_holes_MaxD(self.G, 1, groups), [])
        with self.assertWarnsRegex(UserWarning, "not in the graph"):
            self.assertEqual(eg.get_structural_holes_MaxD(self.G, 1, [{1}, {99}]), [])
        self.assertEqual(eg.get_structural_holes_MaxD(self.G, 0, []), [])
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            eg.get_structural_holes_MaxD(self.G, -1, self.communities)

    def test_long_bridge_and_mixed_labels(self):
        graph = eg.Graph()
        graph.add_edges_from((v, v + 1) for v in range(1400))
        graph.add_edge(1400, ("exit", 1))
        graph.add_edge("A", 0)
        result = eg.get_structural_holes_MaxD(graph, 2, [{"A"}, {("exit", 1)}])
        self.assertEqual(len(set(result)), 2)
        self.assertTrue(set(result) <= set(graph))

    def test_skip_unknown_members_once(self):
        groups = [[1, 2, 99], [4, 5, 98]]
        expected = [[1, 2], [4, 5]]
        for fn in (
            lambda c: eg.get_structural_holes_MaxD(self.G, 3, c),
            lambda c: eg.get_structural_holes_HIS(self.G, c),
        ):
            with self.assertWarnsRegex(UserWarning, "not in the graph") as caught:
                actual = fn(iter(groups))
            self.assertEqual(len(caught.warnings), 1)
            self.assertEqual(actual, fn(expected))

    def test_basic_top1(self):
        result = eg.get_structural_holes_MaxD(self.G, k=1, C=self.communities)
        self.assertEqual(len(result), 1)
        self.assertIn(result[0], self.G.nodes)

    def test_top_k_greater_than_1(self):
        result = eg.get_structural_holes_MaxD(self.G, k=3, C=self.communities)
        self.assertEqual(len(result), 3)
        for node in result:
            self.assertIn(node, self.G.nodes)

    def test_unweighted_graph(self):
        result = eg.get_structural_holes_MaxD(self.G, k=2, C=self.communities)
        self.assertEqual(len(result), 2)

    def test_disconnected_communities(self):
        self.G.add_node(7)
        new_comms = [frozenset([1, 2]), frozenset([7])]
        result = eg.get_structural_holes_MaxD(self.G, k=1, C=new_comms)
        self.assertTrue(all(node in self.G.nodes for node in result))

    def test_single_node_communities(self):
        result = eg.get_structural_holes_MaxD(
            self.G, k=1, C=[frozenset([1]), frozenset([6])]
        )
        self.assertTrue(all(node in self.G.nodes for node in result))

    def test_disconnected_graph(self):
        G = eg.Graph()
        G.add_nodes_from([1, 2, 3, 4])
        G.add_edges_from([(1, 2), (3, 4)])
        comms = [frozenset([1, 2]), frozenset([3, 4])]
        result = eg.get_structural_holes_MaxD(G, k=2, C=comms)
        self.assertEqual(len(result), 2)

    def test_duplicate_nodes_in_communities(self):
        result = eg.get_structural_holes_MaxD(
            self.G, k=2, C=[frozenset([1, 2, 3]), frozenset([3, 4, 5])]
        )
        self.assertEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()
