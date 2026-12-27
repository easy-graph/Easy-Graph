import unittest

import easygraph as eg


class Test(unittest.TestCase):
    def setUp(self):
        edges = [(1, 2), (2, 3), ("String", "Bool"), (2, 1), ((1, 2), (3, 4))]
        self.expected = [(u, v, 0, {}) for u, v in edges]
        self.g = eg.MultiDiGraph(edges)

    def test_add_edge(self):
        self.g.add_edge("from_Beijing", "to_California", key=3, attr=None)
        self.assertCountEqual(
            self.g.edges, self.expected + [("from_Beijing", "to_California", 3, {})]
        )

    def test_remove_edge(self):
        self.g.add_edge("from_Beijing", "to_California", key=3, attr=None)
        self.g.remove_edge("from_Beijing", "to_California")
        self.assertCountEqual(self.g.edges, self.expected)
        self.assertEqual(self.g.out_degree["from_Beijing"], 0)
        self.assertEqual(self.g.in_degree["to_California"], 0)

    def test_degree(self):
        self.g.add_node("isolated")
        expected = {1: 2, 2: 3, 3: 1, "String": 1, "Bool": 1, (1, 2): 1, (3, 4): 1}
        expected["isolated"] = 0
        self.assertEqual(self.g.degree(), expected)
        self.g.add_edge(2, 2, weight=4)
        self.assertEqual(self.g.in_degree[2], 5)
        self.assertEqual(self.g.out_degree[2], 6)
        self.assertEqual(self.g.degree[2], 11)

    def test_reverse(self):
        reverse = self.g.reverse(copy=True)
        self.assertCountEqual(
            reverse.edges, [(v, u, k, d) for u, v, k, d in self.expected]
        )
        self.assertCountEqual(self.g.edges, self.expected)

    def test_attributes(self):
        self.assertCountEqual(self.g.edges, self.expected)
        self.assertCountEqual(
            self.g.in_edges, [(u, v, k) for u, v, k, _ in self.expected]
        )


class TestMultiDiGraph(unittest.TestCase):
    def setUp(self):
        self.G = eg.MultiDiGraph()

    def test_add_edge_without_key(self):
        key1 = self.G.add_edge("A", "B", weight=1)
        key2 = self.G.add_edge("A", "B", weight=2)
        self.assertNotEqual(key1, key2)
        self.assertEqual(len(self.G._adj["A"]["B"]), 2)

    def test_add_edge_with_key(self):
        key = self.G.add_edge("A", "B", key="mykey", weight=3)
        self.assertEqual(key, "mykey")
        self.assertEqual(self.G._adj["A"]["B"]["mykey"]["weight"], 3)

    def test_edge_attributes_update(self):
        self.G.add_edge("X", "Y", key=1, color="red")
        self.G.add_edge("X", "Y", key=1, shape="circle")
        self.assertEqual(self.G._adj["X"]["Y"][1]["color"], "red")
        self.assertEqual(self.G._adj["X"]["Y"][1]["shape"], "circle")

    def test_remove_edge_by_key(self):
        self.G.add_edge("A", "B", key="k1")
        self.G.add_edge("A", "B", key="k2")
        self.G.remove_edge("A", "B", key="k1")
        self.assertIn("k2", self.G._adj["A"]["B"])
        self.assertNotIn("k1", self.G._adj["A"]["B"])

    def test_remove_edge_without_key(self):
        self.G.add_edge("A", "B", key="auto1")
        self.G.add_edge("A", "B", key="auto2")
        self.G.remove_edge("A", "B")
        # Only one of the keys should remain
        self.assertEqual(len(self.G._adj["A"]["B"]), 1)

    def test_remove_nonexistent_edge_raises(self):
        with self.assertRaises(eg.EasyGraphError):
            self.G.remove_edge("X", "Y", key="doesnotexist")

    def test_edges_property(self):
        self.G.add_edge("U", "V", key="k", weight=5)
        edges = self.G.edges
        self.assertIn(("U", "V", "k", {"weight": 5}), edges)

    def test_in_out_degree(self):
        self.G.add_edge("A", "B", weight=3)
        self.G.add_edge("C", "B", weight=2)
        incoming = self.G.in_degree
        outgoing = self.G.out_degree
        self.assertEqual(incoming["B"], 5)
        self.assertEqual(outgoing["A"], 3)

        self.G.add_edge("A", "B", weight=4)
        self.assertEqual(incoming["B"], 9)
        self.assertEqual(outgoing["A"], 7)
        self.assertEqual(self.G.in_degree(), {"A": 0, "B": 9, "C": 0})
        self.assertEqual(self.G.out_degree(), {"A": 7, "B": 0, "C": 2})
        self.assertEqual(self.G.in_degree(weight=None)["B"], 3)
        self.assertEqual(self.G.out_degree(weight=None)["A"], 2)

    def test_to_undirected(self):
        self.G.add_edge("A", "B", key="k", weight=10)
        UG = self.G.to_undirected()
        self.assertTrue(UG.has_edge("A", "B"))
        self.assertEqual(UG["A"]["B"]["k"]["weight"], 10)

    def test_reverse_graph(self):
        self.G.add_edge("A", "B", key="k", data=99)
        RG = self.G.reverse()
        self.assertTrue(RG.has_edge("B", "A"))
        self.assertEqual(RG["B"]["A"]["k"]["data"], 99)

    def test_is_multigraph_and_directed(self):
        self.assertTrue(self.G.is_multigraph())
        self.assertTrue(self.G.is_directed())


if __name__ == "__main__":
    unittest.main()
# test()
