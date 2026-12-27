import unittest

from importlib.util import find_spec

import numpy as np

import easygraph as eg

from easygraph.functions.graph_embedding.deepwalk import simulate_walks


class TestDeepWalks(unittest.TestCase):
    def test_directed_walks_with_an_isolate(self):
        graph = eg.DiGraph([(1, 2), (2, 3)])
        graph.add_node(0)
        walks = simulate_walks(graph, walk_length=5, num_walks=1, seed=0)
        self.assertCountEqual(walks, [[0], [1, 2, 3], [2, 3], [3]])


@unittest.skipUnless(find_spec("gensim"), "Word2Vec requires gensim")
class Test_Deepwalk(unittest.TestCase):
    def setUp(self):
        self.edges = [(1, 4), (2, 4)]
        self.test_graphs = []
        self.test_graphs.append(eg.classes.DiGraph(self.edges))

        self.graph = eg.Graph()
        self.graph.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)])

        self.empty_graph = eg.Graph()

        self.single_node_graph = eg.Graph()
        self.single_node_graph.add_node(0)

    def test_deepwalk(self):
        for i in self.test_graphs:
            emb, sim = eg.deepwalk(i)
            self.assertEqual(list(emb), list(i.nodes))
            self.assertEqual(list(sim), list(i.nodes))

    def test_deepwalk_output_structure(self):
        emb, sim = eg.deepwalk(
            self.graph,
            dimensions=16,
            walk_length=5,
            num_walks=3,
            window=2,
            min_count=1,
            batch_words=4,
            epochs=5,
        )
        self.assertIsInstance(emb, dict)
        self.assertIsInstance(sim, dict)
        for k, v in emb.items():
            self.assertEqual(len(v), 16)
            self.assertTrue(isinstance(v, np.ndarray))

    def test_deepwalk_similarity_keys_match_nodes(self):
        emb, sim = eg.deepwalk(
            self.graph,
            dimensions=8,
            walk_length=3,
            num_walks=2,
            window=2,
            min_count=1,
            batch_words=2,
            epochs=3,
        )
        self.assertEqual(set(emb.keys()), set(sim.keys()))
        self.assertEqual(set(emb.keys()), set(self.graph.nodes))

    def test_deepwalk_on_single_node(self):
        emb, sim = eg.deepwalk(
            self.single_node_graph,
            dimensions=4,
            walk_length=2,
            num_walks=1,
            window=1,
            min_count=1,
            batch_words=2,
            epochs=2,
        )
        self.assertEqual(len(emb), 1)
        self.assertEqual(list(emb.keys()), [0])
        self.assertEqual(len(emb[0]), 4)

    def test_deepwalk_on_empty_graph(self):
        with self.assertRaises(RuntimeError):
            eg.deepwalk(
                self.empty_graph,
                dimensions=4,
                walk_length=2,
                num_walks=1,
                window=1,
                min_count=1,
                batch_words=2,
                epochs=2,
            )

    def test_deepwalk_walk_length_zero(self):
        emb, sim = eg.deepwalk(
            self.graph,
            dimensions=4,
            walk_length=0,
            num_walks=2,
            window=1,
            min_count=1,
            batch_words=2,
            epochs=2,
        )
        self.assertEqual(len(emb), len(self.graph.nodes))


if __name__ == "__main__":
    unittest.main()
