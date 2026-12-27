import random
import threading
import unittest

from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

import easygraph as eg

from easygraph.functions.graph_embedding.node2vec import simulate_walks


class TestNode2VecWalks(unittest.TestCase):
    def test_directed_walks_stop_at_sinks(self):
        graph = eg.DiGraph([("src", "mid"), ("mid", "sink")])
        for key in (None, "cost"):
            if key:
                graph["src"]["mid"][key] = graph["mid"]["sink"][key] = 1
                graph.add_edge("sink", "src", cost=0)
                graph.add_edge("src", "sink", cost=0)
            walks = simulate_walks(
                graph, walk_length=5, num_walks=1, p=2, q=0.5, weight_key=key, seed=0
            )
            self.assertCountEqual(
                walks, [["src", "mid", "sink"], ["mid", "sink"], ["sink"]]
            )


@unittest.skipUnless(find_spec("gensim"), "Word2Vec requires gensim")
class TestNode2Vec(unittest.TestCase):
    def test_weighted_walks_and_label_recovery_across_workers(self):
        from gensim.models import Word2Vec

        graph = eg.Graph()
        graph.graph["lock"] = threading.Lock()
        labels = ["alone", (1, 2), "7", 7]
        graph.add_nodes_from(labels)
        graph.add_edge((1, 2), "7", cost=1)
        graph.add_edge((1, 2), 7, cost=9)
        calls = []

        def train(walks, **params):
            model = Word2Vec(walks, **params)
            calls.append((walks, model.wv))
            return model

        params = dict(
            dimensions=8,
            walk_length=3,
            num_walks=501,
            p=9,
            q=1 / 9,
            weight_key="cost",
            seed=0,
            epochs=1,
        )
        with patch("gensim.models.Word2Vec", side_effect=train):
            vectors, similar = eg.node2vec(graph, **params)
            parallel, _ = eg.node2vec(graph, workers=2, **params)

        walks, wv = calls[0]
        self.assertEqual(walks, calls[1][0])
        self.assertEqual(len(walks), 501 * len(labels))
        self.assertEqual(walks.count(["0"]), 501)
        # At the center, the heavy edge has probability 9/10 on the first
        # step and 1/10 on a return from 7 after applying p and q.
        first = [w[1] == "3" for w in walks if w[0] == "1"]
        back = [w[2] == "3" for w in walks if w[0] == "3"]
        self.assertAlmostEqual(np.mean(first), 0.9, delta=0.05)
        self.assertAlmostEqual(np.mean(back), 0.1, delta=0.05)
        self.assertEqual(list(vectors), labels)
        self.assertEqual(list(similar), labels)
        for i, node in enumerate(labels):
            np.testing.assert_array_equal(vectors[node], wv[str(i)])
            np.testing.assert_array_equal(vectors[node], parallel[node])
            self.assertEqual({u for u, _ in similar[node]}, set(labels) - {node})
            for other, score in similar[node]:
                a, b = vectors[node], vectors[other]
                cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
                self.assertAlmostEqual(score, cosine, places=6)
        self.assertEqual(graph[(1, 2)][7], {"cost": 9})

    def test_native_labels_across_workers(self):
        from easygraph.classes._native_graphs import _cpp

        if not hasattr(_cpp, "Graph"):
            self.skipTest("requires native Graph")
        graph = eg.GraphC()
        graph.add_edge("7", (1, 2))
        graph.add_edge((1, 2), 7)
        labels = {"7", (1, 2), 7}
        params = dict(dimensions=8, walk_length=4, num_walks=5, seed=7, epochs=1)
        serial, _ = eg.node2vec(graph, **params)
        parallel, similar = eg.node2vec(graph, workers=2, **params)
        deep, deep_similar = eg.deepwalk(graph, **params)
        self.assertEqual(set(parallel), labels)
        self.assertEqual(set(deep), labels)
        for node in labels:
            np.testing.assert_array_equal(parallel[node], serial[node])
            self.assertEqual({u for u, _ in similar[node]}, labels - {node})
            self.assertEqual({u for u, _ in deep_similar[node]}, labels - {node})

    def test_skip_gram_defaults_and_explicit_options(self):
        from gensim.models import Word2Vec

        graph = eg.Graph([("a", "b")])
        graph.add_node("rare")
        options = dict(dimensions=8, walk_length=4, num_walks=1, seed=42, epochs=2)
        for algorithm in (eg.node2vec, eg.deepwalk):
            with patch("gensim.models.Word2Vec", wraps=Word2Vec) as train:
                state = random.getstate()
                vectors, _ = algorithm(graph, **options)
                self.assertEqual(random.getstate(), state)
                self.assertEqual(train.call_args.kwargs["sg"], 1)
                self.assertEqual(vectors["rare"].shape, (8,))
                walks = train.call_args.args[0]
                explicit = dict(sg=0, vector_size=5, min_count=2, window=3, sample=0)
                with self.assertWarnsRegex(UserWarning, "omitted 1 .*min_count"):
                    filtered, similar = algorithm(graph, **explicit, **options)
                expected = Word2Vec(walks, seed=42, epochs=2, workers=1, **explicit)
                self.assertEqual(list(filtered), ["a", "b"])
                self.assertEqual(list(similar), ["a", "b"])
                np.testing.assert_array_equal(filtered["a"], expected.wv["0"])

    def test_all_nodes_filtered(self):
        graph = eg.Graph([("a", "b")])
        for algorithm in (eg.node2vec, eg.deepwalk):
            with self.subTest(algorithm=algorithm.__name__):
                with self.assertWarnsRegex(UserWarning, "omitted 2 .*min_count"):
                    result = algorithm(graph, walk_length=1, num_walks=1, min_count=2)
                self.assertEqual(result, ({}, {}))

    def test_node2vec_on_empty_graph(self):
        with self.assertRaises(RuntimeError):
            eg.node2vec(eg.Graph(), walk_length=1, num_walks=1, min_count=2)
