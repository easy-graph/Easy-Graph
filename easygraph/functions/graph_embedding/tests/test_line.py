import pickle
import unittest

from unittest.mock import patch

import numpy as np

import easygraph as eg


try:
    from easygraph.functions.graph_embedding.line import LINE
except ModuleNotFoundError as error:
    if error.name not in ("torch", "sklearn"):
        raise
    LINE = None


@unittest.skipIf(LINE is None, "LINE requires PyTorch and scikit-learn")
class Test_LINE(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
        self.graph = eg.Graph()
        self.graph.add_edges_from(self.edges)

    def test_output_is_dict_with_correct_dim(self):
        model = eg.functions.graph_embedding.LINE(
            dimension=16, walk_length=10, walk_num=5, order=1
        )
        emb = model(self.graph, return_dict=True)
        self.assertIsInstance(emb, dict)
        for v in emb.values():
            self.assertEqual(len(v), 16)

    def test_output_as_matrix(self):
        model = eg.functions.graph_embedding.LINE(
            dimension=8, walk_length=5, walk_num=3, order=1
        )
        emb = model(self.graph, return_dict=False)
        self.assertEqual(emb.shape, (len(self.graph.nodes), 8))

    def test_output_with_order_2(self):
        model = eg.functions.graph_embedding.LINE(
            dimension=16, walk_length=10, walk_num=5, order=2
        )
        emb = model(self.graph)
        for vec in emb.values():
            self.assertEqual(len(vec), 16)

    def test_output_with_order_3_combination(self):
        for dim in (16, 7):
            model = eg.LINE(dimension=dim, walk_length=10, walk_num=5, order=3)
            for _ in range(2):
                emb = model(self.graph)
                self.assertEqual(model.dimension, dim)
                for vec in emb.values():
                    self.assertEqual(len(vec), dim)
                    np.testing.assert_allclose(
                        [np.linalg.norm(part) for part in np.split(vec, [dim // 2])],
                        [1, 1],
                    )

    def test_full_sampling_budget(self):
        for length, count, expected in ((5, 3, [75]), (10, 5, [128, 122])):
            model = eg.LINE(4, length, count, negative=1, batch_size=128, order=1)
            with patch.object(model, "_update", wraps=model._update) as update:
                model(self.graph)
            labels = [call.args[-1] for call in update.call_args_list]
            self.assertEqual([len(y) for y in labels if y.all()], expected)
            self.assertEqual([len(y) for y in labels if not y.any()], expected)

    def test_invalid_sampling_counts(self):
        for name, invalid in (("walk_length", 0), ("walk_num", 0), ("negative", -1)):
            for value in (invalid, 1.5, True):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        eg.LINE(**{name: value})(self.graph)

    def test_repeated_self_loop_with_negative_sampling(self):
        graph = eg.Graph()
        graph.add_nodes_from(range(200))
        graph.add_edge(0, 0)
        np.random.seed(0)
        with np.errstate(over="raise", invalid="raise"):
            emb = eg.LINE(dimension=1, order=1, negative=1)(graph)
        self.assertTrue(np.isfinite(list(emb.values())).all())

    def test_repeated_edge_gradients(self):
        class FixedStart(eg.LINE):
            def _train_line(self, order):
                self.emb_vertex[:] = np.eye(2)
                if order == 2:
                    self.emb_context[:] = np.eye(2)
                super()._train_line(order)

        # Two copies of 0 -> 1 have dot product zero and gradient alpha/2 each.
        graph = eg.DiGraph([(0, 1)])
        alpha = 0.125
        for order in (1, 2):
            model = FixedStart(
                2, 1, 1, negative=0, batch_size=2, init_alpha=alpha, order=order
            )
            model(graph)
            if order == 1:
                np.testing.assert_allclose(model.emb_vertex, [[1, alpha], [alpha, 1]])
            else:
                self.assertFalse(np.shares_memory(model.emb_vertex, model.emb_context))
                np.testing.assert_allclose(model.emb_vertex, [[1, alpha], [0, 1]])
                np.testing.assert_allclose(model.emb_context, [[1, 0], [alpha, 1]])

    def test_negative_sampling_and_graph_pickle(self):
        for graph in (eg.Graph(), eg.DiGraph(), eg.MultiGraph()):
            graph.add_nodes_from(["alone", "b", "c", "a"])
            graph.add_edge("a", "c", weight=12)
            graph.add_edge("b", "c")
            if graph.is_multigraph():
                graph.add_edge("a", "c", key="parallel")
            model = eg.LINE(4, 2, 1, order=2)
            model(graph)
            # Each alias bucket is chosen uniformly, then split at its threshold.
            direct = np.minimum(model.node_prob, 1)
            mass = direct + np.bincount(model.node_table, 1 - direct, minlength=4)
            degrees = [0, 1, 3, 2] if graph.is_multigraph() else [0, 1, 2, 1]
            expected = np.power(degrees, 0.75)
            np.testing.assert_allclose(mass / 4, expected / expected.sum())
            restored = pickle.loads(pickle.dumps(graph))
            self.assertEqual(restored.edges, graph.edges)
            self.assertEqual(list(restored.nodes), list(graph.nodes))

    def test_matrix_rows_match_dictionary(self):
        for labels in ((2, 0, 1), (3, 1, 2), (42, -5, 1000000), ("b", "z", "a")):
            graph = eg.Graph()
            graph.add_nodes_from(labels)
            graph.add_edge(labels[1], labels[2])
            np.random.seed(7)
            by_node = eg.LINE(5, 2, 1)(graph)
            np.random.seed(7)
            model = eg.LINE(5, 2, 1)
            matrix = model(graph, return_dict=False)
            order = (0, 1, 2) if labels == (2, 0, 1) else labels
            self.assertEqual(tuple(by_node), labels)
            self.assertEqual(model.node_order, order)
            np.testing.assert_array_equal(matrix, [by_node[u] for u in order])

    def test_directed_graph(self):
        g = eg.DiGraph()
        g.add_edges_from(self.edges)
        model = eg.functions.graph_embedding.LINE(
            dimension=8, walk_length=5, walk_num=3, order=1
        )
        emb = model(g)
        self.assertEqual(len(emb), len(g.nodes))

    def test_empty_graph_raises(self):
        g = eg.Graph()
        model = eg.functions.graph_embedding.LINE(
            dimension=8, walk_length=5, walk_num=3, order=1
        )
        with self.assertRaisesRegex(ValueError, "edge"):
            model(g)

    def test_embeddings_are_normalized(self):
        model = eg.functions.graph_embedding.LINE(
            dimension=16, walk_length=10, walk_num=5, order=1
        )
        emb = model(self.graph)
        for vec in emb.values():
            norm = np.linalg.norm(vec)
            self.assertTrue(np.isclose(norm, 1.0, atol=1e-5))

    def test_embedding_value_finiteness(self):
        model = eg.functions.graph_embedding.LINE(
            dimension=16, walk_length=10, walk_num=5, order=1
        )
        emb = model(self.graph)
        for vec in emb.values():
            self.assertTrue(np.all(np.isfinite(vec)))
