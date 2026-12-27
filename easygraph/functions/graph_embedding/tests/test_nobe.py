import unittest

from importlib import import_module
from unittest.mock import patch

import numpy as np

from scipy.sparse.linalg import eigs

import easygraph as eg
import easygraph.functions.graph_embedding as fn


nobe = import_module("easygraph.functions.graph_embedding.NOBE")


class Test_Nobe(unittest.TestCase):
    def setUp(self):
        self.edges = [(1, 4), (2, 4), (4, 1), (0, 4), (4, 3)]
        self.valid_graph = eg.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)])

    def test_nobe_output_shapes(self):
        for algorithm in (fn.NOBE, fn.NOBE_GA):
            for edges in (self.edges, self.edges[:-1]):
                for graph in (eg.Graph(edges), eg.DiGraph(edges)):
                    self.assertEqual(algorithm(graph, 1).shape, (len(graph), 1))
            path = eg.Graph([(0, 1), (1, 2), (2, 3)])
            for graph in (self.valid_graph, path, eg.Graph([(0, 1)])):
                for k in (0, 2):
                    emb = algorithm(graph, k)
                    self.assertIsInstance(emb, np.ndarray)
                    self.assertEqual(emb.shape, (len(graph), k))
                    self.assertTrue(np.isfinite(emb).all())

    def test_nobe_on_graph_with_isolated_nodes(self):
        graph = eg.Graph()
        graph.add_nodes_from(["alone", 3])
        np.testing.assert_array_equal(fn.NOBE(graph, 2), np.zeros((2, 2)))
        graph.add_edges_from([(0, 1), (1, 2)])
        emb = fn.NOBE(graph, K=2)
        self.assertEqual(emb.shape, (5, 2))
        np.testing.assert_array_equal(emb[:2], np.zeros((2, 2)))

    def test_cycle_spectra(self):
        for n, k in ((7, 2), (14, 5), (20, 9), (50, 2)):
            # The two directions around a ring give two independent zero modes.
            step = np.roll(np.eye(n), 1, axis=1)
            transition = np.kron(np.eye(2), step)
            laplacian = np.eye(2 * n) - (transition + transition.T) / 2
            cosine = np.cos(2 * np.pi * np.arange(n) / n)
            expected = np.sort(np.repeat(1 - cosine, 2))[1 : k + 1]
            vectors = nobe.eigs_nodes(transition, k)
            self.assertEqual(np.linalg.matrix_rank(vectors), k)
            np.testing.assert_allclose(
                laplacian @ vectors, vectors * expected, atol=1e-10
            )

            # The leading GA mode is constant. The next two span the first harmonic.
            graph = eg.Graph([(i, (i + 1) % n) for i in range(n)])
            result = fn.NOBE_GA(graph, 2)
            self.assertEqual(np.linalg.matrix_rank(result), 2)
            np.testing.assert_allclose(
                (step + step.T) @ result, 2 * cosine[1] * result, atol=1e-10
            )

    def test_nearly_full_spectra_skip_one_direction(self):
        step = np.roll(np.eye(4), 1, axis=1)
        vectors = nobe.eigs_nodes(step, 2)
        np.testing.assert_allclose((step + step.T) @ vectors, 0, atol=1e-10)

        # On a triangle the GA eigenvalues are 1, 1/4, 1/4, 0, -3/4, -3/4.
        graph = eg.Graph([(0, 1), (1, 2), (2, 0)])
        result = fn.NOBE_GA(graph, 4)
        np.testing.assert_allclose(result[:, :2].sum(axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(result[:, 2], result[0, 2], atol=1e-10)

    def test_ga_blocks_follow_edges_and_node_order(self):
        labels = ["start", 17, "2", (1, 2), -3, 0]
        cycle = np.roll(np.eye(6), 1, axis=1)
        triangles = np.kron(np.eye(2), np.ones((3, 3))) - np.eye(6)
        # A triangle with a leaf and an isolate, in insertion order.
        irregular = np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0],
                [0, 1, 0, 1, 0],
                [0, 1, 1, 0, 1],
                [0, 0, 0, 1, 0],
            ]
        )
        for adj, factors in (
            (cycle + cycle.T, [0.25] * 6),
            (triangles, [0.25] * 6),
            (irregular, [0, 0.25, 0.25, 1 / 6, 0]),
        ):
            graph = eg.Graph()
            graph.add_nodes_from(labels[: len(adj)])
            for i, j in zip(*np.triu(adj).nonzero()):
                graph.add_edge(labels[i], labels[j], weight=17)
            with patch("scipy.sparse.linalg.eigs", wraps=eigs) as solve:
                result = fn.NOBE_GA(graph, 2)
            self.assertTrue(np.isfinite(result).all())
            block = adj @ np.diag(factors)
            cross = np.eye(len(adj)) / 2
            expected = np.block([[block, cross], [cross, block]])
            np.testing.assert_allclose(solve.call_args.args[0].toarray(), expected)

    def test_non_backtracking_probabilities(self):
        triangle = [(0, 1), (1, 2), (2, 0)]
        for graph in (
            eg.Graph(triangle),
            eg.Graph(triangle + [(0, 3), (3, 2)]),
            nobe.graph_to_d_atleast2(eg.DiGraph(self.edges)),
        ):
            matrix, arcs = nobe.Transition(graph)
            np.testing.assert_allclose(matrix.sum(axis=1), 1)
            for row, (u, v) in zip(matrix, arcs):
                legal = np.array([v == x and u != y for x, y in arcs])
                np.testing.assert_allclose(row, legal / legal.sum())

    def test_ga_reciprocal_edges_count_once(self):
        graph = eg.DiGraph(self.edges)
        with patch("scipy.sparse.linalg.eigs", wraps=eigs) as solve:
            fn.NOBE_GA(graph, 1)
        # In node order [1, 4, 2, 0, 3], only the four-neighbor hub contributes.
        block = np.zeros((5, 5))
        block[[0, 2, 3, 4], 1] = 1 / 8
        np.testing.assert_allclose(solve.call_args.args[0][:5, :5].toarray(), block)

    def test_leaf_augmentation_uses_fresh_labels(self):
        for base in (0, 1):
            graph = eg.Graph()
            for u, v in [(0, 1), (1, 2), (2, 0), (2, 3)]:
                graph.add_edge(u + base, v + base, weight=3)
            augmented = nobe.graph_to_d_atleast2(graph)
            (added,) = set(augmented.nodes) - set(graph.nodes)
            self.assertEqual(set(augmented.neighbors(added)), {base + 2, base + 3})
            self.assertFalse(any(u == v for u, v, _ in augmented.edges))
            self.assertEqual(len(graph), 4)
            matrix, arcs = nobe.Transition(augmented)
            self.assertEqual(matrix.shape, (12, 12))
            self.assertEqual(len(arcs), 12)

    def test_aggregation_keeps_arc_indices_after_skipped_destination(self):
        vectors = np.arange(14)[:, None]
        with patch.object(nobe, "eigs_nodes", return_value=vectors):
            result = fn.NOBE(self.valid_graph, 1)
        np.testing.assert_array_equal(result[:, 0], [6, 5, 11, 28, 21])


if __name__ == "__main__":
    unittest.main()
