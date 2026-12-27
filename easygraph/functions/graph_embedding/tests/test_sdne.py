import unittest

import numpy as np

import easygraph as eg

from easygraph._optional import HAS_TORCH


if HAS_TORCH:
    import torch


requires_torch = unittest.skipUnless(HAS_TORCH, "SDNE requires PyTorch")


def _dense_reference(model, rows):
    with torch.no_grad():
        rows = rows.to(model.encode0.weight)
        for layer in (model.encode0, model.encode1):
            values = layer(rows)
            rows = torch.where(values < 0, values * 0.01, values)
        return rows.cpu().numpy()


@requires_torch
def test_sdne_output_is_opt_in(tmp_path_factory, monkeypatch):
    tmp_path = tmp_path_factory.mktemp("sdne", numbered=False)
    monkeypatch.chdir(tmp_path)
    model = eg.SDNE(eg.Graph([(0, 1)]), 2, 4, 2)
    model.fit(epochs=1, verbose=False)
    assert not list(tmp_path.iterdir())

    existing = tmp_path / "out.emb"
    existing.write_bytes(b"keep me")
    model.train(model, epochs=1, verbose=False)
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"keep me"

    dest = tmp_path / "test.emb"
    embedding = model.train(model, epochs=1, output=dest, verbose=False)
    np.testing.assert_allclose(embedding, np.loadtxt(dest))
    assert existing.read_bytes() == b"keep me"


@requires_torch
class Test_Sdne(unittest.TestCase):
    def setUp(self):
        self.edges = [
            (1, 4),
            (2, 4),
            (4, 1),
            (0, 4),
            (4, 3),
        ]
        self.test_graphs = []
        self.test_graphs.append(eg.classes.DiGraph(self.edges))
        self.graph = eg.DiGraph()
        self.graph.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0)])
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def test_sdne(self):
        sdne = eg.SDNE(
            graph=self.test_graphs[0],
            node_size=len(self.test_graphs[0].nodes),
            nhid0=128,
            nhid1=64,
            dropout=0.025,
            alpha=2e-2,
            beta=10,
        )
        self.assertIs(sdne.eval(), sdne)
        self.assertFalse(sdne.training)
        self.assertTrue(sdne.train().training)
        self.assertFalse(sdne.train(mode=False).training)

    def test_sdne_model_instantiation(self):
        model = eg.SDNE(
            graph=self.graph,
            node_size=len(self.graph.nodes),
            nhid0=32,
            nhid1=16,
            dropout=0.05,
            alpha=0.01,
            beta=5.0,
        )
        self.assertIsInstance(model, eg.SDNE)

    def test_sdne_training_embedding_output(self):
        model = eg.SDNE(
            graph=self.graph,
            node_size=len(self.graph.nodes),
            nhid0=16,
            nhid1=8,
            dropout=0.05,
            alpha=0.01,
            beta=5.0,
        )
        embedding = model.train(
            model=model,
            epochs=5,
            lr=0.01,
            bs=2,
            step_size=2,
            gamma=0.9,
            nu1=1e-5,
            nu2=1e-4,
            device=self.device,
            output=None,
        )
        self.assertTrue(np.isfinite(embedding).all())
        self.assertEqual(model.encode0.weight.device, self.device)
        self.assertIsInstance(embedding, np.ndarray)
        self.assertEqual(embedding.shape, (len(self.graph.nodes), 8))

    def test_training_and_returned_embeddings_use_both_activations(self):
        graph = eg.Graph([(0, 1)])
        adj, _ = eg.get_adj(graph)
        model = eg.SDNE(graph, 2, 1, 1)
        with torch.no_grad():
            model.encode0.weight.copy_(torch.tensor([[2.0, 0.0]]))
            model.encode0.bias.fill_(-1)
            model.encode1.weight.fill_(1)
            model.encode1.bias.zero_()
            first, _, _ = model(adj, adj, torch.ones_like(adj))
            np.testing.assert_array_equal(model.savector(adj).numpy(), [[-1], [1]])

        # Each activation scales the negative value by 0.01. Both arcs
        # contribute the squared distance between the two encoded rows.
        np.testing.assert_allclose(first.item(), 2 * (1 + 0.0001) ** 2, rtol=1e-6)
        values = model.fit(epochs=1, lr=0, output=None, verbose=False)
        np.testing.assert_allclose(values, [[-0.0001], [1]])

    def test_get_adj_shape_and_symmetry(self):
        adj, node_count = eg.get_adj(self.graph)
        self.assertEqual(adj.shape[0], node_count)
        self.assertTrue(torch.equal(adj, adj.T))  # check symmetry for undirected

    def test_training_on_empty_graph(self):
        empty_graph = eg.Graph()
        model = eg.SDNE(
            graph=empty_graph,
            node_size=0,
            nhid0=8,
            nhid1=4,
            dropout=0.05,
            alpha=0.01,
            beta=5.0,
        )
        with self.assertRaises(ValueError):
            model.train(model=model, epochs=5, device=self.device)

    def test_sdne_ids_and_immutable_inputs(self):
        graph = eg.DiGraph()
        graph.add_nodes_from(["A", "C", "B", "alone"])
        graph.add_edge("A", "B", weight=11)
        graph.add_edge("C", "C")
        adj, count = eg.get_adj(graph)
        expected = torch.tensor(
            [[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]],
            dtype=torch.float32,
        )
        self.assertTrue(torch.equal(adj, expected))
        self.assertEqual(count, 4)
        model = eg.SDNE(graph, 4, 5, 3).double()
        result = model.fit(
            epochs=1, bs=3, device=self.device, output=None, verbose=False
        )
        self.assertEqual(model.node_order, ("A", "C", "B", "alone"))
        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(graph["A"]["B"]["weight"], 11)
        self.assertFalse(graph.has_edge("B", "A"))
        np.testing.assert_allclose(result, _dense_reference(model, adj), atol=1e-10)
        graph.add_node("new")
        with self.assertRaisesRegex(ValueError, "node_size"):
            model.fit(epochs=1, output=None)

    def test_sparse_batches_match_dense_with_isolates(self):
        # Large labels are identifiers. Indexing into a matrix by label could
        # allocate many gigabytes for an otherwise tiny graph.
        graph = eg.Graph()
        graph.add_nodes_from(range(1600))
        graph.add_edge(0, 10**8)
        graph.add_edge(1, 21)
        graph.add_edge(1033, 0)
        model = eg.SDNE(graph, len(graph), 4, 3)
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda:" + str(torch.cuda.device_count() - 1))
        for device in devices:
            with self.subTest(device=device):
                observed = []
                hook = model.register_forward_pre_hook(
                    lambda module, inputs: observed.append(
                        (tuple(inputs[0].shape), inputs[0].device)
                    )
                )
                try:
                    result = model.fit(
                        epochs=1, bs=297, device=device, output=None, verbose=False
                    )
                finally:
                    hook.remove()
                self.assertEqual(len(observed), 6)
                self.assertTrue(
                    all(
                        shape[0] <= 297
                        and shape[1] == 1601
                        and d == torch.device(device)
                        for shape, d in observed
                    )
                )
                self.assertTrue(np.all(np.isfinite(result)))
                self.assertEqual(model.node_order[-1], 10**8)
                # Recreate the encoded rows without allocating 1601 by
                # 1601 entries, including the two directions of each edge.
                dense = torch.zeros((6, 1601))
                dense[0, 1033] = dense[0, 1600] = dense[1, 21] = 1
                dense[2, 1] = dense[3, 0] = dense[4, 0] = 1
                expected = _dense_reference(model, dense)
                np.testing.assert_allclose(
                    result[[0, 1, 21, 1033, 1600, 14]], expected, rtol=1e-5, atol=1e-6
                )

    def test_numeric_order_and_edgeless_graph(self):
        graph = eg.Graph()
        graph.add_nodes_from([3, 1, 2])
        model = eg.SDNE(graph, 3, 4, 3)
        values = model.fit(epochs=1, output=None, verbose=False)
        self.assertEqual(model.node_order, (1, 2, 3))
        self.assertEqual(values.shape, (3, 3))
        self.assertTrue(np.isfinite(values).all())
