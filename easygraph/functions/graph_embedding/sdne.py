from argparse import ArgumentDefaultsHelpFormatter
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils import data


# Keep the historical module and root exports even though SDNE now batches rows.
DataLoader = data.DataLoader


def parse_args():
    parser = ArgumentParser(
        formatter_class=ArgumentDefaultsHelpFormatter, conflict_handler="resolve"
    )
    parser.add_argument(
        "--output", default="node.emb", help="Output representation file"
    )
    parser.add_argument(
        "--workers", default=8, type=int, help="Number of parallel processes."
    )
    parser.add_argument(
        "--weighted", action="store_true", default=False, help="Treat graph as weighted"
    )
    parser.add_argument(
        "--epochs", default=400, type=int, help="The training epochs of SDNE"
    )
    parser.add_argument(
        "--dropout",
        default=0.05,
        type=float,
        help="Dropout rate (1 - keep probability)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=5e-4,
        help="Weight for L2 loss on embedding matrix",
    )
    parser.add_argument("--lr", default=0.006, type=float, help="learning rate")
    parser.add_argument(
        "--alpha", default=1e-2, type=float, help="alhpa is a hyperparameter in SDNE"
    )
    parser.add_argument(
        "--beta", default=5.0, type=float, help="beta is a hyperparameter in SDNE"
    )
    parser.add_argument(
        "--nu1", default=1e-5, type=float, help="nu1 is a hyperparameter in SDNE"
    )
    parser.add_argument(
        "--nu2", default=1e-4, type=float, help="nu2 is a hyperparameter in SDNE"
    )
    parser.add_argument("--bs", default=100, type=int, help="batch size of SDNE")
    parser.add_argument("--nhid0", default=1000, type=int, help="The first dim")
    parser.add_argument("--nhid1", default=128, type=int, help="The second dim")
    parser.add_argument(
        "--step_size", default=10, type=int, help="The step size for lr"
    )
    parser.add_argument("--gamma", default=0.9, type=int, help="The gamma for lr")
    args = parser.parse_args()

    return args


class Dataload(data.Dataset):
    def __init__(self, Adj, Node):
        self.Adj = Adj
        self.Node = Node

    def __getitem__(self, index):
        return index

    def __len__(self):
        return self.Node


def _adjacency(graph):
    """Make the binary, symmetric SDNE input without changing graph attributes."""
    from numbers import Integral

    from scipy.sparse import csr_matrix

    nodes = tuple(graph.nodes)
    n = len(nodes)
    if not n:
        raise ValueError("SDNE needs at least one node")
    # Preserve the original row numbering for 0..n-1 and 1..n. Otherwise
    # map real vertices, including isolates, to rows in graph order.
    if all(isinstance(node, Integral) for node in nodes):
        first = min(nodes)
        if first in (0, 1) and max(nodes) == first + n - 1:
            nodes = tuple(sorted(nodes))
    ids = {node: i for i, node in enumerate(nodes)}
    endpoints = np.fromiter(
        (ids[node] for edge in graph.edges for node in edge[:2]), dtype=np.intp
    ).reshape(-1, 2)
    a = csr_matrix(
        (np.ones(len(endpoints), dtype=np.float32), (endpoints[:, 0], endpoints[:, 1])),
        shape=(n, n),
    )
    a.data.fill(1)
    return a.maximum(a.T), nodes


def get_adj(g):
    """Return the symmetric binary adjacency as a dense CPU tensor and its order."""
    matrix, nodes = _adjacency(g)
    return torch.from_numpy(matrix.toarray()), len(nodes)


class _Rows:
    """Densify only a training or inference batch for large inputs."""

    def __init__(self, matrix, weight):
        self.matrix = matrix
        self.options = dict(dtype=weight.dtype, device=weight.device)
        # Keep small inputs on the model device. Cap this optional copy so
        # a high-dimensional graph never needs a second full dense matrix.
        self.dense = None
        if matrix.shape[0] ** 2 * weight.element_size() <= 8 << 20:
            self.dense = torch.from_numpy(matrix.toarray()).to(**self.options)

    def __getitem__(self, ids):
        if self.dense is not None:
            if isinstance(ids, slice):
                return self.dense[ids]
            return self.dense.index_select(0, ids.to(self.dense.device))
        part = self.matrix[ids if isinstance(ids, slice) else ids.numpy()]
        if self.options["device"].type == "cpu":
            return torch.from_numpy(part.toarray()).to(**self.options)
        # The row and column index tensors are much smaller than a dense
        # host batch on sparse graphs. Duplicate arcs have been coalesced.
        result = torch.zeros(part.shape, **self.options)
        if part.nnz:
            row, col = part.nonzero()
            positions = torch.from_numpy(row.astype(np.int64) * part.shape[1] + col)
            result.view(-1).index_fill_(0, positions.to(result.device), 1)
        return result


class SDNE(nn.Module):
    """Learn SDNE node embeddings from a binary, undirected adjacency.

    Pass the number of vertices as ``node_size`` and the hidden layer sizes
    as ``nhid0`` and ``nhid1``. The latter is also the embedding dimension.
    Edge orientation, multiplicity and weights do not affect this model.
    Rows follow ``model.node_order`` after fitting. Contiguous integer IDs
    starting at 0 or 1 are sorted. Other IDs follow graph iteration order.

    >>> import easygraph as eg
    >>> graph = eg.Graph([(0, 1), (1, 2)])
    >>> model = eg.SDNE(graph, len(graph), 16, 8)
    >>> values = model.fit(epochs=1, bs=2, verbose=False)
    >>> values.shape
    (3, 8)

    The legacy call ``model.train(model, ...)`` also fits the model.
    Use ``model.train()`` or ``model.eval()`` for PyTorch mode selection.

    References
    ----------
    Wang, D., Cui, P. and Zhu, W. (2016). Structural Deep Network Embedding.
    Proceedings of KDD, 1225–1234.
    """

    def __init__(
        self, graph, node_size, nhid0, nhid1, dropout=0.06, alpha=2e-2, beta=10.0
    ):
        super(SDNE, self).__init__()
        self.encode0 = nn.Linear(node_size, nhid0)
        self.encode1 = nn.Linear(nhid0, nhid1)
        self.decode0 = nn.Linear(nhid1, nhid0)
        self.decode1 = nn.Linear(nhid0, node_size)
        self.droput = dropout
        self.alpha = alpha
        self.beta = beta
        self.graph = graph

    def _encode(self, adj):
        hidden = F.leaky_relu(self.encode0(adj))
        return F.leaky_relu(self.encode1(hidden))

    def forward(self, adj_batch, adj_mat, b_mat):
        embedding = self._encode(adj_batch)
        t0 = F.leaky_relu(self.decode0(embedding))
        t0 = F.leaky_relu(self.decode1(t0))
        embedding_norm = torch.sum(embedding * embedding, dim=1, keepdim=True)
        L_1st = torch.sum(
            adj_mat
            * (
                embedding_norm
                - 2 * torch.mm(embedding, torch.transpose(embedding, dim0=0, dim1=1))
                + torch.transpose(embedding_norm, dim0=0, dim1=1)
            )
        )
        L_2nd = ((adj_batch - t0) * b_mat).square().sum()
        return L_1st, self.alpha * L_2nd, L_1st + self.alpha * L_2nd

    def train(self, model=True, *args, mode=None, **kwargs):
        """Support standard torch mode changes and the original training call."""
        if isinstance(model, SDNE):
            if mode is not None:
                raise TypeError("Use mode only for PyTorch training mode")
            return model.fit(*args, **kwargs)
        if args or kwargs:
            raise TypeError("Use model.fit(...) to learn embeddings")
        return super().train(model if mode is None else mode)

    def fit(
        self,
        epochs=100,
        lr=0.006,
        bs=100,
        step_size=10,
        gamma=0.9,
        nu1=1e-5,
        nu2=1e-4,
        device=None,
        output=None,
        *,
        verbose=True,
    ):
        """Fit on one device and return a NumPy array in node_order.

        The returned embeddings use both encoder activations. No file is
        written by default. Set ``output`` to a path to save them as text.

        Pass a PyTorch device such as "cuda:1" to move the model. By default
        the current parameter device is used. Even with sparse input, a graph
        with n nodes needs dense batches of size bs by n and dense encoder
        and decoder weights.
        """
        if isinstance(bs, bool) or not isinstance(bs, int) or bs <= 0:
            raise ValueError("bs must be a positive integer")
        matrix, nodes = _adjacency(self.graph)
        if self.encode0.in_features != len(nodes):
            raise ValueError("node_size must match the number of graph nodes")
        self.node_order = nodes
        if device is not None:
            self.to(device)
        super().train(True)
        rows = _Rows(matrix, self.encode0.weight)
        opt = optim.Adam(self.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.StepLR(
            opt, step_size=step_size, gamma=gamma
        )
        n = len(nodes)
        for epoch in range(1, epochs + 1):
            if verbose:
                losses = self.encode0.weight.new_zeros(4)
            for index in torch.randperm(n, device="cpu").split(bs):
                adj_batch = rows[index]
                adj_mat = adj_batch.index_select(1, index.to(adj_batch.device))
                b_mat = torch.where(adj_batch != 0, self.beta, 1.0)
                opt.zero_grad(set_to_none=True)
                first, second, total = self(adj_batch, adj_mat, b_mat)
                penalty = sum(
                    nu1 * param.abs().sum() + nu2 * param.square().sum()
                    for param in self.parameters()
                )
                loss = total + penalty
                loss.backward()
                opt.step()
                if verbose:
                    with torch.no_grad():
                        losses += torch.stack((loss, first, second, penalty))
            scheduler.step()
            if verbose:
                print("loss for epoch %d is:" % epoch)
                for name, value in zip(("sum", "L1", "L2", "reg"), losses.tolist()):
                    print("loss_%s is %f" % (name, value))

        with torch.no_grad():
            # Copy each encoded batch to the CPU before assembling the result.
            chunks = []
            for start in range(0, n, bs):
                part = self._encode(rows[start : start + bs])
                if part.dtype == torch.bfloat16:
                    part = part.float()
                chunks.append(part.cpu())
            vectors = torch.cat(chunks).numpy()
        if output is not None:
            np.savetxt(output, vectors)
        return vectors

    def savector(self, adj):
        """Return the legacy linear projection without either activation."""
        return self.encode1(self.encode0(adj))
