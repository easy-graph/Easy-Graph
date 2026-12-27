from numbers import Integral as _Integral

import numpy as np
import torch
import torch.nn as nn

from scipy.special import expit as _expit
from sklearn import preprocessing
from tqdm import tqdm

import easygraph as eg

from easygraph.utils import alias_draw
from easygraph.utils import alias_setup


class LINE(nn.Module):
    """Graph embedding via LINE.
    Parameters
    ----------
    G : easygraph.Graph or easygraph.DiGraph
    dimension: int
    walk_length: int
        Positive integer. Each order samples
        ``walk_length * walk_num * len(G.nodes)`` positive edges.
    walk_num: int
        Positive integer used in the edge sampling budget.
    negative: int
        Number of negative samples per edge. Zero disables negative sampling.
    batch_size: int

    init_alpha: float
    order: int
    Returns
    -------
    embedding_vector : dict
        The embedding vector of each node
    Examples
    --------
    >>> model = LINE(
    ...          dimension=128,
    ...          walk_length=80,
    ...          walk_num=20,
    ...          negative=5,
    ...          batch_size=128,
    ...          init_alpha=0.025,
    ...          order=3  )
    >>> model.train()
    >>> emb = model(g, return_dict=True) # g: easygraph.Graph or easygraph.DiGraph

    References
    ----------

    .. [1] Tang, J., Qu, M., Wang, M., Zhang, M., Yan, J., & Mei, Q. (2015, May). Line: Large-scale information network embedding. In Proceedings of the 24th international conference on world wide web (pp. 1067-1077).

    https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/frp0228-Tang.pdf

    """

    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        parser.add_argument(
            "--walk-length",
            type=int,
            default=80,
            help="Length of walk per source. Default is 80.",
        )
        parser.add_argument(
            "--walk-num",
            type=int,
            default=20,
            help="Number of walks per source. Default is 20.",
        )
        parser.add_argument(
            "--negative",
            type=int,
            default=5,
            help="Number of negative node in sampling. Default is 5.",
        )
        parser.add_argument(
            "--batch-size",
            type=int,
            default=1000,
            help="Batch size in SGD training process. Default is 1000.",
        )
        parser.add_argument(
            "--alpha",
            type=float,
            default=0.025,
            help="Initial learning rate of SGD. Default is 0.025.",
        )
        parser.add_argument(
            "--order",
            type=int,
            default=3,
            help="Order of proximity in LINE. Default is 3 for 1+2.",
        )
        parser.add_argument("--hidden-size", type=int, default=128)

    @classmethod
    def build_model_from_args(cls, args):
        return cls(
            args.hidden_size,
            args.walk_length,
            args.walk_num,
            args.negative,
            args.batch_size,
            args.alpha,
            args.order,
        )

    def __init__(
        self,
        dimension=128,
        walk_length=80,
        walk_num=20,
        negative=5,
        batch_size=128,
        init_alpha=0.025,
        order=3,
    ):
        super(LINE, self).__init__()
        self.dimension = dimension
        self.walk_length = walk_length
        self.walk_num = walk_num
        self.negative = negative
        self.batch_size = batch_size
        self.init_alpha = init_alpha
        self.order = order

    def forward(self, g, return_dict=True):
        """Return embeddings by node, or as a matrix in self.node_order.

        Matrix rows use node IDs for a complete 0..n-1 integer range.
        Other labels follow g.nodes order. For order 3, the second-order
        embedding takes the extra column when the dimension is odd.
        """
        if self.order not in (1, 2, 3):
            raise ValueError("order must be 1, 2 or 3")
        if self.dimension < 1 or (self.order == 3 and self.dimension < 2):
            raise ValueError("LINE needs at least one dimension per order")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        for name, minimum in (("walk_length", 1), ("walk_num", 1), ("negative", 0)):
            value = getattr(self, name)
            if (
                not isinstance(value, _Integral)
                or isinstance(value, bool)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")

        self.G = g
        self.is_directed = g.is_directed()
        self.num_node = len(g.nodes)
        self.num_sampling_edge = (
            int(self.walk_length) * int(self.walk_num) * self.num_node
        )

        node2id = {node: vid for vid, node in enumerate(g.nodes)}
        self.edges = [[node2id[e[0]], node2id[e[1]]] for e in g.edges]
        self.num_edge = len(self.edges)
        if not self.num_edge:
            raise ValueError("LINE needs at least one edge")

        self.edges_table, self.edges_prob = alias_setup(
            np.full(self.num_edge, 1.0 / self.num_edge)
        )

        degree = g.degree(weight=None)
        self.node_prob = np.power([degree[u] for u in node2id], 0.75)
        self.node_prob /= np.sum(self.node_prob)
        self.node_table, self.node_prob = alias_setup(self.node_prob)

        orders = [(self.order, self.dimension)]
        if self.order == 3:
            half = self.dimension // 2
            orders = [(1, half), (2, self.dimension - half)]
        parts = []
        for order, dim in orders:
            self.emb_vertex = (np.random.random((self.num_node, dim)) - 0.5) / dim
            if order == 2:
                self.emb_context = self.emb_vertex.copy()
            self._train_line(order=order)
            parts.append(preprocessing.normalize(self.emb_vertex, "l2"))
        embeddings = np.hstack(parts) if self.order == 3 else parts[0]

        self.node_order = tuple(node2id)
        if return_dict:
            return dict(zip(self.node_order, embeddings))
        if all(isinstance(u, _Integral) and 0 <= u < self.num_node for u in node2id):
            self.node_order = tuple(range(self.num_node))
            return embeddings[[node2id[u] for u in self.node_order]]
        return embeddings

    def _update(self, vec_u, vec_v, vec_error, label):
        f = _expit(np.sum(vec_u * vec_v, axis=1))
        g = (self.alpha * (label - f)).reshape((len(label), 1))
        vec_error += g * vec_v
        return g * vec_u

    def _train_line(self, order):
        num_targets = 1 + int(self.negative)
        targets = self.emb_vertex if order == 1 else self.emb_context
        edge_table, edge_prob = self.edges_table, self.edges_prob
        node_table, node_prob = self.node_table, self.node_prob
        starts = range(0, self.num_sampling_edge, self.batch_size)
        for b, start in enumerate(tqdm(starts)):
            batch_size = min(self.batch_size, self.num_sampling_edge - start)
            if b % 100 == 0:
                decay = max(1 - start / self.num_sampling_edge, 0.0001)
            samples = np.empty((num_targets, batch_size), dtype=np.intp)
            u = np.empty(batch_size, dtype=np.intp)
            v = samples[0]
            for i in range(batch_size):
                edge_id = alias_draw(edge_table, edge_prob)
                u[i], v[i] = self.edges[edge_id]
                if not self.is_directed and np.random.rand() > 0.5:
                    v[i], u[i] = self.edges[edge_id]
            for target in samples[1:]:
                for i in range(batch_size):
                    target[i] = alias_draw(node_table, node_prob)

            # Count both ends of every pair, including both hits of a self-loop.
            # Cap the base rate before decay so positives and negatives keep
            # their relative weights and the learning rate still tapers off.
            alpha = self.init_alpha
            max_hits = 2 * samples.size if order == 1 else samples.size
            if max_hits * alpha > 1:
                # Second-order training uses separate source and context rows.
                rows = u if order == 1 else u + self.num_node
                sources = np.broadcast_to(rows, samples.shape)
                _, hits = np.unique((sources, samples), return_counts=True)
                alpha = min(alpha, 1.0 / int(hits.max()))
            self.alpha = alpha * decay

            vec_u = self.emb_vertex[u]
            vec_error = np.zeros_like(vec_u)
            for j, target in enumerate(samples):
                label = np.ones(batch_size) if j == 0 else np.zeros(batch_size)
                delta = self._update(vec_u, targets[target], vec_error, label)
                # Repeated indices must contribute once for every sampled edge.
                np.add.at(targets, target, delta)
            np.add.at(self.emb_vertex, u, vec_error)


if __name__ == "__main__":
    dataset = eg.CiteseerGraphDataset(
        force_reload=True
    )  # Download CiteseerGraphDataset contained in EasyGraph
    num_classes = dataset.num_classes
    g = dataset[0]
    labels = g.ndata["label"]
    edge_list = []
    for i in g.edges:
        edge_list.append((i[0], i[1]))
    g1 = eg.Graph()
    g1.add_edges_from(edge_list)
    # print(g.edges)
    # print(g.__dir__())

    model = LINE(
        dimension=128,
        walk_length=80,
        walk_num=20,
        negative=5,
        batch_size=128,
        init_alpha=0.025,
        order=3,
    )
    print(model)

    model.train()
    out = model(g1, return_dict=True)

    keylist = sorted(out)
    tmp = torch.cat(
        (
            torch.unsqueeze(torch.tensor(out[keylist[0]]), -2),
            torch.unsqueeze(torch.tensor(out[keylist[1]]), -2),
        ),
        0,
    )

    for i in range(2, len(keylist)):
        tmp = torch.cat((tmp, torch.unsqueeze(torch.tensor(out[keylist[i]]), -2)), 0)
    torch.save(tmp, "line.emb")
    print(tmp, tmp.shape)

    line_emb = []
    for i in range(0, len(tmp)):
        line_emb.append(list(tmp[i]))
    line_emb = np.array(line_emb)

# tsne = TSNE(n_components=2)
# z = tsne.fit_transform(line_emb)
# z_data = np.vstack((z.T, labels)).T
# df_tsne = pd.DataFrame(z_data, columns=['Dim1', 'Dim2', 'class'])
# df_tsne['class'] = df_tsne['class'].astype(int)
# df_tsne.head()
#
# plt.figure(figsize=(8, 8))
# sns.scatterplot(data=df_tsne, hue='class', x='Dim1', y='Dim2', palette=['green','orange','brown','red', 'blue','black'])
# plt.savefig('torch_line_citeseer.pdf', bbox_inches='tight')
# plt.show()
#
#
