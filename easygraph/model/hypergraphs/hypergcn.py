import torch
import torch.nn as nn

from easygraph.classes import Hypergraph
from easygraph.classes.hypergraph import _HyperGCNGraph
from easygraph.nn import HyperGCNConv


class HyperGCN(nn.Module):
    r"""The HyperGCN model proposed in `HyperGCN: A New Method of Training Graph Convolutional Networks on Hypergraphs <https://papers.nips.cc/paper/2019/file/1efa39bcaec6f3900149160693694536-Paper.pdf>`_ paper (NeurIPS 2019).

    Parameters:
        ``in_channels`` (``int``): :math:`C_{in}` is the number of input channels.
        ``hid_channels`` (``int``): :math:`C_{hid}` is the number of hidden channels.
        ``num_classes`` (``int``): The Number of class of the classification task.
        ``use_mediator`` (``str``): Whether to use mediator to transform the hyperedges to edges in the graph. Defaults to ``False``.
        ``fast`` (``bool``): If set to ``True``, the transformed graph structure will be computed once from the input hypergraph and vertex features, and cached for future use. Defaults to ``True``.
        ``drop_rate`` (``float``, optional): Dropout ratio. Defaults to 0.5.
    """

    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        num_classes: int,
        use_mediator: bool = False,
        use_bn: bool = False,
        fast: bool = True,
        drop_rate: float = 0.5,
    ) -> None:
        super().__init__()
        self.fast = fast
        self.cached_g = None
        self._cached_edges = None
        self._saved_projection = None
        self.with_mediator = use_mediator
        if fast:
            self._register_state_dict_hook(self._save_projection)
            self._register_load_state_dict_pre_hook(
                self._load_projection, with_module=True
            )
        self.layers = nn.ModuleList()
        self.layers.append(
            HyperGCNConv(
                in_channels,
                hid_channels,
                use_mediator,
                use_bn=use_bn,
                drop_rate=drop_rate,
            )
        )
        self.layers.append(
            HyperGCNConv(
                hid_channels, num_classes, use_mediator, use_bn=use_bn, is_last=True
            )
        )

    @staticmethod
    def _save_projection(model, state_dict, prefix, metadata):
        # Keep parameter entries tensor-only and omit derived matrices and device state.
        projection = model._saved_projection
        graph = model.cached_g
        if graph is not None:
            edges = [(u, v, d.get("weight", 1.0)) for u, v, d in graph.edges]
            projection = (len(graph), model.with_mediator, model._cached_edges, edges)
        if projection is not None:
            metadata["projection"] = projection

    @staticmethod
    def _load_projection(model, state_dict, prefix, metadata, *args):
        # Older checkpoints contain only the layer parameters.
        model._saved_projection = metadata.get("projection")
        model.cached_g = model._cached_edges = None

    def forward(self, X: torch.Tensor, hg: "eg.Hypergraph") -> torch.Tensor:
        r"""The forward function.

        Parameters:
            ``X`` (``torch.Tensor``): Input vertex feature matrix. Size :math:`(N, C_{in})`.
            ``hg`` (``eg.Hypergraph``): The hypergraph structure that contains :math:`N` vertices.
        """
        if self.fast:
            hyperedges = hg.e[0]
            # Match the reloaded hypergraph once, then use identity on the hot path.
            if self._saved_projection is not None:
                n, mediator, source, edges = self._saved_projection
                self._saved_projection = None
                if (n, mediator, source) == (hg.num_v, self.with_mediator, hyperedges):
                    self.cached_g = _HyperGCNGraph()
                    self.cached_g.add_nodes_from(range(n))
                    self.cached_g.add_weighted_edges_from(edges)
                    self._cached_edges = hyperedges
            # Hypergraph replaces its edge list on every topology change.
            if self.cached_g is None or self._cached_edges is not hyperedges:
                self.cached_g = Hypergraph.from_hypergraph_hypergcn(
                    hg, X, self.with_mediator
                )
                self._cached_edges = hyperedges
            for layer in self.layers:
                X = layer(X, hg, self.cached_g)
        else:
            for layer in self.layers:
                X = layer(X, hg)
        return X
