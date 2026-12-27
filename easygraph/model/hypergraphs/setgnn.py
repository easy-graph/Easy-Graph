import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn import Linear

from easygraph.nn.convs.common import MLP
from easygraph.nn.convs.hypergraphs.halfnlh_conv import HalfNLHconv


__all__ = ["SetGNN"]


class SetGNN(nn.Module):
    r"""The SetGNN model proposed in `YOU ARE ALLSET: A MULTISET LEARNING FRAMEWORK FOR HYPERGRAPH NEURAL NETWORKS <https://openreview.net/pdf?id=hpBTIv2uy_E>`_ paper (ICLR 2022).

    Parameters:
        ``num_features`` (``int``): : The dimension of node features.
        ``num_classes`` (``int``): The Number of class of the classification task.
        ``Classifier_hidden`` (``int``): Decoder hidden units.
        ``Classifier_num_layers`` (``int``): Layers of decoder.
        ``MLP_hidden`` (``int``): Encoder hidden units.
        ``MLP_num_layers`` (``int``): Layers of encoder.
         ``dropout`` (``float``, optional): Dropout ratio. Defaults to 0.5.
        ``aggregate`` (``str``): The aggregation method. Defaults to ``add``
        ``normalization`` (``str``): The normalization method. Defaults to ``ln``
        ``deepset_input_norm`` (``bool``):  Defaults to True.
        ``heads`` (``int``):  Defaults to 1
        `PMA`` (``bool``):  Defaults to True
        `GPR`` (``bool``):  Defaults to False
        `LearnMask`` (``bool``):  Defaults to False
        ``norm`` (``Tensor``): Determines the shape of the learnable incidence mask.

    """

    def __init__(
        self,
        num_features,
        num_classes,
        Classifier_hidden=64,
        Classifier_num_layers=2,
        MLP_hidden=64,
        MLP_num_layers=2,
        All_num_layers=2,
        dropout=0.5,
        aggregate="mean",
        normalization="ln",
        deepset_input_norm=True,
        heads=1,
        PMA=True,
        GPR=False,
        LearnMask=False,
        norm=None,
        self_loop=True,
    ):
        super(SetGNN, self).__init__()
        """
        args should contain the following:
        V_in_dim, V_enc_hid_dim, V_dec_hid_dim, V_out_dim, V_enc_num_layers, V_dec_num_layers
        E_in_dim, E_enc_hid_dim, E_dec_hid_dim, E_out_dim, E_enc_num_layers, E_dec_num_layers
        All_num_layers,dropout
        !!! V_in_dim should be the dimension of node features
        !!! E_out_dim should be the number of classes (for classification)
        """

        #         Now set all dropout the same, but can be different
        self.All_num_layers = All_num_layers
        self.dropout = dropout
        self.aggr = aggregate
        self.NormLayer = normalization
        self.InputNorm = deepset_input_norm
        self.GPR = GPR
        self.LearnMask = LearnMask
        #         Now define V2EConvs[i], V2EConvs[i] for ith layers
        #         Currently we assume there's no hyperedge features, which means V_out_dim = E_in_dim
        #         If there's hyperedge features, concat with Vpart decoder output features [V_feat||E_feat]
        self.V2EConvs = nn.ModuleList()
        self.E2VConvs = nn.ModuleList()
        self.bnV2Es = nn.ModuleList()
        self.bnE2Vs = nn.ModuleList()
        self.edge_index = None
        self._topology = (None, None, None)
        self.self_loop = self_loop
        if self.LearnMask:
            self.Importance = nn.Parameter(torch.ones(norm.size()))

        if self.All_num_layers == 0:
            self.classifier = MLP(
                in_channels=num_features,
                hidden_channels=Classifier_hidden,
                out_channels=num_classes,
                num_layers=Classifier_num_layers,
                dropout=self.dropout,
                normalization=self.NormLayer,
                InputNorm=False,
            )
        else:
            self.V2EConvs.append(
                HalfNLHconv(
                    in_dim=num_features,
                    hid_dim=MLP_hidden,
                    out_dim=MLP_hidden,
                    num_layers=MLP_num_layers,
                    dropout=self.dropout,
                    normalization=self.NormLayer,
                    InputNorm=self.InputNorm,
                    heads=heads,
                    attention=PMA,
                )
            )
            self.bnV2Es.append(nn.BatchNorm1d(MLP_hidden))
            self.E2VConvs.append(
                HalfNLHconv(
                    in_dim=MLP_hidden,
                    hid_dim=MLP_hidden,
                    out_dim=MLP_hidden,
                    num_layers=MLP_num_layers,
                    dropout=self.dropout,
                    normalization=self.NormLayer,
                    InputNorm=self.InputNorm,
                    heads=heads,
                    attention=PMA,
                )
            )
            self.bnE2Vs.append(nn.BatchNorm1d(MLP_hidden))
            for _ in range(self.All_num_layers - 1):
                self.V2EConvs.append(
                    HalfNLHconv(
                        in_dim=MLP_hidden,
                        hid_dim=MLP_hidden,
                        out_dim=MLP_hidden,
                        num_layers=MLP_num_layers,
                        dropout=self.dropout,
                        normalization=self.NormLayer,
                        InputNorm=self.InputNorm,
                        heads=heads,
                        attention=PMA,
                    )
                )
                self.bnV2Es.append(nn.BatchNorm1d(MLP_hidden))
                self.E2VConvs.append(
                    HalfNLHconv(
                        in_dim=MLP_hidden,
                        hid_dim=MLP_hidden,
                        out_dim=MLP_hidden,
                        num_layers=MLP_num_layers,
                        dropout=self.dropout,
                        normalization=self.NormLayer,
                        InputNorm=self.InputNorm,
                        heads=heads,
                        attention=PMA,
                    )
                )
                self.bnE2Vs.append(nn.BatchNorm1d(MLP_hidden))

            if self.GPR:
                self.MLP = MLP(
                    in_channels=num_features,
                    hidden_channels=MLP_hidden,
                    out_channels=MLP_hidden,
                    num_layers=MLP_num_layers,
                    dropout=self.dropout,
                    normalization=self.NormLayer,
                    InputNorm=False,
                )
                self.GPRweights = Linear(self.All_num_layers + 1, 1, bias=False)
                self.classifier = MLP(
                    in_channels=MLP_hidden,
                    hidden_channels=Classifier_hidden,
                    out_channels=num_classes,
                    num_layers=Classifier_num_layers,
                    dropout=self.dropout,
                    normalization=self.NormLayer,
                    InputNorm=False,
                )
            else:
                self.classifier = MLP(
                    in_channels=MLP_hidden,
                    hidden_channels=Classifier_hidden,
                    out_channels=num_classes,
                    num_layers=Classifier_num_layers,
                    dropout=self.dropout,
                    normalization=self.NormLayer,
                    InputNorm=False,
                )

    def generate_edge_index(self, dataset, self_loop=False):
        vertices, edges = [], []
        singletons = set()
        for i, edge in enumerate(dataset["edge_list"]):
            vertices.extend(edge)
            edges.extend([i] * len(edge))
            if self_loop and len(edge) == 1:
                singletons.add(int(vertices[-1]))
        if self_loop:
            next_edge = len(dataset["edge_list"])
            for v in range(dataset["num_vertices"]):
                if v not in singletons:
                    vertices.append(v)
                    edges.append(next_edge)
                    next_edge += 1
        # Keep the original incidences in weight order, followed by new loops.
        return torch.tensor([vertices, edges], dtype=torch.long)

    def _incidence_weights(self, values):
        values = values.reshape(-1)
        total = self.edge_index.size(1)
        if values.numel() == total:
            return values
        if values.numel() != self._num_incidences:
            raise ValueError(
                f"Expected {self._num_incidences} incidence weights or {total} "
                f"including self-loops, got {values.numel()}"
            )
        return F.pad(values, (0, total - values.numel()), value=1)

    def reset_parameters(self):
        for layer in self.V2EConvs:
            layer.reset_parameters()
        for layer in self.E2VConvs:
            layer.reset_parameters()
        for layer in self.bnV2Es:
            layer.reset_parameters()
        for layer in self.bnE2Vs:
            layer.reset_parameters()
        self.classifier.reset_parameters()
        if self.GPR and self.All_num_layers:
            self.MLP.reset_parameters()
            self.GPRweights.reset_parameters()
        if self.LearnMask:
            nn.init.ones_(self.Importance)

    def forward(self, data):
        """Return node representations from ``features`` and ``edge_list``.

        Optional ``weight`` and learned masks follow the flattened incidence order.
        Added singleton edges follow in vertex order and default to unit weight.
        """
        x = data["features"]
        num_vertices = x.size(0)
        edges = data["edge_list"]
        previous, old_vertices, old_loop = self._topology
        if torch.is_tensor(edges):
            unchanged = (
                torch.is_tensor(previous)
                and previous.device == edges.device
                and torch.equal(previous, edges)
            )
        else:
            edges = tuple(
                tuple(e.tolist()) if torch.is_tensor(e) else tuple(e) for e in edges
            )
            unchanged = isinstance(previous, tuple) and previous == edges
        if (
            self.edge_index is None
            or not unchanged
            or old_vertices != num_vertices
            or old_loop != self.self_loop
        ):
            # Snapshot mutable memberships and only transfer a tensor on a miss.
            if torch.is_tensor(edges):
                edges = edges.detach().clone()
                members = edges.tolist()
            else:
                members = edges
            self.edge_index = self.generate_edge_index(
                {"edge_list": members, "num_vertices": num_vertices}, self.self_loop
            )
            self._num_incidences = sum(map(len, members))
            self._topology = (edges, num_vertices, self.self_loop)
        self.edge_index = self.edge_index.to(x.device)
        edge_index = self.edge_index
        added_loops = edge_index.size(1) - self._num_incidences
        size = (num_vertices, len(edges) + added_loops)

        if hasattr(data, "get"):
            weight = data.get("weight")
        elif hasattr(data, "content") and "weight" not in data.content:
            weight = None
        else:
            weight = data["weight"]
        norm = None
        if weight is not None:
            norm = self._incidence_weights(
                torch.as_tensor(weight, dtype=x.dtype, device=x.device)
            )
        if self.LearnMask:
            mask = self._incidence_weights(self.Importance)
            norm = mask if norm is None else mask * norm

        reversed_edge_index = edge_index.flip(0)
        if self.GPR and self.All_num_layers:
            xs = [F.relu(self.MLP(x))]
        else:
            x = F.dropout(x, p=0.2, training=self.training)  # Input dropout
        for v2e, e2v in zip(self.V2EConvs, self.E2VConvs):
            x = F.relu(v2e(x, edge_index, norm, self.aggr, size=size))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(e2v(x, reversed_edge_index, norm, self.aggr, size=size[::-1]))
            if self.GPR:
                xs.append(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        if self.GPR and self.All_num_layers:
            x = self.GPRweights(torch.stack(xs, dim=-1)).squeeze(-1)
        return self.classifier(x)
