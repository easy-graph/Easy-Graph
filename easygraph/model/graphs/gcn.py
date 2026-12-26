"""Full-batch GCN for static EasyGraph graphs."""

from time import perf_counter

import torch
from easygraph.nn.convs.graphs import GCNConv
from easygraph.nn.convs.graphs._backend import prepare
from easygraph.nn.convs.graphs.gcn_conv import HybridGCNConvFn
from torch import nn
from torch.nn import functional as F


def _mask(mask, n, name):
    if (
        not torch.is_tensor(mask)
        or mask.dtype != torch.bool
        or mask.shape != (n,)
        or not mask.any()
    ):
        raise ValueError(name + " must be a nonempty boolean mask of length num_nodes")


class GCN(nn.Module):
    """Graph convolution with optional CPU and CUDA acceleration.

    fit and predict accept data in graph node insertion order. The low-level
    forward uses the order of the supplied graph or prepared view.
    Set allow_tf32=False for FP32-only sparse aggregation. With auto,
    unsupported native kernels fall back to CSR. See plan_ for the route.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers=2,
        dropout=0.5,
        bias=True,
        aggregation_backend=None,
        *,
        backend="auto",
        allow_tf32=True,
        lr=0.01,
        first_weight_l2=5e-4,
        device=None,
    ):
        super().__init__()
        if (
            num_layers < 1
            or not 0 <= dropout < 1
            or min(in_channels, hidden_channels, out_channels) < 1
        ):
            raise ValueError("Invalid layer count, channel width or dropout")
        self.dims = (
            [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        )
        self.convs = nn.ModuleList(
            GCNConv(i, j, bias=bias) for i, j in zip(self.dims, self.dims[1:])
        )
        self.dropout = float(dropout)
        self.aggregation_backend = aggregation_backend
        self.backend = backend
        self.allow_tf32 = allow_tf32
        self.lr = lr
        self.first_weight_l2 = first_weight_l2
        self._view = None
        self.plan_ = None
        if device is not None:
            self.to(device)

    def __getstate__(self):
        # Native code and stream handles belong to this process.
        state = super().__getstate__()
        state["_view"] = None
        return state

    def _apply(self, fn, *args, **kwargs):
        self._view = None
        self.plan_ = None
        return super()._apply(fn, *args, **kwargs)

    def forward(self, x, graph):
        if self.aggregation_backend is not None:
            graph = self.aggregation_backend.prepare(graph)
        fusion = getattr(graph, "fusion", None)
        p = self.dropout if self.training else 0.0
        for i, conv in enumerate(self.convs):
            if i == len(self.convs) - 1:
                return conv(x, graph)
            if fusion is not None and (conv.bias is not None or p):
                from easygraph.nn.convs.graphs._cuda.kernels import (
                    FusedActivation,
                    activation_forward,
                )

                x = HybridGCNConvFn.apply(
                    x, conv.weight, graph.cache["adj_gp"], graph.cache["adj_gp_t"], None
                )
                if torch.is_grad_enabled():
                    x = FusedActivation.apply(x, conv.bias, p, fusion)
                else:
                    x = activation_forward(x, conv.bias, p, fusion)[0]
            else:
                x = F.dropout(F.relu(conv(x, graph)), p=p, training=self.training)

    def prepare_graph(
        self, graph, *, epochs=200, eval_every=None, nparts=None, threads=None
    ):
        """Create a plan for fixed features. Use view.arrange and view.restore
        to translate between insertion order and the internal layout.
        """
        if self.convs[0].weight.dtype != torch.float32:
            raise TypeError("Native GCN training requires FP32 parameters")
        self._view = None
        self.plan_ = None
        device = self.convs[0].weight.device
        view = prepare(
            graph,
            device,
            self.dims,
            epochs,
            eval_every,
            nparts,
            self.backend if self.aggregation_backend is None else "torch",
            self.allow_tf32,
            threads,
        )
        view.source = graph.cache["adj_gp"]
        self._view = view
        self.plan_ = view.info
        return view

    def _optimizer(self):
        # Apply the same decay to the first-layer weight and optional bias.
        return torch.optim.Adam(
            [
                dict(
                    params=self.convs[0].parameters(), weight_decay=self.first_weight_l2
                ),
                dict(params=self.convs[1:].parameters(), weight_decay=0.0),
            ],
            lr=self.lr,
        )

    def fit(
        self,
        graph,
        features,
        labels,
        *,
        train_mask,
        val_mask=None,
        epochs=200,
        eval_every=None,
        nparts=None,
        threads=None,
        optimizer=None,
    ):
        """Train a full graph with masked cross-entropy.

        Validation runs on multiples of eval_every. If enabled, restore the
        minimum validation-loss checkpoint. None performs pure training.
        The reported interval includes requested validation passes.
        """
        start = perf_counter()
        n = len(graph.nodes)
        if (
            features.requires_grad
            or features.dtype != torch.float32
            or features.shape != (n, self.dims[0])
        ):
            raise ValueError(
                "Expected fixed FP32 features of shape [num_nodes, in_channels]"
            )
        if labels.dtype != torch.long or labels.shape not in ((n,), (n, 1)):
            raise ValueError("Expected integer class labels of shape [N] or [N,1]")
        _mask(train_mask, n, "train_mask")
        view = self.prepare_graph(
            graph, epochs=epochs, eval_every=eval_every, nparts=nparts, threads=threads
        )
        x = view.arrange(features)
        y = view.arrange(labels.reshape(-1))
        mask = view.arrange(train_mask)
        val = None
        if view.info["validation_count"]:
            _mask(val_mask, n, "val_mask")
            val = view.arrange(val_mask)
        opt = self._optimizer() if optimizer is None else optimizer
        if view.device.type == "cuda":
            torch.cuda.synchronize(view.device)
        begin = perf_counter()
        best = float("inf")
        state = None
        history = []
        selected = None
        self.train()
        for epoch in range(1, epochs + 1):
            opt.zero_grad(set_to_none=True)
            logits = self(x, view)
            loss = F.cross_entropy(logits[mask], y[mask])
            loss.backward()
            opt.step()
            del logits
            if eval_every is not None and epoch % eval_every == 0:
                self.eval()
                with torch.no_grad():
                    logits = self(x, view)[val]
                    vl = F.cross_entropy(logits, y[val]).item()
                    acc = (logits.argmax(1) == y[val]).float().mean().item()
                    del logits
                    history.append(dict(epoch=epoch, loss=vl, accuracy=acc))
                    if vl < best:
                        best, selected = vl, epoch
                        state = {
                            k: v.detach().clone() for k, v in self.state_dict().items()
                        }
                self.train()
        if view.device.type == "cuda":
            torch.cuda.synchronize(view.device)
        end = perf_counter()
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite final training loss")
        if state is not None:
            self.load_state_dict(state)
        return dict(
            plan=view.info,
            epochs=epochs,
            selected_epoch=selected,
            validation=history,
            last_train_loss=loss.item(),
            setup_seconds=begin - start,
            train_val_seconds=end - begin,
        )

    @torch.no_grad()
    def predict(self, graph, features):
        """Return logits in original node order, reusing the current plan."""
        view = self._view
        if view is None or graph.cache.get("adj_gp") is not view.source:
            view = self.prepare_graph(graph, epochs=1)
        previous = self.training
        try:
            self.eval()
            return view.restore(self(view.arrange(features), view))
        finally:
            self.train(previous)

    @torch.no_grad()
    def evaluate(self, graph, features, labels, mask):
        """Report masked loss and accuracy in the original graph order."""
        _mask(mask, len(graph.nodes), "mask")
        logits = self.predict(graph, features)
        mask = mask.to(logits.device)
        y = labels.to(logits.device).view(-1)[mask]
        z = logits[mask]
        return dict(
            loss=F.cross_entropy(z, y).item(),
            accuracy=(z.argmax(1) == y).float().mean().item(),
        )
