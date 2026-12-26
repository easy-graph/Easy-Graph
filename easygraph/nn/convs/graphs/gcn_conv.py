"""Full-graph GCN convolution with a fixed, normalized graph operator."""

import torch
from torch import nn


class HybridGCNConvFn(torch.autograd.Function):
    """Evaluate A(XW) or (AX)W at the smaller aggregation width."""

    @staticmethod
    def forward(ctx, x, weight, adj, adj_t, bias=None):
        ctx.adj_t = adj_t
        ctx.has_bias = bias is not None
        ctx.path = "A" if x.size(1) > weight.size(1) else "B"
        if ctx.path == "A":
            out = adj.matmul(x.matmul(weight))
            saved = x
        else:
            # The transpose multiply below implements the sparse gradient.
            # Detaching here prevents torch_sparse allocating a second CSC cache.
            saved = adj.matmul(x.detach())
            out = saved.matmul(weight)
        ctx.save_for_backward(
            saved if ctx.needs_input_grad[1] else None,
            weight if ctx.needs_input_grad[0] else None,
        )
        if bias is not None:
            out += bias
        return out

    @staticmethod
    def backward(ctx, grad_out):
        saved, weight = ctx.saved_tensors
        grad_x = grad_w = grad_b = None
        need_x, need_w = ctx.needs_input_grad[:2]
        if ctx.path == "A":
            if need_x or need_w:
                grad_xw = ctx.adj_t.matmul(grad_out)
            if need_w:
                grad_w = saved.t().matmul(grad_xw)
            if need_x:
                grad_x = grad_xw.matmul(weight.t())
        else:
            if need_w:
                grad_w = saved.t().matmul(grad_out)
            if need_x:
                grad_x = ctx.adj_t.matmul(grad_out.matmul(weight.t()))
        if ctx.has_bias and ctx.needs_input_grad[4]:
            grad_b = grad_out.sum(0)
        return grad_x, grad_w, None, None, grad_b


class GCNConv(nn.Module):
    """One GCN layer. Inputs follow the supplied adjacency's node order.

    A plain Graph without a prepared layout uses insertion order. After an
    explicit build_adj_gp call, align features with graph.cache["gp_perm"].
    GCN.fit handles this permutation automatically.
    """

    def __init__(self, in_feats, out_feats, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_feats, out_feats))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_feats))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, g):
        if "adj_gp" not in g.cache:
            g.build_adj_gp(nparts=1)
        adj, at = g.cache["adj_gp"], g.cache["adj_gp_t"]
        if hasattr(g, "build_adj_gp") and adj.device() != x.device:
            # A standalone layer may receive a CPU Graph and CUDA features.
            key = ("gcn_operators", str(x.device))
            pair = g.cache.get(key)
            if pair is None or pair[0] is not adj:
                pair = g.cache[key] = (adj, adj.to(x.device), at.to(x.device))
            adj, at = pair[1:]
        return HybridGCNConvFn.apply(x, self.weight, adj, at, self.bias)
