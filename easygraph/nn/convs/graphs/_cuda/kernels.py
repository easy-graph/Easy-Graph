"""FP32 scheduled CSR and optional fused hidden-layer activation."""

import torch


def local256_order(rowptr):
    """Stable degree order within each consecutive group of 256 output rows."""
    degree = rowptr[1:] - rowptr[:-1]
    n = degree.numel()
    if not n:
        return degree
    padding = (-n) % 256
    if padding:
        degree = torch.cat(
            (degree, degree.new_full((padding,), torch.iinfo(degree.dtype).max))
        )
    groups = degree.reshape(-1, 256)
    order = torch.argsort(groups, dim=1, stable=True)
    offsets = torch.arange(len(groups), device=rowptr.device).view(-1, 1) * 256
    return (order + offsets).flatten()[:n]


def check_kernel(result, lib):
    if result:
        raise RuntimeError(lib.epilogue_error(result).decode())


class ScheduledAggregation:
    """CSR produced by EasyGraph, scheduled in 256-row windows for GPU execution."""

    def __init__(self, adjacency, device, lib):

        rowptr, column, weight = adjacency.csr()
        if (
            weight is None
            or weight.dtype != torch.float32
            or rowptr.dtype != torch.int64
            or column.dtype != torch.int64
        ):
            raise TypeError(
                "Full-graph EasyGCN requires int64 CSR with FP32 edge weights."
            )
        self.rowptr = rowptr.to(device).contiguous()
        self.column = column.to(device).contiguous()
        self.weight = weight.to(device).contiguous()
        self.rows, self.cols = adjacency.sparse_sizes()
        self.lib = lib
        # Preserve the original row identity; only execution order changes.
        degree = rowptr[1:] - rowptr[:-1]
        order = local256_order(rowptr)
        is_hub = degree[order] >= 1024
        self.regular = order[~is_hub].to(device).contiguous()
        self.hubs = order[is_hub].to(device).contiguous()

    def matmul(self, x):
        if (
            x.ndim != 2
            or x.size(0) != self.cols
            or x.dtype != torch.float32
            or x.device != self.weight.device
        ):
            raise ValueError(
                "Aggregation expects a compatible FP32 matrix on the graph device."
            )
        width = x.size(1)
        if (
            max(x.numel(), self.rows * width, self.column.numel()) >= 2**31
            or (width + 63) // 64 > 65535
        ):
            raise ValueError(
                "Full-graph EasyGCN exceeds the indexing range of its GPU kernel."
            )
        x = x.contiguous()
        output = x.new_empty((self.rows, width))
        if x.numel() and self.rows:
            check_kernel(
                self.lib.aggregate(
                    self.rowptr.data_ptr(),
                    self.column.data_ptr(),
                    self.weight.data_ptr(),
                    x.data_ptr(),
                    output.data_ptr(),
                    self.regular.data_ptr(),
                    self.regular.numel(),
                    self.hubs.data_ptr(),
                    self.hubs.numel(),
                    width,
                    torch.cuda.current_stream(x.device).cuda_stream,
                ),
                self.lib,
            )
        return output


def activation_forward(x, bias, p, lib):
    x = x.contiguous()
    output = torch.empty_like(x)
    relu = torch.empty_like(x) if p else output
    mask = torch.empty_like(x, dtype=torch.bool) if p else None
    check_kernel(
        lib.epilogue_forward(
            x.data_ptr(),
            bias.data_ptr() if bias is not None else 0,
            output.data_ptr(),
            relu.data_ptr(),
            mask.data_ptr() if mask is not None else 0,
            x.numel(),
            x.shape[1],
            p,
            torch.cuda.current_stream(x.device).cuda_stream,
        ),
        lib,
    )
    return output, relu, mask


class FusedActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias, p, lib):
        output, relu, mask = activation_forward(x, bias, p, lib)
        ctx.lib, ctx.p = lib, p
        ctx.save_for_backward(relu, mask)
        return output

    @staticmethod
    def backward(ctx, grad):
        relu, mask = ctx.saved_tensors
        grad = grad.contiguous()
        dx = torch.empty_like(grad)
        check_kernel(
            ctx.lib.epilogue_backward(
                grad.data_ptr(),
                relu.data_ptr(),
                mask.data_ptr() if mask is not None else 0,
                dx.data_ptr(),
                grad.numel(),
                ctx.p,
                torch.cuda.current_stream(grad.device).cuda_stream,
            ),
            ctx.lib,
        )
        return dx, dx.sum(0) if ctx.needs_input_grad[1] else None, None, None
