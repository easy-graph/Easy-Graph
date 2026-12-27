"""Utilities for optional PyTorch sparse tensors."""

from typing import TYPE_CHECKING

from easygraph._optional import require_torch


if TYPE_CHECKING:
    import torch


__all__ = ["sparse_dropout"]


def _sorted_coo(torch, indices, values, size):
    """Build COO from an existing sorted, duplicate-free index tensor."""
    try:
        return torch.sparse_coo_tensor(indices, values, size, is_coalesced=True)
    except TypeError as exc:
        # PyTorch 2.0 has no is_coalesced keyword.
        if "is_coalesced" not in str(exc):
            raise
        return torch.sparse_coo_tensor(indices, values, size).coalesce()


def sparse_dropout(
    sp_mat: "torch.Tensor", p: float, fill_value: float = 0.0
) -> "torch.Tensor":
    """Replace each stored entry of a sparse COO tensor with probability p.

    The coalesced indices, tensor shape, dtype and device are preserved. For
    hybrid COO tensors the entire dense block at a coordinate shares a mask.
    Retained entries keep their original magnitude and gradient.
    """
    torch = require_torch("Sparse tensor dropout")

    if not 0 <= p <= 1:
        raise ValueError("dropout probability must be in [0, 1]")
    coo = sp_mat.coalesce()
    if p == 0:
        return coo
    values = coo.values()
    if p == 1:
        mask = torch.ones((), device=coo.device, dtype=torch.bool)
    else:
        mask = torch.rand(coo._nnz(), device=coo.device, dtype=torch.float32) < p
        if values.ndim > 1:
            mask = mask.view((coo._nnz(),) + (1,) * (values.ndim - 1))
    return _sorted_coo(
        torch, coo.indices().clone(), values.masked_fill(mask, fill_value), coo.size()
    )
