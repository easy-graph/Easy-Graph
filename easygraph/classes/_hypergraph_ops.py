"""Sparse tensor operations shared by the whole hypergraph and individual groups."""

import numpy as np
import torch

from easygraph.classes import _hypergraph_views as views
from easygraph.utils.sparse import _sorted_coo
from easygraph.utils.sparse import sparse_dropout


def resolve_device(device):
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        # A later change to the current CUDA device must not split views.
        return torch.device("cuda", torch.cuda.current_device())
    return target


def _weights(graph, group):
    groups = graph.group_names if group is None else (group,)
    return (
        item.get("w_e", 1.0) for g in groups for item in graph._raw_groups[g].values()
    )


def real_dtype(dtype):
    """Compute real graph factors at the working precision, at least float32."""
    return (
        torch.float64 if dtype in (torch.float64, torch.complex128) else torch.float32
    )


def vector(graph, group, name, dtype=None):
    """Keep the diagonal entries alone until a matrix is explicitly requested."""
    cache = views.group_cache(graph, group)
    dtype = dtype or torch.get_default_dtype()
    key = (name, dtype)
    if key not in cache:
        if name == "W_e":
            data = list(_weights(graph, group))
        elif name in ("D_v", "D_e"):
            data = views.degrees(graph, group, name == "D_v")
        else:
            degree = vector(graph, group, name[:3], dtype)
            power = -0.5 if name.endswith("_neg_1_2") else -1
            cache[key] = degree.clamp_min(1).pow(power).masked_fill(degree == 0, 0)
            return cache[key]
        cache[key] = torch.as_tensor(data, dtype=dtype, device=graph.device)
    return cache[key]


def diagonal(graph, group, name):
    cache = views.group_cache(graph, group)
    if name not in cache:
        data = vector(graph, group, name)
        n = data.numel()
        index = torch.arange(n, device=graph.device)
        if group is None and name not in ("D_v", "W_e"):
            # Retain the public CSR layouts used by existing callers.
            cache[name] = torch.sparse_csr_tensor(
                torch.arange(n + 1, device=graph.device), index, data, (n, n)
            )
        else:
            cache[name] = _sorted_coo(torch, index.repeat(2, 1), data, (n, n))
    return cache[name]


def _incidence(graph, group, transpose):
    if group is None:
        return graph.H_T if transpose else graph.H
    return graph.H_T_of_group(group) if transpose else graph.H_of_group(group)


def _normalization(graph, group, dtype):
    cache = views.group_cache(graph, group)
    key = ("hgnn_edge_scale", dtype)
    if key not in cache:
        cache[key] = vector(graph, group, "W_e", dtype) * vector(
            graph, group, "D_e_neg_1", dtype
        )
    return vector(graph, group, "D_v_neg_1_2", dtype), cache[key]


def _identity_minus(operator):
    n = operator.size(0)
    ids = torch.arange(n, device=operator.device)
    return torch.sparse_coo_tensor(
        torch.cat((ids.repeat(2, 1), operator.indices()), 1),
        torch.cat((operator.values().new_ones(n), -operator.values())),
        (n, n),
    ).coalesce()


def laplacian(graph, group, name, dtype=None):
    """Only explicit Laplacians and operator dropout require a square product."""
    cache = views.group_cache(graph, group)
    dtype = dtype or torch.get_default_dtype()
    key = name if dtype == torch.get_default_dtype() else (name, dtype)
    if key in cache and cache[key].dtype == dtype:
        return cache[key]
    if name == "L_sym":
        result = _identity_minus(
            laplacian(graph, group, "L_HGNN", dtype).to_sparse_coo().coalesce()
        )
    else:
        h = _incidence(graph, group, False)
        v, e = h.indices()
        scale, weight = _normalization(graph, group, dtype)
        left = vector(graph, group, "D_v_neg_1", dtype) if name == "L_rw" else scale
        # Dv H We De is a row and column scaling of H with identical support.
        # H is binary. Scaling the values avoids four sparse matrix products.
        scaled = _sorted_coo(torch, h.indices(), left[v] * weight[e], h.shape)
        if h._nnz():
            ht = _incidence(graph, group, True).to(dtype)
            result = torch.sparse.mm(scaled, ht).coalesce()
        else:
            result = _sorted_coo(
                torch, h.indices(), h.values().to(dtype), (graph.num_v, graph.num_v)
            )
        if name == "L_rw":
            result = _identity_minus(result)
        else:
            result = _sorted_coo(
                torch,
                result.indices(),
                result.values() * scale[result.indices()[1]],
                result.shape,
            )
            if group is None:
                result = result.to_sparse_csr()
    cache[key] = result
    return result


def _cuda_smoothing(graph, group, x):
    """Prepare the two scaled incidence factors once per group and dtype.

    Plan construction only needs the original host incidence. CSR avoids
    repeated COO sorting and diagonal products on the device. The optional
    small product has both an absolute and a linear bound before allocation.
    """
    cache = views.group_cache(graph, group)
    first = cache.get("hgnn_gather")
    second = cache.get("hgnn_scatter")
    if first is None or first.dtype != x.dtype:
        dtype = np.float64 if x.dtype == torch.float64 else np.float32
        h = views.matrix(graph, group)
        if not h.nnz:
            return x * 0
        left = h.astype(dtype)
        counts = np.diff(left.indptr)
        left.data[:] = np.repeat(np.maximum(counts, 1).astype(dtype) ** (-0.5), counts)
        right = left.T.tocsr()
        sizes = np.diff(right.indptr)
        weights = np.fromiter(_weights(graph, group), dtype=dtype, count=h.shape[1])
        right.data *= np.repeat(weights / np.maximum(sizes, 1).astype(dtype), sizes)

        def upload(m):
            return torch.sparse_csr_tensor(
                torch.from_numpy(m.indptr),
                torch.from_numpy(m.indices),
                torch.from_numpy(m.data),
                size=m.shape,
            ).to(x.device)

        # One launch is cheaper than two for a small projection.
        # Restrict the test itself to small inputs to avoid integer overflow.
        if h.nnz <= 65536 and np.dot(sizes.astype(np.int64), sizes) <= min(
            65536, 8 * h.nnz
        ):
            product = (left @ right).tocsr()
            product.sort_indices()
            first, second = upload(product), None
        else:
            first, second = upload(right), upload(left)
        cache["hgnn_gather"] = first
        cache["hgnn_scatter"] = second
    hidden = first.mm(x)
    return hidden if second is None else second.mm(hidden)


def smoothing(graph, group, x, drop_rate):
    """Apply Dv^(-1/2) H We De^(-1) H.T Dv^(-1/2) without expanding H H.T."""
    x = x.to(graph.device)
    if drop_rate or x.layout != torch.strided:
        op = laplacian(graph, group, "L_HGNN", real_dtype(x.dtype)).to_sparse_coo()
        return torch.sparse.mm(sparse_dropout(op, drop_rate).to(x.dtype), x)
    if x.ndim != 2 or x.shape[0] != graph.num_v:
        raise ValueError("Expected one row of features per vertex")
    if x.is_cuda and x.dtype in (torch.float32, torch.float64):
        return _cuda_smoothing(graph, group, x)
    h = _incidence(graph, group, False)
    ht = _incidence(graph, group, True)
    scale, weight = _normalization(graph, group, real_dtype(x.dtype))
    scale = scale.to(x.dtype).view(-1, 1)
    tmp = torch.sparse.mm(ht.to(x.dtype), x * scale)
    return torch.sparse.mm(h.to(x.dtype), tmp * weight.to(x.dtype).view(-1, 1)) * scale


def hwnn_inputs(graph, x, w_d, w, par=None):
    """Keep integer features from truncating trainable filter coefficients."""
    if x.ndim != 2 or x.shape[0] != graph.num_v:
        raise ValueError("Expected one row of features per vertex")
    dtype = x.dtype
    if not (x.is_floating_point() or x.is_complex()):
        dtype = torch.promote_types(torch.get_default_dtype(), w.dtype)
        dtype = torch.promote_types(dtype, w_d.dtype)
        if par is not None:
            dtype = torch.promote_types(dtype, par.dtype)
    x = x.to(device=graph.device, dtype=dtype)
    return x, w_d.to(x).reshape(graph.num_v, 1), w.to(x)


def aggregate(graph, group, x, aggr, weights, drop_rate, *, to_edges):
    """Per-destination reduction. Zero total weight gives a zero mean."""
    if aggr not in ("mean", "sum", "softmax_then_sum"):
        raise ValueError(f"Unknown aggregation method {aggr}")
    x = x.to(graph.device)
    mat = _incidence(graph, group, to_edges)
    if weights is not None:
        if weights.numel() != mat._nnz():
            raise ValueError("Expected one weight per vertex-hyperedge connection")
        mat = _sorted_coo(torch, mat.indices(), weights.reshape(-1).to(x), mat.shape)
    else:
        mat = mat.to(x.dtype)
    if aggr == "softmax_then_sum":
        if drop_rate:
            if not 0 <= drop_rate <= 1:
                raise ValueError("dropout probability must be in [0, 1]")
            # A stored zero is a valid logit. Remove dropped coordinates.
            if drop_rate == 1:
                keep = slice(0, 0)
            else:
                sample = torch.rand(mat._nnz(), device=mat.device, dtype=torch.float32)
                keep = (sample >= drop_rate).nonzero(as_tuple=True)[0]
            mat = _sorted_coo(
                torch, mat.indices()[:, keep], mat.values()[keep], mat.shape
            )
        if mat._nnz():
            mat = torch.sparse.softmax(mat, dim=1)
    elif drop_rate:
        mat = sparse_dropout(mat, drop_rate)
    result = torch.sparse.mm(mat, x)
    if aggr != "mean":
        return result
    if weights is None and not drop_rate:
        name = "D_e_neg_1" if to_edges else "D_v_neg_1"
        inv = vector(graph, group, name, real_dtype(x.dtype))
        return result * inv.to(x.dtype).view(-1, 1)
    total = torch.sparse.sum(mat, dim=1).to_dense().view(-1, 1)
    zero = total == 0
    return (result / total.masked_fill(zero, 1)).masked_fill(zero, 0)


def update_edges(graph, group, x, weights):
    x = x.to(graph.device)
    if weights is None:
        weights = vector(graph, group, "W_e", real_dtype(x.dtype))
    if weights.numel() != x.shape[0]:
        raise ValueError("Expected one weight per hyperedge")
    return weights.to(x).view(-1, 1) * x
