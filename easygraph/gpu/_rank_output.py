"""Gather and normalize large PageRank vectors before their only host copy."""

from contextlib import ExitStack

import numpy as np

from ._cooperative_cuda import host_result


def safe_norm(norm, alpha, error, tolerance, *, previous=False):
    """Bound the residual after normalizing the final full-precision y=F(x).

    For column-stochastic P (including dangling redistribution),
    F(x)=alpha P x + b and ||b||_1=1-alpha. With s=sum(y),
    s(F(y/s)-y/s) = alpha P (y-x) + (s-1)b. The Chebyshev
    solver returns x instead. For s=sum(x) the right hand side becomes
    y-x + (s-1)b, with the stricter fixed-point tolerance.
    """
    if previous:
        tolerance *= 1.0 - alpha
    else:
        error *= alpha
    return (
        np.isfinite(norm)
        and norm > 0.0
        and error + (1.0 - alpha) * abs(norm - 1.0) < norm * tolerance
    )


def download(graph, answers, alpha=None, error=None, tolerance=None, *, previous=False):
    """Normalize on the devices before the only full rank download."""
    import cupy as cp

    partials = []
    for device, _, values in answers:
        with cp.cuda.Device(device):
            partials.append(values.sum(dtype=cp.float64))
    norm = 0.0
    for (device, _, _), part in zip(answers, partials):
        with cp.cuda.Device(device):
            norm += float(part)
    if error is not None and not safe_norm(
        norm, alpha, error, tolerance, previous=previous
    ):
        return None
    if getattr(graph, "device_output", False):
        from ._device_output import ranks

        out = ranks(answers, graph.n, norm)
        graph.rank_normalized = True
        return out
    out, blocking = host_result((graph.n,), np.float64)
    if norm <= 0.0:
        out.fill(1.0 / graph.n)
    else:
        # Keep pinned destinations alive even if a later submission fails.
        with ExitStack() as drains:
            for device, start, values in answers:
                with cp.cuda.Device(device):
                    if norm != 1.0:
                        from ._rank_prepare import normalize

                        normalize(values, norm)
                    drains.callback(_drain, device, cp.cuda.get_current_stream())
                    values.get(out=out[start : start + values.size], blocking=blocking)
    graph.rank_normalized = True
    return out


def _drain(device, stream):
    import cupy as cp

    with cp.cuda.Device(device):
        stream.synchronize()
