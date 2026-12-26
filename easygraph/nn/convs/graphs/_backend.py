"""Reusable execution views, isolated from the user's graph and tensor order."""

import warnings
from collections import Counter
from numbers import Integral

import torch


def workload(dims, epochs, eval_every):
    for key, count in (("epochs", epochs), ("eval_every", eval_every)):
        if key == "eval_every" and count is None:
            continue
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError(key + " must be a positive integer")
    widths = [min(i, j) for i, j in zip(dims, dims[1:])]
    val = 0 if eval_every is None else epochs // eval_every
    forward = Counter(widths)
    # First-layer AX is saved for the weight gradient when input is fixed.
    backward = Counter(widths if dims[0] > dims[1] else widths[1:])
    calls = {h: epochs * (forward[h] + backward[h]) + val * forward[h] for h in forward}
    return dict(
        epochs=epochs,
        eval_every=eval_every,
        validation_count=val,
        forward=dict(forward),
        backward=dict(backward),
        calls_total=calls,
    )


class View:
    def __init__(self, adj, transpose, perm, fusion, info, device):
        self.order = perm.to(device)
        self._cpu_order = perm.cpu()
        self.cache = {"adj_gp": adj, "adj_gp_t": transpose, "gp_perm": self.order}
        self.fusion = fusion
        self.info = info
        self.device = device

    def arrange(self, tensor):
        # Reorder host tensors before uploading. Avoid holding two full
        # copies of the input features in device memory.
        if tensor.device.type == "cpu":
            return tensor.index_select(0, self._cpu_order).to(self.device)
        return tensor.to(self.device).index_select(0, self.order)

    def restore(self, tensor):
        return torch.empty_like(tensor).index_copy_(0, self.order, tensor)


def prepare(
    graph, device, dims, epochs, eval_every, nparts, backend, allow_tf32, threads
):
    info = workload(dims, epochs, eval_every)
    calls = info["calls_total"]
    if backend not in ("auto", "torch", "libxsmm", "cuda"):
        raise ValueError("backend must be auto, torch, libxsmm or cuda")
    if backend in ("cuda", "libxsmm") and device.type != (
        "cpu" if backend == "libxsmm" else "cuda"
    ):
        raise ValueError("Backend does not match the model device")
    if not len(graph.nodes):
        raise ValueError("GCN requires a nonempty graph")
    if nparts is None:
        nparts = min(32, max(1, len(graph.nodes) // 2))
    if (
        isinstance(nparts, bool)
        or not isinstance(nparts, Integral)
        or not 1 <= nparts <= len(graph.nodes)
    ):
        raise ValueError("Invalid number of METIS partitions")
    graph.build_adj_gp(nparts=int(nparts))
    cache = graph.cache
    order = cache["gp_perm"]
    info["nparts"] = cache["gp_partptr"].numel() - 1
    info["routes"] = {w: "csr" for w in calls}
    adj, at = cache["adj_gp"], cache["adj_gp_t"]
    if backend != "torch":
        try:
            if device.type == "cpu":
                from ._libxsmm import WeightedCSR, library

                lib = library()
                if any(lib.xs_size(w) <= 0 for w in calls):
                    raise RuntimeError("This CPU cannot dispatch all LIBXSMM widths")
                jobs = torch.get_num_threads() if threads is None else threads
                if (
                    isinstance(jobs, bool)
                    or not isinstance(jobs, Integral)
                    or jobs < 1
                    or jobs > torch.get_num_threads()
                ):
                    raise ValueError(
                        "threads must be between 1 and torch.get_num_threads()"
                    )
                op = WeightedCSR(adj.cpu(), int(jobs))
                transpose = WeightedCSR(at.cpu(), int(jobs))
                info.update(
                    backend="libxsmm", threads=op.threads, arch=lib.xs_arch().decode()
                )
                return View(op, transpose, order, None, info, device)
            if device.type == "cuda" and torch.version.cuda is not None:
                from . import _cuda

                op, transpose, order, fusion = _cuda.prepare(
                    cache, device, calls, allow_tf32, info, strict=backend == "cuda"
                )
                return View(op, transpose, order, fusion, info, device)
            raise RuntimeError("No native backend for this device")
        except (ImportError, OSError, RuntimeError) as exc:
            if backend != "auto":
                raise
            info["fallback"] = str(exc)
            warnings.warn("Using torch_sparse CSR. " + str(exc), RuntimeWarning)
    info["backend"] = "torch_sparse"
    info["fused_activation"] = False
    return View(adj.to(device), at.to(device), order, None, info, device)
