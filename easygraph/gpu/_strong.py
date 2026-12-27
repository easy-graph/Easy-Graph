"""Strong components from paired reachability minima on a CUDA device.

An SCC has the same set of ancestors and descendants at every member.
Minimum ancestor and descendant ranks are a safe partition. Equal ranks
certify reachability both ways to the same vertex.
The minimum-ranked vertex of each region is certified at each refinement.
An unresolved vertex keeps both IDs, so unrelated regions never coalesce.

See Slota, Rajamanickam & Madduri (IPDPS 2014) and the GPU coloring
approach in doi:10.1145/3581784.3607071. Labels, including the public dense
output, are vertex positions. No sort or ID compression pass is needed.
"""

import os

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import cooperative_blocks
from ._cooperative_cuda import cooperative_grid
from ._cooperative_cuda import download


_CHUNK = 128
_SPLIT_ARCS = 1 << 18
_PRIORITY_NODES = 1 << 17
_PACK_NODES = 1 << 18
_NULL = np.uint64(0)


@lru_cache(maxsize=8)
def _kernel(one, chunk, pack):
    from pathlib import Path

    import cupy as cp

    source = Path(__file__).with_name("_strong.cuh").read_text(encoding="utf-8")

    return cp.RawKernel(
        f"#define PACK {int(pack)}\n#define CHUNK {chunk}\n#define ONE_DIRECTION"
        f" {int(one)}\n"
        + source,
        "refine",
        options=("-std=c++17",),
        enable_cooperative_groups=True,
    )


@lru_cache(maxsize=1)
def _selector():
    """Prefer a two-way hub only if vertex zero has a sparse direction."""
    import cupy as cp

    return cp.RawKernel(
        r"""
    using Key = unsigned long long;
    extern "C" __global__ void select_root(const int* ptr, const int* back, int n,
                                           Key* best) {
        // Avoid displacing an already well connected first vertex. Both
        // devices see the same integer scores, even with transposed layouts.
        if (2LL*n*min(ptr[1],back[1]) >= ptr[n]) return;
        int tid=blockIdx.x*blockDim.x+threadIdx.x;
        int stride=gridDim.x*blockDim.x;
        Key local=0;
        for(long long v=tid;v<n;v+=stride) {
            Key a=ptr[v+1]-ptr[v], b=back[v+1]-back[v];
            Key score=min(a*b,0xffffffffULL);
            // Saturate only the selection score. Resolve ties by position.
            local=max(local,(score<<32)|(0xffffffffu-unsigned(v)));
        }
        for(int i=16;i;i>>=1) local=max(local,__shfl_down_sync(~0u,local,i));
        if(!(tid&31)) atomicMax(best,local);
    }
    """,
        "select_root",
    )


def _select(out, back, n):
    import cupy as cp

    best = cp.zeros(1, dtype=cp.uint64)
    _selector()((min(2048, (n + 127) // 128),), (128,), (out, back, np.int32(n), best))
    return best


class _Workspace:
    """Device-local adjacency and fixed-size scratch for one SCC query."""

    def __init__(self, graph, d, blocks, copies=None):
        import cupy as cp

        from ._transpose import forward
        from ._transpose import inbound_index

        self.n = graph.n
        self.blocks = blocks
        self.outgoing = forward(graph, d, copies=copies)
        (ptr, col), _ = inbound_index(graph, d, 0, self.n, outgoing=self.outgoing)
        self.incoming = ptr, col
        m = col.size
        self.chunk = _CHUNK if m >= _SPLIT_ARCS else 0
        if self.chunk:
            from ._row_pieces import pieces

            self.tasks = (
                pieces(graph, d, self.outgoing[0], m, self.chunk),
                pieces(graph, d, ptr, m, self.chunk, reverse=True),
            )
        else:
            self.tasks = (_NULL, _NULL)
        groups = cp.zeros((self.n, 2), dtype=cp.int32)
        # Two alternating pairs for labels and shortcuts. The sparse
        # traversal reuses the shortcuts as queues and epoch markers.
        self.state = (groups, *(cp.empty_like(groups) for _ in range(4)))
        self.pivot = _NULL
        if self.n >= _PRIORITY_NODES:
            self.pivot = graph.device_cache(
                d,
                "scc.center",
                lambda: _select(self.outgoing[0], ptr, self.n),
                dependency=None,
            )
        self.flags = cp.empty(8, dtype=cp.uint32)
        self.labels = cp.empty(self.n, dtype=cp.int32)
        # A short list helps once most regions have converged. A dense
        # round counts overflow but never reads a truncated worklist.
        self.pack = self.n >= _PACK_NODES
        self.work = cp.empty(2 * (self.n // 3), dtype=cp.int32) if self.pack else _NULL

    def run(self, *, one_direction=False, reverse=False, remote=None):
        kernel = _kernel(one_direction, self.chunk, self.pack)
        size = cooperative_grid(kernel, (self.n + 127) // 128, self.blocks)
        first, second = self.outgoing, self.incoming
        if reverse:
            first, second = second, first
        kernel(
            (size,),
            (128,),
            (
                *first,
                *second,
                *self.state,
                self.labels,
                self.flags,
                np.int32(self.n),
                _NULL if remote is None else remote,
                *(self.tasks[::-1] if reverse else self.tasks),
                self.pivot,
                self.work,
            ),
        )


def _paired(graph, devices, limits):
    """Compute both initial directions concurrently, then refine locally.

    Only one completed int32 vector crosses the link regardless of diameter.
    Local refinement needs both views of the graph. Borrow these same two
    layouts from PageRank and forward traversal and reuse the worker's scratch.
    """
    import cupy as cp

    from ._cooperative_cuda import can_read_peers
    from ._cooperative_cuda import pinned_array
    from ._transpose import forward_copies

    root, peer = devices
    copies = forward_copies(graph, devices, *graph.csr()[:2])
    direct = can_read_peers(os.getpid(), devices)
    with cp.cuda.Device(peer):
        worker = _Workspace(graph, peer, limits[1], copies)
        worker.run(one_direction=True, reverse=True)
        part = worker.labels
        if not direct:
            host = pinned_array((graph.n,), np.int32)
            part.get(out=host, blocking=False)
    try:
        with cp.cuda.Device(root):
            owner = _Workspace(graph, root, limits[0], copies)
            owner.run(one_direction=True)
            other = cp.empty_like(owner.labels)
    finally:
        with cp.cuda.Device(peer):
            cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Device(root):
        stream = cp.cuda.get_current_stream()
        try:
            if direct:
                cp.cuda.runtime.memcpyPeerAsync(
                    other.data.ptr, root, part.data.ptr, peer, part.nbytes, stream.ptr
                )
            else:
                other.set(host, stream=stream)
            owner.run(remote=other)
            if getattr(graph, "device_output", False):
                stream.synchronize()
                return owner.labels
            return download(owner.labels)
        except BaseException:
            # Keep both DMA buffers alive until the transfer is finished.
            stream.synchronize()
            raise


def strong(graph, devices):
    import cupy as cp

    from ._components import components
    from ._components import materialize_components
    from ._transpose import reciprocal

    n = graph.n
    if not n:
        return np.empty(0, dtype=np.int32) if graph.array_output else iter(())
    if n >= 1 << 31 or len(graph.csr()[1]) >= 1 << 31:
        return None
    if reciprocal(graph, devices[0]):
        return components(graph, devices)
    limits = [cooperative_blocks(os.getpid(), d) for d in devices]
    if len(devices) > 2 or not all(limits):
        return None
    if graph.compact and n >= 32768:
        from ._acyclic import certified
        from ._acyclic import singletons

        if certified(graph, devices, limits):
            if getattr(graph, "device_output", False):
                with cp.cuda.Device(devices[0]):
                    labels = cp.arange(n, dtype=cp.int32)
                    cp.cuda.get_current_stream().synchronize()
                    return labels
            if graph.array_output:
                return singletons(n, devices)
            return ({v} for v in range(n))
    if len(devices) == 2:
        labels = _paired(graph, devices, limits)
    else:
        d = devices[0]
        with cp.cuda.Device(d):
            owner = _Workspace(graph, d, limits[0])
            owner.run()
            if getattr(graph, "device_output", False):
                cp.cuda.get_current_stream().synchronize()
                return owner.labels
            labels = download(owner.labels)
    return materialize_components(graph, labels)
