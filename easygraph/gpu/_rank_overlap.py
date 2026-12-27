"""Overlap a following shortest-path input with a partitioned PageRank."""

from contextlib import contextmanager

import numpy as np


_CHUNK = 8 << 20
_SLOTS = 4


@contextmanager
def overlap(graph, device):
    """Let the rank loop submit copies while it services halo exchanges.

    Only the calling thread enters CUDA. Workers fill bounded pinned
    storage, and the caller waits for each DMA before reusing its slot.
    Publication requires completion of every transfer, even on a walk that
    converges after a single sweep. On a failed walk no view is published.
    """
    from concurrent.futures import ThreadPoolExecutor

    import cupy as cp

    from ._cooperative_cuda import pinned_array
    from ._frontier import pending_weights

    source, key = pending_weights(graph, device)
    if source is None:
        yield None
        return

    generation = graph.original._mutation_generation
    # Long transfers otherwise outlast the rank iteration. Above eight
    # waves increase the tile size to four base tiles, bounded at 32 MiB.
    # The exact default footprint stays small on short weight columns.
    chunk = min(_CHUNK, source.size)
    if source.size > 8 * _SLOTS * chunk:
        chunk = min(4 * chunk, 32 << 20)
    depth = min(_SLOTS, (source.size + chunk - 1) // chunk)
    with cp.cuda.Device(device):
        try:
            stream = cp.cuda.Stream(non_blocking=True)
            dest = cp.empty(source.size, dtype=np.uint8)
            slots = [pinned_array((chunk,), np.uint8) for _ in range(depth)]
            ready = [cp.cuda.Event(disable_timing=True) for _ in slots]
        except (MemoryError, cp.cuda.memory.OutOfMemoryError):
            dest = None
        except cp.cuda.runtime.CUDARuntimeError as exc:
            if exc.status != 2:  # cudaErrorMemoryAllocation
                raise
            dest = None
    if dest is None:
        yield None
        return

    offset = 0
    work = {}
    busy = set()

    def fill(i):
        nonlocal offset
        lo = offset
        hi = min(source.size, lo + chunk)
        tile = slots[i][: hi - lo]
        job = pool.submit(np.copyto, tile, source[lo:hi])
        work[i] = job, tile, lo, hi
        offset = hi

    def advance(*, finish=False):
        if not work and (not busy or offset == source.size):
            return
        with cp.cuda.Device(device):
            for i in tuple(busy):
                if offset == source.size:
                    break
                if finish:
                    ready[i].synchronize()
                elif not ready[i].done:
                    continue
                busy.remove(i)
                fill(i)
            for i in tuple(work):
                job, tile, lo, hi = work[i]
                if finish or job.done():
                    job.result()
                    dest[lo:hi].set(tile, stream=stream)
                    ready[i].record(stream)
                    del work[i]
                    busy.add(i)

    with ThreadPoolExecutor(max_workers=depth) as pool:
        try:
            for i in range(depth):
                fill(i)
        except (MemoryError, RuntimeError):
            # No DMA is pending. If workers cannot start, the later
            # path can still use the regular transfer on demand.
            yield None
            return
        try:
            yield advance
            while work or offset < source.size:
                advance(finish=True)
        finally:
            with cp.cuda.Device(device):
                stream.synchronize()
    if generation == graph.original._mutation_generation:
        graph.device_cache(device, key, lambda: dest, dependency="weight")
        graph.rank_prefetched_bytes = source.nbytes
