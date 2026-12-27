"""Exchange only PageRank entries read across partitions.

The stored CSR rows are destinations. For every pair, consumer indices are
the unique source vertices owned by the producer. The maps are topology
dependent, never rank dependent. Local values never leave a GPU during the
power iteration. Host staging uses separate slots for adjacent iterations.
"""

import os

from functools import lru_cache
from pathlib import Path

import numpy as np

from ._cooperative_cuda import can_read_peers
from ._cooperative_cuda import pinned_array


_CUDA = Path(__file__).with_name("_rank_exchange.cuh").read_text(encoding="utf-8")


@lru_cache(maxsize=7)
def _kernel(name):
    import cupy as cp

    from ._bundled_paths import named

    return named(cp.RawKernel(_CUDA, name), f"eg_link_{name}")


def _crosses(data, n, lo, hi):
    import cupy as cp

    mask = cp.empty((n + 31) // 32, dtype=cp.uint32)
    _kernel("crosses")(
        ((n + 255) // 256,),
        (256,),
        (*data, np.int32(n), np.int32(lo), np.int32(hi), mask),
    )
    return mask


def _prefix(mask):
    import cupy as cp

    prefix = cp.empty(mask.size, dtype=cp.int32)
    _kernel("count_bits")(
        ((mask.size + 255) // 256,), (256,), (mask, prefix, np.int32(mask.size))
    )
    from ._prefix import inclusive

    return inclusive(prefix)


def _enumerate(mask, prefix, n, count):
    import cupy as cp

    ids = cp.empty(count, dtype=cp.int32)
    _kernel("enumerate_bits")(
        ((n + 255) // 256,), (256,), (mask, prefix, ids, np.int32(n))
    )
    return ids.get()


def prepare_routes(graph, partitions, copies):
    """Read sorted rows before a temporary forward copy goes away."""
    import cupy as cp

    masks = {}
    if not copies or not graph.compact:
        return masks
    for d, lo, hi in partitions:
        data = copies.get(d)
        if data is not None and data[0] is not None:
            with cp.cuda.Device(d):
                masks[d] = _crosses(data, graph.n, lo, hi)
    return masks


def _requests(graph, shards, layouts, masks):
    import cupy as cp

    n = graph.n
    routes = {}
    for dest, lo, hi, cols, _ in shards:
        if not cols.size or len(shards) == 1:
            continue
        with cp.cuda.Device(dest):
            mask = masks.pop(dest, None)
            if mask is None and graph.compact and cols.size > graph.n * 4:
                data = graph.storage.borrow_topology(graph.key, dest, "forward.i32")
                if data is not None:
                    mask = _crosses(data, n, lo, hi)
            if mask is None:
                mask = cp.zeros((n + 31) // 32, dtype=cp.uint32)
                _kernel("mark")(
                    ((cols.size + 255) // 256,),
                    (256,),
                    (
                        cols,
                        mask,
                        np.int32(cols.size),
                        np.int32(lo),
                        np.int32(hi),
                        layouts.get(dest, np.uint64(0)),
                    ),
                )
            prefix = _prefix(mask)
            count = int(prefix[-1])
            if not count:
                continue
            if len(shards) == 2 and count * 5 >= (n - (hi - lo)) * 3:
                # The only producer will send its full span. Avoid
                # enumerating and downloading IDs that will be discarded.
                src = next(s[0] for s in shards if s[0] != dest)
                routes[src, dest] = None
                continue
            needed = _enumerate(mask, prefix, n, count)
        for src, start, end, _, _ in shards:
            if src == dest:
                continue
            index = needed.searchsorted(np.asarray((start, end), dtype=needed.dtype))
            count = int(index[1] - index[0])
            if count:
                # A dense DMA span is faster and smaller than a nearly
                # complete gather with two device-side index arrays.
                routes[src, dest] = (
                    needed[index[0] : index[1]].copy()
                    if count * 5 < (end - start) * 3
                    else None
                )
    return routes


_ASYNC_MIN_BYTES = 1 << 20


class _Transfer:
    """Overlap long host-staged transfers with other GPUs' compute streams.

    The driver can stage a device-to-device copy through host memory even
    where the devices cannot directly read each other's memory. Use a stream
    on the receiver. A source event fences the producer and a completion event
    fences the next consumer. An asymmetric cut may have only one direction.
    """

    def __init__(self, src, dest, sources, targets):
        import cupy as cp

        self.src, self.dest = src, dest
        self.sources, self.targets = sources, targets
        self.host = None
        with cp.cuda.Device(src):
            self.ready = cp.cuda.Event(disable_timing=True)
        with cp.cuda.Device(dest):
            self.copy = cp.cuda.Stream(non_blocking=True)
            self.done = cp.cuda.Event(disable_timing=True)

    def submit(self, parity, delta=None):
        import cupy as cp

        if delta and delta.packed[parity]:
            source, target = delta.out[parity], delta.wire[parity]
        else:
            source, target = self.sources[parity], self.targets[parity]
        with cp.cuda.Device(self.dest):
            self.copy.wait_event(self.ready)
            if self.host is None:
                try:
                    cp.cuda.runtime.memcpyPeerAsync(
                        target.data.ptr,
                        self.dest,
                        source.data.ptr,
                        self.src,
                        source.nbytes,
                        self.copy.ptr,
                    )
                except cp.cuda.runtime.CUDARuntimeError as exc:
                    # Peer access unsupported, connection limit, unsupported
                    # runtime. Propagate unrelated device and kernel failures.
                    if exc.status not in (217, 711, 801):
                        raise
                    self.host = tuple(
                        pinned_array(source.shape, np.float64) for _ in range(2)
                    )
            if self.host is not None:
                slot = self.host[parity].view(source.dtype)[: source.size]
                with cp.cuda.Device(self.src):
                    source.get(out=slot)
                target.set(slot, stream=self.copy)
            self.done.record(self.copy)

    def close(self):
        import cupy as cp

        with cp.cuda.Device(self.dest):
            self.copy.synchronize()


def _send(data, host, stream):
    """Capture-safe DMA. Both buffers are contiguous and retained by the caller."""
    import cupy as cp

    if data.nbytes != host.nbytes or not data.flags.c_contiguous:
        raise ValueError("Invalid PageRank export buffer")
    rt = cp.cuda.runtime
    rt.memcpyAsync(
        host.ctypes.data, data.data.ptr, data.nbytes, rt.memcpyDeviceToHost, stream.ptr
    )


def _receive(data, host, stream):
    import cupy as cp

    if data.nbytes != host.nbytes or not data.flags.c_contiguous:
        raise ValueError("Invalid PageRank import buffer")
    rt = cp.cuda.runtime
    rt.memcpyAsync(
        data.data.ptr, host.ctypes.data, data.nbytes, rt.memcpyHostToDevice, stream.ptr
    )


def _mapped(host, alignment=8):
    """Return a verified CUDA alias of a live, private pinned transfer slot.

    Query on the GPU that will dereference the slot. Do not assume unified
    addressing makes a host pointer usable by every device. Ordinary copies
    remain available on older runtimes or when a mapping is unavailable.
    """
    import cupy as cp

    rt = cp.cuda.runtime
    query = getattr(rt, "pointerGetAttributes", None)
    host_type = getattr(rt, "memoryTypeHost", None)
    if not query or host_type is None or getattr(rt, "is_hip", False):
        return None
    if not host.size or not host.flags.c_contiguous:
        return None
    try:
        attr = query(host.ctypes.data)
    except rt.CUDARuntimeError as exc:
        if exc.status in (1, 801):
            return None
        raise
    address = getattr(attr, "devicePointer", 0)
    if (
        getattr(attr, "type", None) != host_type
        or getattr(attr, "hostPointer", None) != host.ctypes.data
        or not address
        or address % alignment
    ):
        return None
    return np.uint64(address)


class _Channel:
    def __init__(
        self,
        graph,
        src,
        dest,
        start,
        end,
        vectors,
        target,
        ids,
        peer,
        partition,
        *,
        capture=False,
    ):
        import cupy as cp

        self.src = src
        self.peer = peer
        self.vectors = vectors
        self.span = slice(start, end)
        n = end - start if ids is None else len(ids)
        self.n = np.int32(n)
        self.start = np.int32(start)
        self.grid = ((n + 255) // 256,)
        self.send = self.receive = self.transfer = None
        self.mapped_send = self.mapped_receive = None
        self.delta = None
        self.messages = 0
        queued = (
            not peer
            and not capture
            and n * 8 >= _ASYNC_MIN_BYTES
            and hasattr(cp.cuda.runtime, "memcpyPeerAsync")
        )
        slots = 2 if queued else 1
        if ids is not None:

            def indices(d):
                return graph.device_cache(
                    d,
                    ("rank.transfer", src, dest, start, end, n, partition),
                    lambda: cp.asarray(ids),
                    dependency=None,
                )

            if not peer:
                self.send = indices(src)
                with cp.cuda.Device(src):
                    self.packed = tuple(
                        cp.empty(n, dtype=cp.float64) for _ in range(slots)
                    )
            self.receive = indices(dest)
            if not peer:
                with cp.cuda.Device(dest):
                    self.incoming = tuple(
                        cp.empty(n, dtype=cp.float64) for _ in range(slots)
                    )
        if queued:
            # A faster producer can start its next sweep before another
            # GPU consumes the previous packed vector. Keep two slots at
            # *both* ends. Dense traffic can use the existing rank vectors.
            sources = (
                self.packed if ids is not None else tuple(x[self.span] for x in vectors)
            )
            targets = (
                self.incoming
                if ids is not None
                else tuple(x[self.span] for x in target)
            )
            self.transfer = _Transfer(src, dest, sources, targets)
        elif not peer:
            self.host = tuple(pinned_array((n,), np.float64) for _ in range(2))

    def map_slots(self, *, sending):
        # Only a sparse gather/scatter has an existing kernel to carry the
        # copy. Dense slots, direct peers and async paths keep their transports.
        if self.peer or self.transfer or self.send is None:
            return
        pointers = tuple(_mapped(h) for h in self.host)
        if any(p is None for p in pointers):
            return
        if sending:
            self.mapped_send = pointers
        else:
            self.mapped_receive = pointers

    def export(self, parity, stream, *, capture=False):
        if self.delta and self.delta.encode(self, parity, stream):
            self.transfer.ready.record(stream)
        else:
            y = self.vectors[parity]
            if self.send is not None:
                data = (
                    self.mapped_send[parity]
                    if self.mapped_send
                    else self.packed[parity if self.transfer else 0]
                )
                _kernel("pack")(
                    self.grid, (256,), (y, self.send, data, self.n), stream=stream
                )
            else:
                data = y[self.span]
            if self.transfer:
                self.transfer.ready.record(stream)
            elif not self.mapped_send:
                _send(data, self.host[parity], stream)
        # The initial send itself can fail before graph capture starts.
        if not capture:
            self.messages += 1

    def load(self, x, parity, stream):
        if self.peer:
            ptr = np.uint64(self.vectors[parity].data.ptr)
            ids = self.receive if self.receive is not None else np.uint64(0)
            _kernel("read_remote")(
                self.grid, (256,), (ptr, ids, x, self.n, self.start), stream=stream
            )
            return
        if self.transfer:
            stream.wait_event(self.transfer.done)
            if self.delta and self.delta.packed[parity]:
                self.delta.decode(self, x, parity, stream)
                if not self.delta.enabled and self.receive is None:
                    # The last dense decode still reads the opposite rank
                    # buffer. The first FP64 copy will overwrite that slice.
                    self.transfer.copy.wait_event(stream.record())
                return
        if self.receive is not None:
            data = (
                self.mapped_receive[parity]
                if self.mapped_receive
                else self.incoming[parity if self.transfer else 0]
            )
            if not self.transfer and not self.mapped_receive:
                _receive(data, self.host[parity], stream)
            _kernel("unpack")(
                self.grid, (256,), (data, self.receive, x, self.n), stream=stream
            )
        elif not self.transfer:
            _receive(x[self.span], self.host[parity], stream)


def publish(pending, outgoing, incoming, parity, *, restart):
    """Order exports made after the sweep's stream synchronizations."""
    import cupy as cp

    if not restart and not any(outgoing.values()):
        return
    # A restart can change peer-visible ranks. A deferred host copy must
    # finish writing its pinned slot even when the restart was declined.
    sources = {
        path.src
        for paths in incoming.values()
        for path in paths
        if not path.transfer and (restart or not path.peer)
    }
    ready = {}
    for d, *_, stream in pending:
        with cp.cuda.Device(d):
            for path in outgoing[d]:
                path.export(parity, stream)
            if d in sources:
                ready[d] = cp.cuda.Event(disable_timing=True)
                ready[d].record(stream)

    # Record every producer before queuing cross-device waits in either direction.
    for d, *_, stream in pending:
        for path in incoming[d]:
            if path.transfer:
                path.transfer.submit(parity, path.delta)
            elif restart or not path.peer:
                with cp.cuda.Device(d):
                    stream.wait_event(ready[path.src])


def channels(graph, shards, layouts, masks, *, capture=False):
    """Return independent lists keyed by source and destination device."""
    devices = tuple(d for d, *_ in shards)
    partition = tuple((d, lo, hi) for d, lo, hi, *_ in shards)
    routes = graph.host_cache(
        ("rank.routes", partition),
        lambda: _requests(graph, shards, layouts, masks),
        dependency=None,
    )
    outgoing = {d: [] for d in devices}
    incoming = {d: [] for d in devices}
    targets = {d: vectors for d, _, _, _, vectors in shards}
    for src, lo, hi, _, vectors in shards:
        for dest in devices:
            if (src, dest) in routes:
                # One slow bridge must not force host copies inside a separate
                # peer-connected island. Enable only pairs that move data.
                peer = can_read_peers(os.getpid(), (min(src, dest), max(src, dest)))
                path = _Channel(
                    graph,
                    src,
                    dest,
                    lo,
                    hi,
                    vectors,
                    targets[dest],
                    routes[src, dest],
                    peer,
                    partition,
                    capture=capture,
                )
                if not peer:
                    outgoing[src].append(path)
                incoming[dest].append(path)
    return outgoing, incoming
