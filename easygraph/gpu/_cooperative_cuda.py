"""Device placement and completion for independently submitted row shards."""

from functools import lru_cache
from math import prod
from threading import RLock
from weakref import finalize

import numpy as np


# Match _stripe in _frontier. A by-value parameter avoids another H2D copy.
_SOURCE_ARG = r"""
#if BATCH
struct Sources { int count, ids[16]; };
static_assert(sizeof(Sources)==68, "unexpected source layout");
using SourceArg = Sources;
#else
using SourceArg = int;
#endif
"""


@lru_cache(maxsize=2)
def centrality_source(brandes=False):
    """Load the same self-contained kernels used by the native extension."""
    from pathlib import Path

    path = Path(__file__)
    source = path.with_name("_centrality.cuh").read_text(encoding="utf-8")
    if brandes:
        source += path.with_name("_brandes.cuh").read_text(encoding="utf-8")
    return source


class UnsupportedInput(Exception):
    """The public CPU implementation must handle this input's semantics."""


def split_rows(count, devices, rates=None, *, tile=1):
    if (rates or tile > 1) and count > len(devices):
        from ._operations import source_shards

        sizes, step = source_shards(count, len(devices), rates, tile)
        begin = 0
        for device, size in zip(devices, sizes):
            end = min(count, begin + size * step)
            yield device, begin, end
            begin = end
        return
    used = min(count, len(devices))
    for i, device in enumerate(devices[:used]):
        yield device, i * count // used, (i + 1) * count // used


# A retained NumPy result keeps its DMA buffer alive, including through
# slices. Bound the extra page-locked outputs from this module independently
# of CuPy's own allocator and any temporary communication buffers.
_OUTPUT_BUDGET = 512 << 20
_output_lock = RLock()
_output_bytes = 0


def _release_output(size):
    global _output_bytes
    with _output_lock:
        _output_bytes -= size


def output_array(shape, dtype):
    global _output_bytes
    size = prod(shape) * np.dtype(dtype).itemsize
    with _output_lock:
        if size > _OUTPUT_BUDGET - _output_bytes:
            raise MemoryError("Pinned output allowance exhausted")
        _output_bytes += size
    try:
        array = pinned_array(shape, dtype)
        owner = array
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        finalize(owner, _release_output, size)
        return array
    except BaseException:
        _release_output(size)
        raise


def _prefer_pageable(size):
    """Avoid growing a pinned pool when returned arrays remain live."""
    if size < 16 << 20:
        return False
    from ._cooperative import _retain_arrays

    # Keep a pair available for "previous = graph.run(...)". The old
    # result is often live until its replacement has finished downloading.
    if _retain_arrays.get():
        return True
    with _output_lock:
        return _output_bytes >= 2 * size


def _optional_output(shape, dtype):
    import cupy as cp

    if _prefer_pageable(prod(shape) * np.dtype(dtype).itemsize):
        return None
    try:
        return output_array(shape, dtype)
    except MemoryError:
        return None
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status == 2:  # cudaErrorMemoryAllocation
            return None
        raise


def _pageable(shape, dtype):
    """Return a fresh synchronous destination without charging pinned bytes."""
    dtype = np.dtype(dtype)
    size = prod(shape) * dtype.itemsize
    if 16 << 20 <= size <= 1 << 30 and size % 4 == 0 and dtype.kind in "iuf":
        from ._cooperative import _retain_arrays
        from ._cooperative import current
        from ._prepared_graph import _native

        # A short-lived allocation below 32 MiB can reuse warm heap pages.
        # Retained rows may reuse a mapping only after its last view dies.
        if size >= 32 << 20 or _prefer_pageable(size):
            native = _native()
            reserve = getattr(native, "_pageable_result", None)
            if reserve is not None:
                config = current() if _retain_arrays.get() else None
                if config is not None and hasattr(native, "_PageableOutputs"):
                    if config.pageable_outputs is None:
                        config.pageable_outputs = native._PageableOutputs()
                    owner = reserve(size, config.pageable_outputs)
                else:
                    owner = reserve(size)
                if owner is not None:
                    return owner.view(dtype).reshape(shape)
    return np.empty(shape, dtype=dtype)


def host_result(shape, dtype):
    """Return a result and whether its device copy must be synchronous.

    The caller owns this buffer for as long as any view survives. On budget
    or allocator pressure, write to ordinary NumPy memory and wait for each
    copy explicitly. Inter-device staging has a separate lifetime.
    """
    out = _optional_output(shape, dtype)
    if out is None:
        return _pageable(shape, dtype), True
    return out, False


def download(array, minimum=65536):
    """Download a contiguous output on the caller's current device and stream."""
    if array.nbytes >= minimum and array.flags.c_contiguous:
        out = _optional_output(array.shape, array.dtype)
        if out is None and array.nbytes >= 16 << 20:
            out = _pageable(array.shape, array.dtype)
        if out is not None:
            array.get(out=out)
            return out
    return array.get()


def drain(submitted):
    """Wait for every started DMA, even when one of the streams fails."""
    import cupy as cp

    error = None
    for device, stream in submitted:
        try:
            with cp.cuda.Device(device):
                stream.synchronize()
        except BaseException as exc:
            if error is None:
                error = exc
    if error is not None:
        raise error


def _copy_parts(pending, outputs):
    import cupy as cp

    submitted = []
    try:
        for (device, part), out in zip(pending, outputs):
            with cp.cuda.Device(device):
                stream = cp.cuda.get_current_stream()
                submitted.append((device, stream))
                part.get(out=out, stream=stream, blocking=False)
    finally:
        drain(submitted)


def host_parts(pending):
    """Return independently owned arrays, overlapping large transfers."""
    import cupy as cp

    if len(pending) > 1 and sum(a.nbytes for _, a in pending) >= 65536:
        parts = []
        for device, array in pending:
            with cp.cuda.Device(device):
                out = _optional_output(array.shape, array.dtype)
            if out is None:
                break
            parts.append(out)
        else:
            _copy_parts(pending, parts)
            return parts
        # No DMA was started. Release any successful allocations first.
        parts.clear()
    result = []
    for device, array in pending:
        with cp.cuda.Device(device):
            result.append(download(array))
    return result


def gather_rows(pending):
    """Copy contiguous 1D shards directly to their final host offsets."""
    import cupy as cp

    device, first = pending[0]
    if len(pending) == 1:
        with cp.cuda.Device(device):
            return download(first)
    size = sum(part.size for _, part in pending)
    if size * first.dtype.itemsize >= 65536:
        result = _optional_output((size,), first.dtype)
        if result is not None:
            views = []
            lo = 0
            for _, part in pending:
                views.append(result[lo : lo + part.size])
                lo += part.size
            _copy_parts(pending, views)
            return result
    result = _pageable((size,), first.dtype)
    lo = 0
    for device, part in pending:
        hi = lo + part.size
        with cp.cuda.Device(device):
            part.get(out=result[lo:hi])
        lo = hi
    return result


@lru_cache(maxsize=32)
def can_read_peers(pid, devices):
    """Enable direct reads only when every participating CUDA device supports them."""
    import cupy as cp

    from ._link_probe import _peer_result

    for d in devices:
        for other in devices:
            if d != other and not cp.cuda.runtime.deviceCanAccessPeer(d, other):
                return _peer_result((d, other), False)
    for d in devices:
        with cp.cuda.Device(d):
            for other in devices:
                if d == other:
                    continue
                try:
                    cp.cuda.runtime.deviceEnablePeerAccess(other)
                except cp.cuda.runtime.CUDARuntimeError as exc:
                    if exc.status == 704:  # A previous CUDA client enabled this pair.
                        continue
                    if exc.status in (217, 711, 801):  # Unsupported or peer limit.
                        return _peer_result((d, other), False)
                    raise
    return _peer_result(devices, True)


def pinned_array(shape, dtype):
    """Allocate a shaped host buffer for asynchronous GPU transfers."""
    import cupy as cp

    count = prod(shape)
    mem = cp.cuda.alloc_pinned_memory(count * np.dtype(dtype).itemsize)
    return np.frombuffer(mem, dtype=dtype, count=count).reshape(shape)


def dedicated_scratch(cp):
    """Use unpooled CUDA scratch only with an unrestricted default allocator."""
    try:
        pool = cp.get_default_memory_pool()
        return cp.cuda.get_allocator() == pool.malloc and not pool.get_limit()
    except (AttributeError, OSError, RuntimeError):
        return False


def pool_slack(device):
    """Unused bytes and any remaining quota of the current CuPy pool.

    Only inspect a card with a pre-existing context. This is a hint for
    retaining live views. Pool fragmentation can prevent one large reuse.
    No allocation is released and no allocator is changed.
    """
    import cupy as cp

    try:
        pool = cp.get_default_memory_pool()
        if cp.cuda.get_allocator() != pool.malloc:
            return 0, None
        with cp.cuda.Device(device):
            limit = pool.get_limit()
            remaining = max(0, limit - pool.used_bytes()) if limit else None
            return pool.free_bytes(), remaining
    except (AttributeError, OSError, RuntimeError):
        return 0, None


@lru_cache(maxsize=64)
def device_properties(pid, device, query):
    """Static CUDA properties, scoped to the process and runtime entry point.

    Repeated cudaGetDeviceProperties calls can take a millisecond per card.
    Never reuse telemetry, free memory or a successful kernel probe here.
    """
    return query(device)


def l2_capacity(device):
    """Return the actual device L2 capacity, or zero when unavailable."""
    import os

    import cupy as cp

    specs = device_properties(os.getpid(), device, cp.cuda.runtime.getDeviceProperties)
    return specs.get("l2CacheSize") or 0


@lru_cache(maxsize=64)
def cooperative_blocks(pid, device):
    """A modest resident grid. CuPy further limits it to kernel occupancy."""
    import cupy as cp

    props = device_properties(pid, device, cp.cuda.runtime.getDeviceProperties)
    if not props.get("cooperativeLaunch", False):
        return 0
    return int(props["multiProcessorCount"]) * 2


def cooperative_grid(kernel, blocks, cap):
    """Bound a 128-thread cooperative grid by this device's kernel occupancy.

    Call inside the target device context. cap is the two-blocks-per-SM
    baseline from cooperative_blocks(). Older CuPy builds without the
    driver binding still cap the grid during launch.
    """
    if blocks <= cap:
        return blocks
    import cupy as cp

    active = getattr(cp.cuda.driver, "occupancyMaxActiveBlocksPerMultiprocessor", None)
    if active is None:
        return blocks
    ptr = getattr(getattr(kernel, "kernel", None), "ptr", None)
    if ptr is None:
        return blocks
    resident = active(ptr, 128, 0)
    return min(blocks, resident * (cap // 2)) if resident else blocks


def _direct_upload(data, target):
    """Try a single exact column on the caller's current CuPy stream."""
    import cupy as cp

    direct = (
        data.ndim == 1
        and data.dtype == target
        and target.isnative
        and target.kind in "biuf"
        and data.flags.c_contiguous
        and data.flags.aligned
        and data.nbytes >= (128 << 10)
    )
    if direct and data.nbytes >= (32 << 20):
        # Reuse the bounded C++ uploader on a CuPy-owned allocation.
        # Unsupported allocators and streams keep the normal path.
        from ._prepared_graph import _native

        upload = getattr(_native(), "_graph_upload", None)
        result = upload(data) if upload is not None else None
        if result is not None:
            return result
    if direct and data.nbytes < (32 << 20):
        # A cold pinned allocation can cost more than this transfer.
        # Use just this stream and finish reading temporary input before
        # returning. Preserve the normal CuPy path during stream capture.
        stream = cp.cuda.get_current_stream()
        if hasattr(stream, "is_capturing") and not stream.is_capturing():
            result = cp.empty(data.shape, dtype=target)
            result.set(data, stream=stream)
            stream.synchronize()
            return result
    return None


def upload_vector(values, dtype=None):
    """Upload one column, limiting temporary pinned memory for large arrays."""
    import cupy as cp

    data = np.asarray(values)
    target = np.dtype(dtype if dtype is not None else data.dtype)
    result = _direct_upload(data, target)
    if result is not None:
        return result
    if data.ndim != 1 or data.size * target.itemsize < (32 << 20):
        return cp.asarray(data, dtype=target)
    d = cp.cuda.runtime.getDevice()
    return _buffered_columns(((data, (d,)),), target)[0][d]


def replicas(graph, devices, key, values, dtype, dependency=None):
    """Share staging only on simultaneous misses of the same large column.

    The caller still acquires each view through the ordinary cache. Existing
    or dirty views keep their own identity and sparse update path.
    """
    if len(devices) < 2 or len(values) * np.dtype(dtype).itemsize < (32 << 20):
        return {}
    missing = graph.storage.missing(graph.key, dependency, devices, key)
    if len(missing) < 2:
        return {}
    return _stage(values, np.dtype(dtype), missing)


def _stage(data, target, devices):
    return stage_columns(((data, devices),), target)[0]


def stage_columns(columns, target):
    """Interleave independent columns and broadcast each host read once.

    Only the caller issues CUDA operations. Up to 32 MiB of pinned memory
    is in flight. On compressible columns, pipeline CPU gap encoding
    across independent slots, retaining the same memory limit. Other inputs
    and architectures use a parallel copy within each slot.
    """
    target = np.dtype(target)
    device = columns[0][1][0] if columns and len(columns[0][1]) == 1 else None
    if device is not None and all(
        len(ids) == 1
        and ids[0] == device
        and isinstance(data, np.ndarray)
        and data.dtype == target
        for data, ids in columns
    ):
        # No other device can reuse a host read. Keep the target's stream
        # and continue from the first unsupported column without rereading
        # any inputs whose uploads have already completed.
        import cupy as cp

        ready = []
        with cp.cuda.Device(device):
            for data, _ in columns:
                result = _direct_upload(data, target)
                if result is None:
                    break
                ready.append({device: result})
        if len(ready) != len(columns):
            ready.extend(_buffered_columns(columns[len(ready) :], target))
        return ready
    return _buffered_columns(columns, target)


def _buffered_columns(columns, target):
    codecs = ()
    if target == np.int32 and any(len(x) >= 1 << 24 for x, _ in columns):
        from ._column_packing import encoders

        codecs = encoders(columns)
    return _stream_columns(columns, target, codecs)


def _stream_columns(columns, target, codecs):
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    import cupy as cp

    longest = max(len(data) for data, _ in columns)
    if codecs:
        from . import _column_packing as packing

        # Eight slots can feed DMA concurrently with CPU encoding.
        # Split coding uses 16 MiB, gap coding 32 MiB.
        split = any(c is not None and c.split for c in codecs)
        factor = 2 if split else 1
        chunk = packing.ITEMS // factor // 32 * 32
        count, capacity = 8, packing.SLOT_BYTES // (4 * factor)
    else:
        # Keep three slots for medium columns. The CPU can fill the
        # next two blocks while this stream finishes the previous one.
        medium = longest * target.itemsize < (512 << 20)
        limit, count = (4 << 20, 3) if medium else (8 << 20, 4)
        chunk = capacity = max(1, min(longest, limit // target.itemsize))
    slots = tuple(pinned_array((capacity,), target) for _ in range(count))
    owners = [()] * count
    outputs = []
    streams = {}
    events = {}
    scratch = {}

    def chunks():
        for lo in range(0, longest, chunk):
            for i, (data, _) in enumerate(columns):
                if lo < len(data):
                    yield i, lo, min(len(data), lo + chunk)

    def submit(slot, i, lo, hi, jobs):
        size = 0
        for task in jobs:
            # copyto returns None. A packing job returns the encoded size.
            size = task.result() or 0
        for device, out in outputs[i].items():
            with cp.cuda.Device(device):
                stream = streams[device]
                if size:
                    buf = scratch[device]
                    buf[:size].set(slots[slot].view(np.uint8)[:size], stream=stream)
                    events[device][slot].record(stream)
                    # The slot can be refilled as soon as DMA finishes.
                    # Scratch is only reused on this stream, after decode.
                    packing.decoder(codecs[i].split)(
                        ((hi - lo + 255) // 256,),
                        (256,),
                        (buf, out[lo:hi], np.int32((hi - lo) // 32)),
                        stream=stream,
                    )
                else:
                    out[lo:hi].set(slots[slot][: hi - lo], stream=stream)
                    events[device][slot].record(stream)
        owners[slot] = columns[i][1]

    with ExitStack() as stack:
        for data, devices in columns:
            buffers = {}
            for d in devices:
                with cp.cuda.Device(d):
                    if d not in streams:
                        streams[d] = cp.cuda.get_current_stream()
                        events[d] = tuple(
                            cp.cuda.Event(disable_timing=True) for _ in slots
                        )

                        def drain(device=d):
                            with cp.cuda.Device(device):
                                streams[device].synchronize()

                        stack.callback(drain)
                    buffers[d] = cp.empty(len(data), dtype=target)
            outputs.append(buffers)
        if codecs:
            # The extra decode buffer must never displace a requested output.
            for codec, (_, devices) in zip(codecs, columns):
                if codec is None:
                    continue
                for d in devices:
                    if d not in scratch:
                        with cp.cuda.Device(d):
                            try:
                                scratch[d] = cp.empty(slots[0].nbytes, np.uint8)
                            except cp.cuda.memory.OutOfMemoryError:
                                scratch.clear()
                                codecs = ()
                                break
                if not codecs:
                    break
        depth = 3 * count // 4 if codecs else 2
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=6 if codecs else 4))
        pending = deque()
        for index, (i, lo, hi) in enumerate(chunks()):
            slot = index % count
            # A slot may have been broadcast to several cards last time.
            for d in owners[slot]:
                with cp.cuda.Device(d):
                    events[d][slot].synchronize()
            buf, source = slots[slot][: hi - lo], columns[i][0][lo:hi]
            jobs = []
            if buf.nbytes < (128 << 10):
                np.copyto(buf, source, casting="unsafe")
            elif codecs:
                jobs.append(pool.submit(packing.fill, codecs[i], source, slots[slot]))
            else:
                for k in range(4):
                    a, b = k * len(buf) // 4, (k + 1) * len(buf) // 4
                    jobs.append(
                        pool.submit(np.copyto, buf[a:b], source[a:b], casting="unsafe")
                    )
            pending.append((slot, i, lo, hi, jobs))
            if len(pending) >= depth:
                submit(*pending.popleft())
        while pending:
            submit(*pending.popleft())
    return outputs
