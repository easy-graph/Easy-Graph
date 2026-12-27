"""Synchronous CuPy results owned by the caller, on a selected device.

Graph storage and solver scratch never own a published result. The selected
device may differ across steps. Do not change the caller's device or stream.
"""

from ._cooperative_cuda import pinned_array


def unavailable(op, detail):
    raise RuntimeError(
        f"output='cupy' needs a CUDA placement for {op} ({detail}). "
        "Use output='array' to permit CPU execution."
    )


def present(graph, op, value, params, info):
    """Keep direct arrays on the device. Mark host-finalized answers explicitly."""
    devices = info.get("devices")
    if not devices or info.get("backend") != "cooperative":
        unavailable(op, info.get("reason", "ordinary backend"))
    import cupy as cp

    if isinstance(value, cp.ndarray):
        # Native device producers synchronize before releasing scratch.
        return value, "device"

    from ._pipeline import _dense_cpu

    array = _dense_cpu(graph, op, value, params)
    with cp.cuda.Device(devices[0]):
        result = cp.asarray(array, order="C")
        cp.cuda.get_current_stream().synchronize()
    return result, "upload"


def unit_costs(hops):
    """Convert on the producing device without copying results to the host."""
    import cupy as cp

    with cp.cuda.Device(hops.device.id):
        costs = cp.where(hops < 0, cp.float64(cp.inf), hops)
        cp.cuda.get_current_stream().synchronize()
        return costs


def copy_part(target, source):
    """Copy a contiguous shard without enabling any permanent peer mapping."""
    import cupy as cp

    src, dst = source.device.id, target.device.id
    if source.shape != target.shape or source.dtype != target.dtype:
        raise ValueError("Inconsistent device result shape or dtype")
    if not (source.flags.c_contiguous and target.flags.c_contiguous):
        raise ValueError("Expected contiguous result buffers")
    if not source.size:
        return
    if src == dst:
        with cp.cuda.Device(dst):
            cp.copyto(target, source)
        return
    with cp.cuda.Device(src):
        cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Device(dst):
        stream = cp.cuda.get_current_stream()
        try:
            cp.cuda.runtime.memcpyPeerAsync(
                target.data.ptr, dst, source.data.ptr, src, source.nbytes, stream.ptr
            )
        except (AttributeError, cp.cuda.runtime.CUDARuntimeError) as exc:
            if not isinstance(exc, AttributeError) and exc.status not in (
                217,
                711,
                801,
            ):
                raise
            # Bound the fallback buffer. Keep each staging slice alive until
            # the producer and consumer have both released it.
            count = min(source.size, (4 << 20) // source.itemsize)
            buf = pinned_array((count,), source.dtype)
            for pos in range(0, source.size, count):
                part = buf[: min(count, source.size - pos)]
                with cp.cuda.Device(src):
                    source.ravel()[pos : pos + part.size].get(out=part)
                target.ravel()[pos : pos + part.size].set(part, stream=stream)
                stream.synchronize()
        # A subsequent submission on the producer may reuse its scratch.
        stream.synchronize()


def ranks(answers, size, norm):
    """Collect partitions and avoid pinning a whole history via a row view."""
    import cupy as cp

    owner, _, values = answers[0]
    with cp.cuda.Device(owner):
        if len(answers) == 1 and values.base is None:
            out = values
        else:
            out = cp.empty(size, dtype=cp.float64)
            for _, start, part in answers:
                copy_part(out[start : start + part.size], part)
        if norm <= 0.0:
            out.fill(1.0 / size)
        elif norm != 1.0:
            cp.divide(out, norm, out=out)
        cp.cuda.get_current_stream().synchronize()
        return out


def distances(graph, devices, weight, sources):
    """Gather complete multi-source rows, before each producer reuses scratch."""
    import cupy as cp

    from ._frontier import traversal

    batches = traversal(graph, devices, weight, sources, device_rows=True)
    if batches is None:
        return None
    with cp.cuda.Device(devices[0]):
        output = cp.empty((len(sources), graph.n), dtype=cp.float64)
        for view, subset, lo, _, offset, depth, _ in batches:
            with cp.cuda.Device(view[0]):
                row = view[4]
                live = row[: len(subset)] if depth > 1 else row[None, :]
                live = live.astype(cp.float64, copy=False)
            start = lo + offset
            copy_part(output[start : start + len(subset)], live)
        cp.cuda.get_current_stream().synchronize()
        return output


def rows(parts):
    """Join independent vectors, or metric matrices partitioned by column."""
    import cupy as cp

    root, first = parts[0]
    with cp.cuda.Device(root):
        if len(parts) == 1:
            # Do not pin an unrelated score vector behind a tiny tail.
            result = first if first.base is None else first.copy()
        else:
            count = sum(v.shape[-1] for _, v in parts)
            result = cp.empty((*first.shape[:-1], count), dtype=first.dtype)
            start = 0
            for _, v in parts:
                dst = result[..., start : start + v.shape[-1]]
                if v.ndim == 1:
                    copy_part(dst, v)
                else:
                    for target, source in zip(dst, v):
                        copy_part(target, source)
                start += v.shape[-1]
        cp.cuda.get_current_stream().synchronize()
        return result


def reduce_scores(parts, n, *, core=False, factor=1.0, companion=None):
    """Combine full core or centrality vectors with one reusable transfer tile."""
    import cupy as cp

    from ._cooperative_cuda import UnsupportedInput

    root, first = parts[0]
    with cp.cuda.Device(root):
        result = first if first.size == n and first.base is None else first[:n].copy()
        if len(parts) > 1:
            combine = cp.maximum if core else cp.add
            depth = min(n, (16 << 20) // result.itemsize)
            buffer = cp.empty(depth, dtype=result.dtype)
            for _, values in parts[1:]:
                for start in range(0, n, depth):
                    end = min(start + depth, n)
                    tile = buffer[: end - start]
                    copy_part(tile, values[start:end])
                    combine(result[start:end], tile, out=result[start:end])
        if core:
            result = result.astype(cp.int64, copy=False)
        else:
            if not bool(cp.isfinite(result).all()):
                raise UnsupportedInput(
                    "Path counts require extended exponents on the CPU"
                )
            if factor != 1.0:
                result *= factor
            if companion is not None:
                companion.append(rows([(d, part[n:]) for d, part in parts]))
        cp.cuda.get_current_stream().synchronize()
        return result
