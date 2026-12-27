"""CUDA Graph replay for short distributed FP64 sweeps.

One graph per GPU and parity. All array, kernel, stream and pinned-memory
owners stay alive until the last launch completes. The host still applies
the same convergence criterion after *every* sweep. No results or graph
executables are retained across requests.
"""

import numpy as np

from . import _rank_exchange as exchange
from ._cooperative_cuda import drain
from ._cooperative_cuda import pinned_array
from ._rank_exchange import _kernel
from ._rank_exchange import _receive
from ._rank_exchange import _send


def eligible(n, width, alpha, tol, limit, *, sparse=False):
    # Capture and instantiation cost more than a few eager launches. Target
    # the regime in which CPU submission is a significant part of each step.
    return (
        width >= 2
        and 16384 <= n < (1 << 22 if sparse else 1 << 20)
        and alpha >= 0.65
        and tol * n <= 1.0e-5
        and limit >= 24
    )


def _capture(pending, incoming, outgoing, submit, kernels, total, param):
    import cupy as cp

    lanes = []
    for part in pending:
        d, _, _, blocks, args, _, stats, host, _, previous = part
        card = cp.cuda.Device(d)
        with card:
            # Pinned slots remain live through both captured graphs. Every
            # sweep waits for every producer and consumer before reusing
            # a slot, with disjoint parity buffers for reads and writes.
            mapped = exchange._mapped(host, alignment=16)
            result = mapped if mapped is not None else stats
            for path in incoming[d]:
                path.map_slots(sending=False)
            for path in outgoing[d]:
                path.map_slots(sending=True)
            # Supply the initial remote values to the same DMA slots as
            # subsequent iterations. Every owner slice has been initialized.
            try:
                for path in outgoing[d]:
                    path.export(0, previous)
                # The nonblocking replay stream also needs this allocation.
                mass = cp.empty(1, dtype=cp.float64)
            finally:
                previous.synchronize()
            stream = cp.cuda.Stream(non_blocking=True)
            for kernel in kernels:
                if kernel is not None:
                    kernel.compile()
            for path in incoming[d]:
                if path.peer:
                    _kernel("read_remote").compile()
                elif path.receive is not None:
                    _kernel("unpack").compile()
            graphs = []
            with stream:
                for parity in (0, 1):
                    stream.begin_capture()
                    try:
                        _receive(mass, param, stream)
                        submit(part, stream, parity, mass, np.float64(0), True)
                        total(
                            (1,),
                            (128,),
                            (stats, np.int32(blocks), result),
                            stream=stream,
                        )
                        if mapped is None:
                            _send(stats[0], host[0], stream)
                    finally:
                        graphs.append(stream.end_capture())
            lanes.append((card, stream, graphs, host, mass))
    return lanes


def execute(
    pending, incoming, outgoing, submit, kernels, total, initial, tolerance, limit
):
    """Return the final zero-based sweep, or None before launching any graph."""
    import cupy as cp

    param = pinned_array((1,), np.float64)
    param[0] = initial
    try:
        lanes = _capture(pending, incoming, outgoing, submit, kernels, total, param)
    except cp.cuda.runtime.CUDARuntimeError as exc:
        # Capture may be unavailable on the platform or in the active stream
        # configuration. Never suppress unrelated allocation or kernel errors.
        if exc.status in (801, 900, 901, 906):
            return None
        raise
    try:
        for step in range(limit):
            for card, stream, graphs, _, _ in lanes:
                with card:
                    graphs[step & 1].launch(stream=stream)
            error = leak = 0.0
            for card, stream, _, host, _ in lanes:
                with card:
                    stream.synchronize()
                error += host[0, 0]
                leak += host[0, 1]
            if error < tolerance:
                break
            param[0] = leak
    except BaseException:
        # A launch on a later card may fail after an earlier one started.
        drain((card.id, stream) for card, stream, *_ in lanes)
        raise
    # Each launch issues one export per staged link, including the final
    # sweep. Count them together off the launch path.
    for paths in outgoing.values():
        for path in paths:
            path.messages += step + 1
    return step


def small(shards, kernel, alpha, host, output, leaks, mass, tol, limit):
    """Replay one whole-vector exchange per GPU on short, non-peer walks.

    When the probability vector is only a few KiB, copying it with the
    current base is cheaper than packing and reducing several DMA buffers.
    Each owner writes its disjoint slice to a separate output. The inputs
    are overwritten only after all cards have finished the same iteration.
    """
    import cupy as cp

    n = len(host)
    source = pinned_array((n + 1,), np.float64)
    source[:n] = host
    source[n] = (1.0 - alpha + alpha * mass) / n
    lanes = []
    try:
        for part in shards:
            card = cp.cuda.Device(part.device)
            with card:
                incoming = cp.empty(n + 1, dtype=cp.float64)
                mapped = exchange._mapped(output[part.lo : part.hi])
                stream = cp.cuda.Stream(non_blocking=True)
                part.stream.synchronize()
                kernel.compile()
                with stream:
                    stream.begin_capture()
                    try:
                        _receive(incoming, source, stream)
                        kernel(
                            (part.blocks,),
                            (128,),
                            (
                                *part.view,
                                np.uint64(0),
                                incoming,
                                part.next if mapped is None else mapped,
                                np.uint64(0),
                                np.int64(part.hi - part.lo),
                                np.float64(0.0),
                                np.float64(alpha),
                                np.int64(-1),
                                incoming[n:],
                            ),
                            stream=stream,
                        )
                        if mapped is None:
                            _send(part.next, output[part.lo : part.hi], stream)
                    finally:
                        captured = stream.end_capture()
                lanes.append((card, stream, captured, incoming))
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in (801, 900, 901, 906):
            return None
        raise
    values = source[:n]
    delta = np.empty_like(values)
    try:
        for step in range(limit):
            for card, stream, captured, _ in lanes:
                with card:
                    captured.launch(stream=stream)
            for card, stream, *_ in lanes:
                with card:
                    stream.synchronize()
            np.subtract(output, values, out=delta)
            np.abs(delta, out=delta)
            if delta.sum() < tol * n:
                break
            if step + 1 == limit:
                break
            values[:] = output
            if len(leaks):
                source[n] = (1.0 - alpha + alpha * output[leaks].sum()) / n
    except BaseException:
        drain((card.id, stream) for card, stream, *_ in lanes)
        raise
    return output
