"""Optional error-feedback transport for large, host-staged PageRank cuts.

Each producer remembers the exact double last reconstructed by its consumer.
Sending a quantized difference therefore includes the previous rounding error.
Neither the local ranks nor the returned vector are stored at low precision.
The switch to full transfers is one-way, per solve, never shared by threads.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import _cooperative_cuda as cuda


# At least 2 MiB of doubles on one non-peer link. Smaller messages
# rarely amortize the two extra kernels and the feedback buffer.
_MIN_VALUES = 1 << 18
_CUDA = Path(__file__).with_name("_rank_delta.cuh").read_text(encoding="utf-8")


@lru_cache(maxsize=2)
def _kernel(name):
    import cupy as cp

    from ._bundled_paths import named

    return named(cp.RawKernel(_CUDA, name), f"eg_link_{name}")


class _Codec:
    def __init__(self, path, targets):
        import cupy as cp

        n = int(path.n)
        self.targets = targets
        self.enabled = True
        self.sent = self.received = 0
        self.packed = [False, False]

        def slots(arrays):
            if arrays is not None:
                # The two encodings are mutually exclusive per slot.
                return tuple(data.view(cp.uint16)[:n] for data in arrays)
            return tuple(cp.empty(n, dtype=cp.uint16) for _ in range(2))

        with cp.cuda.Device(path.transfer.src):
            self.shadow = cp.empty(n, dtype=cp.float64)
            self.out = slots(path.packed if path.send is not None else None)
        with cp.cuda.Device(path.transfer.dest):
            self.wire = slots(path.incoming if path.receive is not None else None)

    def encode(self, path, p, stream):
        # A later producer can export before an earlier message is loaded
        # on the other device. Keep the format with the slot, not the link.
        self.packed[p] = self.enabled
        if not self.enabled:
            return False
        ids = path.send if path.send is not None else np.uint64(0)
        _kernel("encode")(
            path.grid,
            (256,),
            (
                path.vectors[p],
                ids,
                path.start,
                path.n,
                self.shadow,
                self.out[p],
                np.int32(self.sent == 0),
            ),
            stream=stream,
        )
        self.sent += 1
        return True

    def decode(self, path, x, p, stream):
        ids = path.receive if path.receive is not None else np.uint64(0)
        _kernel("decode")(
            path.grid,
            (256,),
            (
                self.wire[p],
                ids,
                path.start,
                path.n,
                self.targets[1 - p],
                x,
                np.int32(self.received == 0),
            ),
            stream=stream,
        )
        self.received += 1


def install(outgoing, pending):
    """Limit extra scratch collectively per device, including asymmetric cuts."""
    import cupy as cp

    candidates = []
    costs = {}
    for group in outgoing.values():
        for path in group:
            n = int(path.n)
            if path.transfer is None or n < _MIN_VALUES:
                continue
            src, dest = path.transfer.src, path.transfer.dest
            extra = 4 * n if path.send is None else 0
            costs[src] = costs.get(src, 0) + 8 * n + extra
            costs[dest] = costs.get(dest, 0) + extra
            candidates.append(path)
    for d, size in costs.items():
        with cp.cuda.Device(d):
            if size > cp.cuda.runtime.memGetInfo()[0] // 8:
                return ()
    targets = {p[0]: p[-2] for p in pending}
    try:
        for path in candidates:
            path.delta = _Codec(path, targets[path.transfer.dest])
    except (MemoryError, cp.cuda.memory.OutOfMemoryError):
        for path in candidates:
            path.delta = None
        return ()
    return tuple(candidates)


def precision(paths, step, error, tolerance, limit):
    """A solution may only be accepted after a fully precise input sweep."""
    if error < 1.5 * tolerance or step + 3 >= limit:
        for path in paths:
            path.delta.enabled = False
    return step == 0 or not any(path.delta.packed[step & 1] for path in paths)


def summary(outgoing, steps):
    # Counts logical non-peer payload once, including speculative sends.
    # Driver-internal D2H/H2D staging and peer reads are not PCIe counters.
    sent = saved = compact = 0
    for group in outgoing.values():
        for path in group:
            sent += int(path.n) * 8 * path.messages
            if path.delta:
                saved += int(path.n) * 6 * path.delta.sent
                compact = max(compact, path.delta.sent)
    return dict(
        rank_sweeps=steps,
        rank_staged_bytes=sent - saved,
        rank_saved_bytes=saved,
        rank_delta_steps=compact,
    )


def _fits_cache(n, local, remote, cache):
    """Favor exact gathers for cache-resident and highly local partitions."""
    if not cache or cache <= 0:
        return True
    working = min(n, local + remote)
    # A sparse cut often also has locality within each contiguous row
    # partition. Require twice the pressure to amortize a full conversion.
    sparse = working * 4 < 3 * n
    return 8 * working < (1.5 if sparse else 0.75) * cache


def use_shifts(devices, n, tolerance):
    """Two reads of a full anchor cost more than a cache-resident gather."""
    if not 5.0e-14 <= tolerance < 1.0e-7:
        return False
    return all(0 < 2 * cuda.l2_capacity(d) <= 8 * n for d in devices)


def compact_inputs(pending, incoming, n, *, shifted=False):
    """Create float gather inputs, keeping all owner vectors in double."""
    import cupy as cp

    for device, lo, hi, *_ in pending:
        received = sum(int(path.n) for path in incoming[device])
        if _fits_cache(n, hi - lo, received, cuda.l2_capacity(device)):
            return None
        with cp.cuda.Device(device):
            if n * (12 if shifted else 4) > cp.cuda.runtime.memGetInfo()[0] // 8:
                return None
    output, anchors = {}, {}
    try:
        for part in pending:
            with cp.cuda.Device(part[0]):
                output[part[0]] = cp.empty(n, dtype=cp.float32)
                if shifted:
                    anchors[part[0]] = cp.empty(n, dtype=cp.float64)
                # A sparse exchange leaves unused remote IDs unwritten.
                # Initialize the spare output before the first conversion.
                part[-2][1].fill(0.0)
    except (MemoryError, cp.cuda.memory.OutOfMemoryError):
        return None
    return output, anchors
