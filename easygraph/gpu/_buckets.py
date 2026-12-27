"""Two distance windows for exact integer SSSP on low-degree graphs.

Following the Near-Far idea of Davidson et al. (IPDPS 2014), delay long
tentative paths. Here the window spans at least the maximum edge weight,
so all deferred work belongs to the immediately following window. The
live frontier, its successor and the deferred set each hold at most n
distinct vertices. No unbounded insertion log or host round-trip is needed.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from ._cooperative_cuda import _SOURCE_ARG


_PACK_CUDA = Path(__file__).with_name("_buckets_pack.cuh").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _pack():
    import cupy as cp

    from ._bundled_paths import named

    return named(cp.RawKernel(_PACK_CUDA, "pack_rows"), "pack_rows")


def short_view(graph, device, topology, data, weight, bias):
    """Keep derived rows only when they fit without evicting the input."""
    import cupy as cp

    n = graph.n
    words = 4 * n + (n >> 4) + 1

    def make():
        view = cp.empty(words, dtype=cp.uint32)
        view[4 * n : 4 * n + 1].fill(0)
        _pack()(
            ((n + 255) // 256,),
            (256,),
            (*topology, data, np.uint32(n), np.uint32(bias), view),
        )
        return view

    try:
        return graph.device_cache(
            device,
            ("short.rows", bias),
            make,
            dependency=weight,
            retain=graph.storage.fits((device,), 4 * words + 511),
        )
    except (MemoryError, cp.cuda.memory.OutOfMemoryError):
        return np.uint64(0)
    except cp.cuda.runtime.CUDARuntimeError as error:
        if error.status != 2:
            raise
        return np.uint64(0)


@lru_cache(maxsize=4)
def kernel(grouped=False, short=False):
    import cupy as cp

    kernel = cp.RawKernel(
        f"#define BATCH {int(grouped)}\n#define SHORT_ROWS {int(short)}\n"
        + _SOURCE_ARG
        + Path(__file__).with_suffix(".cuh").read_text(encoding="utf-8"),
        "buckets",
        options=("-std=c++17",),
        enable_cooperative_groups=True,
    )
    if not grouped:
        from ._bundled_paths import selected

        return selected(kernel, "windows", short)
    return kernel


def width(graph, weight, rows, costs):
    """Admit only integral columns with a provably exact uint32 path bound."""
    if weight is None or graph.n < 65536 or len(costs) > 5 * graph.n:
        return 0

    def admit():
        from ._planner import _row_summary

        # One thread visits a whole row in this kernel. A low mean degree
        # can hide a very expensive hub. Use segmented traversal there.
        summary = graph.original._summary if graph.compact else None
        peak, _, _ = summary or _row_summary(rows)
        if peak > 256:
            return 0
        bounds = graph.original._range if graph.compact else None
        high = float(bounds[1] if bounds is not None else costs.max())
        if not 0 <= high <= 255 or high * graph.n >= 2**32 - 1:
            return 0
        if costs.dtype.kind not in "iu":
            for lo in range(0, costs.size, 1 << 20):
                part = costs[lo : lo + (1 << 20)]
                if not np.equal(part, np.trunc(part)).all():
                    return 0

        # A wider window amortizes grid barriers on long paths. The sample
        # controls performance only. The exact upper bound guarantees that
        # no improvement can skip over the next window.
        sample = costs[:: max(1, (costs.size + 4095) // 4096)]
        return max(1, int(high), int(48 * sample.mean()))

    return graph.host_cache("frontier.window", admit, dependency=weight)
