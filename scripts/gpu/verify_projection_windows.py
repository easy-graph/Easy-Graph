"""Compare complete projection windows to CPU iteration, including dangling mass.

Use --require-bundle on a matching wheel to check both fused and separate
sweeps on the same inputs. The source-only path is always tested.
"""
import argparse
import json

import numpy as np


def sample(n):
    rng = np.random.default_rng(1013 + n)
    counts = rng.integers(0, min(n, 11) + 1, size=n, dtype=np.int32)
    # Include empty rows, tiled hubs and both sides of the warp cutoff.
    for i, length in enumerate((0, 31, 32, 33, 65, 2048, 2049, 4097)):
        if i < n:
            counts[i] = min(n, length)
    ptr = np.zeros(n + 1, dtype=np.int32)
    counts.cumsum(out=ptr[1:])
    ids = rng.integers(0, max(1, n - n // 8), size=int(ptr[-1]), dtype=np.int32)
    degree = np.bincount(ids, minlength=n)
    leak = degree == 0
    scale = 1.0 / np.maximum(1, degree)
    x = rng.random(n)
    x /= x.sum()
    return ptr, ids, scale, leak, x


def iterate(ptr, ids, scale, leak, x, steps, compact):
    alpha = 0.875
    n = x.size
    history = [x]
    masses = [x[leak].sum()]
    stats = []
    dtype = np.float32 if compact else np.float64
    for _ in range(steps):
        values = (x * scale).astype(dtype)[ids]
        if compact:
            values = np.rint(np.ldexp(values, 58)).astype(np.int64)
        # A trailing zero makes empty rows and an empty graph of arcs valid.
        sums = np.add.reduceat(np.append(values, values.dtype.type(0)), ptr[:-1])
        sums[ptr[1:] == ptr[:-1]] = 0
        if compact:
            sums = np.ldexp(sums.astype(np.float32), -58)
        y = alpha * sums.astype(np.float64) + (1 - alpha + alpha * masses[-1]) / n
        history.append(y)
        masses.append(y[leak].sum())
        stats.append((np.abs(y - x).sum(), masses[-1]))
        x = y
    return alpha, np.asarray(history), np.asarray(stats), masses[0]


def check(cp, device, require):
    from easygraph.gpu import _bundled_paths as bundle
    from easygraph.gpu import _rank_rows
    from easygraph.gpu import _resident_rank

    cases = bundled = sweeps = 0
    for compact in (True, False):
        wrapper = _resident_rank._kernel(
            True,
            True,
            True,
            separate=True,
            projected=True,
            compact_gather=compact,
        )
        source = getattr(wrapper, "source", wrapper)
        kernels = [source]
        if (
            isinstance(wrapper, bundle._SelectedKernel)
            and wrapper._current() is not source
        ):
            kernels.append(wrapper)
            bundled += 1
        assert not require or len(kernels) == 2
        for n in (1, 31, 128, 2049, 65537):
            graph = sample(n)
            ptr, ids, scale, leak, x = graph
            row, col, factors, sinks = map(cp.asarray, graph[:4])
            hubs, starts, owners = _rank_rows.schedule(row, len(ids))
            tiles = len(owners) if owners is not None else 0
            if not tiles:
                starts = owners = np.uint64(0)
            partial = cp.empty(tiles, dtype=cp.int64 if compact else cp.float64)
            blocks = max(1, min(29, (n + 127) // 128))
            dtype = np.float32 if compact else np.float64
            for stop in (False, True):
                steps = 1 if stop else 7
                alpha, expected, reductions, mass = iterate(*graph, steps, compact)
                for kernel in kernels:
                    history = cp.full((10, n), -17.0, dtype=cp.float64)
                    history[1].set(x)
                    stats = cp.full((2 * blocks + 7, 2), -13.0, dtype=cp.float64)
                    first = cp.asarray((x * scale).astype(dtype))
                    second = cp.empty_like(first)
                    kernel(
                        (blocks,),
                        (128,),
                        (
                            row,
                            col,
                            factors,
                            sinks,
                            hubs,
                            np.int32(len(hubs)),
                            starts,
                            owners,
                            np.int32(tiles),
                            partial,
                            history[1],
                            first,
                            second,
                            np.int32(n),
                            np.float64(alpha),
                            np.float64(mass),
                            np.int32(7),
                            np.float64(3.0 if stop else 0.0),
                            stats,
                            np.int32(0),
                            np.int32(n),
                            history[2],
                            np.float64(0.0),
                        ),
                    )
                    values = history.get()
                    data = stats.get()[2 * blocks :]
                    np.testing.assert_array_equal(values[0], -17.0)
                    np.testing.assert_array_equal(values[steps + 2 :], -17.0)
                    np.testing.assert_array_equal(data[steps:], -13.0)
                    np.testing.assert_allclose(
                        values[1 : steps + 2], expected, rtol=5e-13, atol=2e-15
                    )
                    np.testing.assert_allclose(
                        data[:steps], reductions, rtol=5e-13, atol=2e-14
                    )
                    cases += 1
                    sweeps += steps
    assert cases == 20 + 10 * bundled and sweeps == 4 * cases
    return dict(device=device, checks=cases, sweeps=sweeps, bundled=bundled)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    import cupy as cp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--require-bundle", action="store_true")
    args = parser.parse_args()
    ids = tuple(int(s) for s in args.devices.split(","))
    assert ids and len(set(ids)) == len(ids)
    assert all(0 <= d < cp.cuda.runtime.getDeviceCount() for d in ids)
    before = cp.cuda.runtime.getDevice()
    for device in ids:
        with cp.cuda.Device(device), cp.cuda.Stream(non_blocking=True):
            print(json.dumps(check(cp, device, args.require_bundle), sort_keys=True))
        assert cp.cuda.runtime.getDevice() == before


if __name__ == "__main__":
    main()
