"""Restarted vector extrapolation for large PageRank problems.

At each restart select an affine combination of the last few ordinary
power iterates. Estimate the small least-squares problem on a vertex
sample. The sample never decides convergence. Both kernels reduce the
full L1 residual of a fresh, unmodified power step before accepting it.
"""

from functools import lru_cache
from pathlib import Path
from math import isfinite

import numpy as np

from ._cooperative_cuda import pinned_array


_WARM = 4
_SAMPLES = 4096
_MAX_NORM = 12.0
_MAX_STEPS = 14
_FINE = 1.0e-8
_CUDA = Path(__file__).with_name("_rank_projection.cuh").read_text(encoding="utf-8")


@lru_cache(maxsize=18)
def _kernel(name, depth, compact=False):
    import cupy as cp

    target = "float" if compact else "double"
    from ._bundled_paths import named

    kernel = cp.RawKernel(
        f"#define DEPTH {depth}\nusing Target = {target};\n" + _CUDA,
        name,
        options=("-std=c++17",),
    )
    if depth in (6, 10):
        return named(kernel, f"eg_{name}_{depth}_{int(compact)}")
    return kernel


def depth(n, m, alpha, tolerance, limit, weighted=False, staged_costs=False):
    """Skip small launches, finite-step requests and loose stopping rules."""
    if (
        n < 1 << 18
        or not 0.6 <= alpha <= 0.9
        or not 5.0e-14 <= tolerance <= 1.0e-5
        or limit < 64
        or 2.0 * alpha**limit > tolerance
    ):
        return 0
    if m < max(6 * n, 1 << 24):
        # A restart also saves gathers of byte costs. Keep short jobs on
        # the ordinary solver, where CUDA Graph replay may be cheaper.
        if not weighted or m < 1 << 22:
            return 0
        from ._rank_costs import compact

        if not compact(n, m):
            return 0
        if n < 1 << 20:
            # A low-degree partition can spend most of each sweep on the
            # interconnect. Bound the extra history to nine local vectors.
            return 8 if staged_costs and m < 6 * n else 0
        return 10 if n <= 1 << 21 else 6
    # At tight tolerances long runs can amortize extra history. Avoid
    # multi-GiB histories for ordinary stopping rules and cheap sweeps.
    if n <= 1 << 20 and alpha >= 0.75:
        # A 14-step window fits in 120 MiB. Amortize the cost of
        # synchronizing the sample on these short sweeps.
        return _MAX_STEPS
    if tolerance <= _FINE and m >= 1 << 27:
        return _MAX_STEPS
    if m >= 1 << 26 and 80 * n <= 2 << 30:
        return 10
    return 6


@np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore")
def _coefficients(samples):
    """Minimize the squared residual of an affine combination, with damping.

    One small Gram matrix is enough across all partitions. An underresolved
    sample, large coefficients or a failed solve simply wastes this restart.
    """
    gram = None
    for diff in samples:
        contribution = diff @ diff.T
        if gram is None:
            gram = contribution
        else:
            gram += contribution
    size = len(gram)
    scale = np.trace(gram) / size
    if not isfinite(scale) or scale <= 1.0e-70:
        return None
    unit = np.ones(size)
    ridge = 1.0e-9 * scale
    for _ in range(10):
        system = gram.copy()
        system.flat[:: size + 1] += ridge
        try:
            weights = np.linalg.solve(system, unit)
        except np.linalg.LinAlgError:
            return None
        total = weights.sum()
        if total > 0 and isfinite(total):
            weights /= total
            if np.abs(weights).sum() <= _MAX_NORM:
                return weights
        ridge *= 10
    return None


def _history(graph):
    # Store up to four unproductive parameter choices, never an iterate.
    # Weight changes also clear the history of a weighted walk.
    return graph.host_cache(
        ("rank.declined", getattr(graph, "rank_precision", "auto")),
        list,
        dependency=getattr(graph, "_weight", None),
    )


def eligible(graph, width, alpha, tolerance, limit, steps):
    return (width, alpha, tolerance, limit, steps) not in _history(graph)


class Restart:
    """Decline low-gain projections and stop collecting samples on this run."""

    def __init__(self, n, tolerance):
        self.peak = tolerance <= _FINE
        # For short sweeps require a stronger gain to pay for the fit.
        self.threshold = 0.4 if n <= 1 << 20 else 0.8
        self.enabled = True
        self.used = False

    def fit(self, windows):
        if not self.enabled:
            return None
        samples = tuple(w.host for w in windows)
        weights = _coefficients(samples)
        if weights is not None:
            # Reject extrapolation when the sample predicts little gain over
            # the latest power step. This protects long directed cycles.
            latest = predicted = 0.0
            for diff in samples:
                latest += np.abs(diff[-1]).sum()
                predicted += np.abs(np.einsum("i,ij->j", weights, diff)).sum()
            if predicted < self.threshold * latest:
                self.used = True
                return weights
        self.enabled = False
        return None

    def finish(self, graph, width, alpha, tolerance, limit, steps):
        if self.used:
            graph.solver = "projected power"
        else:
            choices = _history(graph)
            choices.append((width, alpha, tolerance, limit, steps))
            del choices[:-4]


class Window:
    """Unnormalized ranks for one row shard, plus a small host sketch."""

    def __init__(self, size, n, steps, *, initialize=True):
        import cupy as cp

        self.size = size
        self.steps = steps
        free, _ = cp.cuda.runtime.memGetInfo()
        if 8 * (steps + 1) * size > free // 3:
            raise MemoryError("Insufficient spare memory for PageRank history")
        self.history = cp.empty((steps + 1, size), dtype=cp.float64)
        if initialize:
            self.history[0].fill(1.0 / n)
        count = min(_SAMPLES, size)
        self.diff = cp.empty((steps, count), dtype=cp.float64)
        self.host = pinned_array(self.diff.shape, np.float64)

    def observe(self, peak):
        count = self.diff.shape[1]
        threads = 32 * count if peak else count
        _kernel("observe_peak" if peak else "observe", self.steps)(
            ((threads + 127) // 128,),
            (128,),
            (self.history, self.diff, np.int32(self.size), np.int32(count)),
        )
        self.diff.get(out=self.host, blocking=False)

    def restart(self, vector, inverse, weights):
        import cupy as cp

        if weights is None:
            cp.copyto(self.history[0], self.history[-1])
            return
        args = tuple(weights[:-1]) + (np.float64(0),) * (_MAX_STEPS - self.steps)
        _kernel("combine", self.steps, vector.dtype == cp.float32)(
            ((self.size + 255) // 256,),
            (256,),
            (self.history, vector, inverse, np.int32(self.size), *args),
        )


def _mass(weights, values):
    # The dangling mass is a linear functional of the same raw ranks.
    last = values[-1]
    if weights is None:
        return last
    return last + sum(w * (x - last) for w, x in zip(weights[:-1], values))


@lru_cache(maxsize=1)
def _difference():
    import cupy as cp

    return cp.ElementwiseKernel(
        "float64 before,float64 after,float64 inverse",
        "float32 target",
        "target=float((after-before)*inverse)",
        "rank_starting_difference",
    )


def resident(
    graph,
    device,
    view,
    sweep,
    blocks,
    mass,
    alpha,
    tolerance,
    limit,
    steps,
    fast=None,
    shifted=False,
    inverse=None,
    costs=(),
):
    """One statistics transfer per resident window, including shifted gathers."""
    import cupy as cp

    from ._rank_output import download
    from ._rank_prepare import seed

    n = graph.n
    restart = Restart(n, tolerance)
    window = Window(n, n, steps, initialize=False)
    history = window.history
    coarse = max(2.0 * tolerance, 6.0e-7)
    preliminary = 0
    correction = None
    if shifted:
        correction, fast = fast, None
    x = cp.empty(n, dtype=cp.float32 if fast is not None else cp.float64)
    seed(history[0], view[2], x)
    y = cp.empty_like(x)
    stats = cp.zeros((2 * blocks + steps, 2), dtype=cp.float64)
    snapshot = pinned_array((steps, 2), np.float64)
    done = 0
    verify = False

    locality = ()
    if inverse is not None:
        locality = (inverse, cp.empty(n, dtype=cp.float64))

    def launch(kernel, start, source, target, count, threshold):
        kernel(
            (blocks,),
            (128,),
            (
                *view,
                history[start],
                source,
                target,
                np.int32(n),
                np.float64(alpha),
                np.float64(mass),
                np.int32(count),
                np.float64(threshold),
                stats,
                np.int32(0),
                np.int32(n),
                history[start + 1],
                np.float64(0),
                *costs,
                *locality,
            ),
        )

    while done < limit:
        size = min(1 if verify else _WARM if not done else steps, limit - done)
        if shifted:
            launch(sweep, 0, x, y, 1, tolerance)
            if size > 1:
                # Reuse the exact step's scratch. Neither buffer is live
                # until we reconstruct normalized input at the next restart.
                dx, dy = x.view(cp.float32)[:n], y.view(cp.float32)[:n]
                _difference()(history[0], history[1], view[2], dx)
                launch(correction, 1, dx, dy, size - 1, tolerance)
        elif fast is not None:
            launch(fast, 0, x, y, size, coarse)
        else:
            launch(sweep, 0, x, y, size, tolerance)
        if not done and graph.preload_weights:
            from ._frontier import preload_weights

            preload_weights(graph, device)
        stats[2 * blocks : 2 * blocks + size].get(out=snapshot[:size])
        # A small coarse residual is only a signal to change precision.
        # A stalled estimate or a long warmup must not consume the full
        # iteration budget. Rebuild normalized ranks from the FP64 history.
        if fast is not None:
            losses = snapshot[:size, 0]
            ready = np.flatnonzero(losses < coarse)
            if (
                ready.size
                or done + size >= min(64, limit // 2)
                # Signed extrapolations have a unit penalty in update().
                # Keep the next affine restart out of fixed-point arithmetic.
                or (done > 0 and np.max(losses) >= 1.0)
                or losses[-1] > 0.96 * losses[0]
            ):
                accepted = int(ready[0]) + 1 if ready.size else size
                if not np.isfinite(losses[:accepted]).all():
                    return None
                done += accepted
                preliminary = done
                mass = snapshot[accepted - 1, 1]
                fast = None
                del x, y
                x = cp.empty(n, dtype=cp.float64)
                seed(history[0], view[2], x, restart=history[accepted])
                y = cp.empty_like(x)
                continue
        verify = False
        for i, loss in enumerate(snapshot[:size, 0]):
            if not isfinite(loss):
                return None
            if fast is None and loss < tolerance:
                if shifted and i:
                    # A correction may request another full sweep. It can
                    # never certify its own convergence.
                    size = i + 1
                    verify = True
                    break
                out = download(
                    graph, [(device, 0, history[i + 1])], alpha, loss, tolerance
                )
                if out is None:
                    return None
                graph.rank_stats = dict(
                    rank_sweeps=done + i + 1, rank_float_steps=preliminary
                )
                restart.finish(graph, 1, alpha, tolerance, limit, steps)
                return out
        done += size
        if done == limit:
            return None
        if shifted:
            preliminary += size - 1
        elif size % 2:
            x, y = y, x
        weights = None
        if size == steps and not verify and restart.enabled:
            window.observe(restart.peak)
            cp.cuda.get_current_stream().synchronize()
            weights = restart.fit((window,))
        if weights is not None:
            mass = _mass(weights, snapshot[:, 1])
            window.restart(x, view[2], weights)
        else:
            mass = snapshot[size - 1, 1]
            cp.copyto(history[0], history[size])
            if shifted:
                cp.multiply(history[0], view[2], out=x)
    return None


class Distributed:
    """Interleave ordinary sweeps on every GPU with a common extrapolation."""

    def __init__(self, n, steps, tolerance):
        self.restart = Restart(n, tolerance)
        self.steps = steps
        self.windows = {}
        self.masses = []

    def init(self, d, size, total):
        # The owner initializes this shard and its full gather together.
        window = self.windows[d] = Window(size, total, self.steps, initialize=False)
        return window.history[0]

    def pair(self, d, step):
        window = self.windows[d].history
        if step < _WARM:
            return window[step & 1], window[1 - (step & 1)]
        row = (step - _WARM) % self.steps
        return window[row], window[row + 1]

    def offset(self, step):
        return (step - _WARM) % self.steps if step >= _WARM else -1

    def boundary(self, step):
        return self.offset(step) == self.steps - 1

    def observe(self, d):
        if self.restart.enabled:
            self.windows[d].observe(self.restart.peak)

    def mix(self, pending, step, mass):
        import cupy as cp

        if step < _WARM:
            return mass
        self.masses.append(mass)
        if len(self.masses) < self.steps:
            return mass
        weights = self.restart.fit(self.windows.values())
        mass = _mass(weights, self.masses)
        self.masses.clear()
        parity = 1 - (step & 1)
        for d, lo, hi, _, args, _, _, _, vectors, _ in pending:
            with cp.cuda.Device(d):
                self.windows[d].restart(vectors[parity][lo:hi], args[2][lo:hi], weights)
        return mass
