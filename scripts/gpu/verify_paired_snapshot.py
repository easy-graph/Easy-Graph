"""Check the two-device file API and every PageRank score across tile boundaries.

Start in a fresh process, with two visible GPUs and the native CUDA extension.
Use --tiled to test large messages, including multi-tile host transfers.
Use --mixed for additional WCC, traversal and reversible PageRank checks.
"""

import argparse
import json

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import easygraph as eg


def example(n, layout):
    # Mix two outgoing arcs, one arc and zero arcs. Some sources hit the
    # other interval twice, so counting crossing edges would be incorrect.
    u = np.arange(n, dtype=np.int32)
    mid = n // 2
    east = u >= mid
    start = np.where(east, mid, 0)
    local = np.where(east, n - mid, mid)
    other = n - local
    boundary = {
        "separate": u < 0,
        "sparse": u % 17 == 1,
        "asymmetric": east | (u % 41 == 1),
        "dense": u >= 0,
        "two-thirds": u % 3 != 0,
    }[layout]
    first = np.where(
        boundary, mid - start + (u * 13 + 1) % other, start + (u * 11 + 7) % local
    )
    offset = np.where(boundary, mid - start, start)
    width = np.where(boundary, other, local)
    second = offset + (first - offset + 5) % width
    active = u % 31 != 5
    degree = active.astype("i4") + (active & (u % 7 == 3))
    ptr = np.empty(n + 1, dtype="i4")
    ptr[0] = 0
    np.cumsum(degree, dtype="i4", out=ptr[1:])
    edges = np.empty(ptr[-1], dtype="i4")
    edges[ptr[:-1][active]] = np.minimum(first, second)[active]
    # For single-entry rows, min() still targets the intended side.
    extra = degree == 2
    edges[ptr[:-1][extra] + 1] = np.maximum(first, second)[extra]
    crossing = boundary & active
    counts = [int(crossing[:mid].sum()), int(crossing[mid:].sum())]
    sizes = [mid, n - mid]
    if n >= 1 << 18:
        sizes = [m if 4 * m < 3 * k else k for m, k in zip(counts, sizes)]
    return ptr, edges, degree, counts, sizes


def oracle(degree, edges, limit, epsilon):
    n = len(degree)
    sinks = degree == 0
    denominator = np.maximum(1, degree)
    x = np.full(n, 1.0 / n)
    for step in range(1, limit + 1):
        base = (1.0 - 0.85 + 0.85 * x[sinks].sum()) / n
        flow = np.repeat(x / denominator, degree)
        y = base + 0.85 * np.bincount(edges, weights=flow, minlength=n)
        delta = np.abs(x - y).sum()
        x = y
        if delta < epsilon:
            return x, step
    return x, limit


def first_download(sizes):
    # The paired transport sends at most one 2 MiB FP64 tile per
    # direction before it knows whether the iteration has converged.
    return 8 * sum(min(size, 1 << 18) for size in sizes)


def validate(devices, n, layout, limit, epsilon, fmt, require_peer=False):
    ptr, edges, degree, counts, sizes = example(n, layout)
    x, iterations = oracle(degree, edges, limit, epsilon)
    payload = 16 * sum(sizes) * (iterations - 1)
    if iterations < limit:
        payload += first_download(sizes)
    with TemporaryDirectory() as t:
        a, b = Path(t) / "rows", Path(t) / "neighbors"
        for file, values in ((a, ptr), (b, edges)):
            if fmt == "raw":
                values.astype("<i4", copy=False).tofile(file)
            else:
                with file.open("wb") as out:
                    np.save(out, values, allow_pickle=False)
        result = eg.gpu.run_csr(
            a,
            b,
            [("pr", {"max_iter": limit, "tol": epsilon / n})],
            file_format=fmt,
            devices=devices,
        )
    (step,) = result.steps
    assert step.operation == "pr" and step.backend == "cooperative"
    assert step.solver == "paired_device_csr", (step.solver, step.reason)
    assert tuple(step.devices) == tuple(devices)
    assert step.rank_sweeps == iterations
    direct = step.peer_payload_bytes is not None
    if require_peer and not direct:
        raise RuntimeError(
            "The selected pair did not obtain reciprocal private pool access"
        )
    if direct:
        payload = 8 * sum(sizes) * (iterations - 1)
        assert step.staged_payload_bytes == 0
        assert step.peer_payload_bytes == payload, (step.peer_payload_bytes, payload)
    else:
        assert step.staged_payload_bytes == payload, (
            step.staged_payload_bytes,
            payload,
        )
    assert step.value.shape == x.shape
    error = np.abs(x - step.value).sum()
    assert error < 1.0e-12 and abs(step.value.sum() - 1.0) < 1.0e-12
    print(
        json.dumps(
            dict(
                devices=devices,
                nodes=n,
                arcs=len(edges),
                layout=layout,
                file_format=fmt,
                senders=counts,
                slots=sizes,
                sweeps=iterations,
                score_bytes=payload,
                transfer="peer" if direct else "host",
                peer_bytes=step.peer_payload_bytes,
                staged_bytes=step.staged_payload_bytes,
                l1=float(error),
            )
        ),
        flush=True,
    )


def check_run(run, devices, require_peer):
    """Use rank and component exchanges to identify the pair's transport."""
    totals = Counter()
    routes = {
        "peer" if step.peer_payload_bytes is not None else "host"
        for step in run.steps
        if step.operation in ("pr", "wcc")
    }
    assert len(routes) == 1
    route = routes.pop()
    for step in run.steps:
        assert step.solver == "paired_device_csr" and step.backend == "cooperative"
        assert tuple(step.devices) == tuple(devices)
        for field in ("staged_payload_bytes", "peer_payload_bytes"):
            value = getattr(step, field)
            if value is not None:
                totals[step.operation + "." + field] += value
        if step.operation == "bfs":
            # Short host paths merge two downloads on the CPU. Only a
            # linked pair exchanges an int32 distance vector between devices.
            assert step.value.dtype == np.int32
            traffic = step.peer_payload_bytes, step.staged_payload_bytes
            if traffic == (None, None):
                # Match the dispatcher's feature check for older extensions.
                from easygraph.gpu._prepared_graph import _native

                pair = getattr(_native(), "_CompactPair", None)
                assert not hasattr(pair, "_device_allocations"), "Missing BFS counters"
            else:
                expected = step.value.nbytes if route == "peer" else 0
                assert traffic == (expected, 0), traffic
        elif step.operation == "sssp":
            assert step.shared_with == "bfs"
            assert step.peer_payload_bytes is None and step.staged_payload_bytes is None
        else:
            assert step.operation in ("pr", "wcc")
            assert step.staged_payload_bytes is not None
            if route == "peer":
                assert step.staged_payload_bytes == 0
    if require_peer and route != "peer":
        raise RuntimeError("This workflow did not obtain private peer access")
    return route, dict(totals)


def mixed(devices, require_peer):
    # An isolated vertex sits between the two sampled neighbors and a
    # large component. Both shards must contribute to the final labels.
    n = (1 << 16) + 37
    live = np.delete(np.arange(n, dtype="i4"), 2)
    ptr = np.zeros(n + 1, "i4")
    ptr[1 : 1 + n // 2] = n - 1
    ptr[1 + n // 2 :] = 2 * (n - 1)
    col = np.tile(live, 2)
    job = [("pr", dict(max_iter=5, tol=0.0)), "wcc", "bfs", "sssp"]
    run = eg.gpu.run_csr(ptr, col, job, source=0, cycles=2, devices=devices)
    route, receipts = check_run(run, devices, require_peer)
    values, _ = oracle(np.diff(ptr), col, 5, 0.0)
    labels = np.zeros(n, "i4")
    labels[2] = 2
    hops = np.ones(n, "i4")
    hops[0], hops[2] = 0, -1
    assert [x.operation for x in run.steps] == ["pr", "wcc", "bfs", "sssp"] * 2
    for step in run.steps:
        if step.operation == "pr":
            np.testing.assert_allclose(step.value, values, rtol=1e-12, atol=1e-14)
            assert step.rank_sweeps == 5
            check_bytes(step, route, 4 * 8 * n)
        elif step.operation == "wcc":
            np.testing.assert_array_equal(step.value, labels)
            # The shared seeds include 0, 1, n//2 and n-1. Vertex 2
            # remains isolated. Each other vertex changes its own root.
            check_bytes(step, route, 8 * (n // 2 - 3))
        elif step.operation == "bfs":
            np.testing.assert_array_equal(step.value, hops)
        else:
            np.testing.assert_array_equal(
                step.value, np.where(hops < 0, np.inf, hops)[None, :]
            )
    report("sequence", devices, n, route, len(run.steps), receipts)
    # Without incoming rows the owners visit both complete hub rows.
    # A full label array is now shorter than either change list.
    single = eg.gpu.run_csr(ptr, col, "wcc", devices=devices)
    kind, traffic = check_run(single, devices, require_peer)
    (comp,) = single.steps
    assert comp.operation == "wcc"
    np.testing.assert_array_equal(comp.value, labels)
    check_bytes(comp, kind, 4 * n)
    report("dense", devices, n, kind, len(single.steps), traffic)
    # A later request must not overwrite the first result.
    np.testing.assert_array_equal(run.steps[1].value, labels)


def check_bytes(step, route, payload, speculative=0):
    if route == "peer":
        assert step.peer_payload_bytes == payload, (step.peer_payload_bytes, payload)
    else:
        expected = 2 * payload + speculative
        assert step.staged_payload_bytes == expected, (
            step.staged_payload_bytes,
            expected,
        )


def report(case, devices, n, route, steps, totals, **extra):
    print(
        json.dumps(
            dict(
                case=case,
                devices=devices,
                nodes=n,
                transfer=route,
                steps=steps,
                totals=totals,
                **extra,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def feedback(devices, require_peer):
    # A reversible, non-regular walk with one hub. Every score crosses
    # the cut, so the number of bytes saved by 16-bit deltas is exact.
    n = (1 << 19) + 47
    u = np.arange(n, dtype="i4")
    left = np.r_[u, u[::19]]
    right = np.r_[(u + n // 2) % n, np.zeros_like(u[::19])]
    keys = np.unique(np.r_[left, right].astype("i8") * n + np.r_[right, left])
    src = (keys // n).astype("i4")
    col = (keys % n).astype("i4")
    degree = np.bincount(src, minlength=n)
    assert np.all(degree)
    ptr = np.empty(n + 1, "i4")
    ptr[0] = 0
    np.cumsum(degree, out=ptr[1:])
    for precision in ("auto", "fp64"):
        run = eg.gpu.run_csr(
            ptr,
            col,
            [("pr", dict(max_iter=1000, tol=1e-6 / n))],
            directed=False,
            devices=devices,
            rank_precision=precision,
        )
        route, receipts = check_run(run, devices, require_peer)
        (step,) = run.steps
        assert step.operation == "pr"
        x = step.value
        y = 0.15 / n + 0.85 * np.bincount(
            col, weights=x[src] / degree[src], minlength=n
        )
        error = float(np.abs(x - y).sum())
        assert x.min() >= 0 and abs(x.sum() - 1) < 1e-11 and error <= 1e-6
        saved = step.rank_saved_bytes or 0
        if precision == "auto":
            assert step.rank_delta_steps and saved == 6 * n * step.rank_delta_steps
        else:
            assert step.rank_delta_steps is None and saved == 0
        assert 1 < step.rank_sweeps < 1000
        logical = 8 * n * (step.rank_sweeps - 1) - saved
        tail = first_download((n // 2, n - n // 2))
        check_bytes(step, route, logical, tail)
        if precision == "auto":
            assert step.rank_staged_bytes == (logical + tail if route == "host" else 0)
        report(
            "rank",
            devices,
            n,
            route,
            step.rank_sweeps,
            receipts,
            precision=precision,
            residual=error,
            saved=saved,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, required=True)
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument(
        "--require-peer", action="store_true", help="Reject host-staged fallback"
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Include mixed workloads and precision checks",
    )
    args = parser.parse_args()
    if min(args.devices) < 0 or len(set(args.devices)) != 2:
        parser.error("select two distinct visible devices")
    if not __debug__:
        parser.error("run without Python -O to enable checks")
    if args.mixed:
        for order in (args.devices, args.devices[::-1]):
            mixed(order, args.require_peer)
            feedback(order, args.require_peer)
    cases = [
        (262143, "sparse"),
        (262144, "sparse"),
        (262147, "separate"),
        (262147, "dense"),
        (262147, "asymmetric"),
    ]
    if args.tiled:
        cases.extend([(4194311, "dense"), (6710917, "two-thirds")])
    for i, (n, layout) in enumerate(cases):
        for order in (args.devices, args.devices[::-1]):
            fmt = "npy" if i % 2 else "raw"
            validate(order, n, layout, 6, 0.0, fmt, args.require_peer)
            validate(
                order,
                n,
                layout,
                30,
                1.0e-3,
                "raw" if fmt == "npy" else "npy",
                args.require_peer,
            )


if __name__ == "__main__":
    main()
