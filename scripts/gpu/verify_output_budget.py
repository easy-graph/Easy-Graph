"""Verify page-locked output accounting on real, non-default CUDA streams."""

import argparse
import gc
import hashlib
import json

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import easygraph as eg

from easygraph.gpu import _cooperative_cuda as buffers


def graph(n):
    # A regular directed graph with finite non-constant edge weights.
    jumps = np.array([1, 7, 61, 541, 4093, 32771, 262147], dtype="i4")
    data = (np.arange(n, dtype="i4")[:, None] + jumps[jumps < n]) % n
    data.sort(axis=1)
    offsets = np.arange(n + 1, dtype="i4") * data.shape[1]
    weights = (1 + data.ravel() % 13).astype("u1")
    matrix = csr_matrix((weights, data.ravel(), offsets), shape=(n, n))
    return eg.gpu.from_csr(offsets, data.ravel(), weights, directed=True), matrix


def output_cases(matrix, width):
    n = matrix.shape[0]
    sources = [0, n // 3, n // 2]
    paths = [("sssp", 1), ("matrix", len(sources))]
    if width > len(sources) and width * n * 8 <= min(256 << 20, buffers._OUTPUT_BUDGET):
        # Also give every device its own row for a direct matrix download.
        sources.extend(range(n - width + len(sources), n))
        paths.append(("matrix_full", width))
    expected = dijkstra(matrix, indices=sources)
    yield "pr", ["pr"], None, 8 * n
    yield "bfs", ["bfs"], dijkstra(matrix, indices=0, unweighted=True), 4 * n
    for name, count in paths:
        # A single row keeps its own buffer. When multiple rows cannot fill
        # all workers, the host assembles them in an ordinary NumPy matrix.
        rows = expected[:count]
        pinned = 0 if 1 < count < width else rows.nbytes
        yield name, [("sssp", {"sources": sources[:count]})], rows, pinned


def check(devices, n):
    import cupy as cp

    g, matrix = graph(n)
    tasks = list(output_cases(matrix, len(devices)))
    with ExitStack() as stack:
        streams = {}
        for d in devices:
            stack.enter_context(cp.cuda.Device(d))
            streams[d] = stack.enter_context(cp.cuda.Stream(non_blocking=True))
        stack.enter_context(eg.gpu.use(devices=devices))
        for name, task, reference, pinned in tasks:

            def run():
                (step,) = g.run(task, source=0, cycles=1).steps
                assert (
                    step.devices == devices and step.backend == "cooperative"
                ), step.backend
                a = step.value
                assert a.dtype == (np.int32 if name == "bfs" else np.float64)
                if name == "pr":
                    assert a.shape == (n,) and np.abs(a - 1 / n).sum() < 1e-6
                else:
                    np.testing.assert_array_equal(a, reference)
                for d in devices:
                    with cp.cuda.Device(d):
                        assert cp.cuda.get_current_stream().ptr == streams[d].ptr
                return a

            gc.collect()
            before = buffers._output_bytes
            a = run()
            proof = hashlib.sha256(a).hexdigest()
            kept = a[..., 1::2]
            del a
            gc.collect()
            held = buffers._output_bytes
            assert 0 <= before <= held <= buffers._OUTPUT_BUDGET
            assert held - before == pinned, (name, held - before, pinned)
            with patch.object(buffers, "_OUTPUT_BUDGET", held):
                b = run()
                assert hashlib.sha256(b).hexdigest() == proof
                assert not np.shares_memory(kept, b)
                np.testing.assert_array_equal(kept, b[..., 1::2])
                assert buffers._output_bytes == held
                del b
            del kept
            gc.collect()
            assert buffers._output_bytes == before, (
                name,
                before,
                held,
                buffers._output_bytes,
            )
            print(
                json.dumps(
                    dict(devices=devices, op=name, n=n, held=held - before, sha=proof)
                ),
                flush=True,
            )


def check_stream_transfers(devices):
    """Compare exact bytes across small, direct and staged copy boundaries."""
    import cupy as cp

    for d in devices:
        with cp.cuda.Device(d):
            for stream in (cp.cuda.Stream.null, cp.cuda.Stream(non_blocking=True)):
                with stream:
                    for n in (32767, 32768, 32769, 1000003, (8 << 20) - 1, 8 << 20):
                        src = np.arange(n, dtype=np.int32)
                        src.flags.writeable = False
                        answer = buffers.upload_vector(src)
                        assert answer.device.id == d and answer.dtype == src.dtype
                        assert cp.cuda.get_current_stream().ptr == stream.ptr
                        np.testing.assert_array_equal(answer.get(), src)
                        del answer
                    # The caller owns pinned memory. A result must not
                    # alias it, even after source reuse on another call.
                    mem = cp.cuda.alloc_pinned_memory(4 * 524289)
                    src = np.frombuffer(mem, dtype=np.int32, count=524289)
                    src[:] = np.arange(src.size)
                    copy = buffers.upload_vector(src)
                    stream.synchronize()
                    src.fill(-1)
                    np.testing.assert_array_equal(copy.get(), np.arange(src.size))
                    for dt in ("f8", "i8", "u1", "bool"):
                        host = np.arange(160001, dtype=np.int64).astype(dt)
                        np.testing.assert_array_equal(
                            buffers.upload_vector(host).get(), host
                        )
                    # Neither a strided host view nor a cast can be copied
                    # by blindly treating the source as a flat byte array.
                    src[:] = np.arange(src.size)
                    host = src[::-2]
                    np.testing.assert_array_equal(
                        buffers.upload_vector(host, np.float64).get(),
                        host.astype(np.float64),
                    )
                    stream.synchronize()


def check_live_views(device):
    """Hold only slices of two results, then force a third distinct output."""
    import cupy as cp

    n = (1 << 22) + 1
    before = buffers._output_bytes
    with cp.cuda.Device(device), cp.cuda.Stream(non_blocking=True):
        data = cp.arange(n, dtype=cp.int32)
        first = buffers.download(data)
        second = buffers.download(data + 1)
        left = first[1::7]
        right = second[1::7]
        del first, second
        held = buffers._output_bytes
        assert held == before + 2 * data.nbytes
        another = buffers.download(data + 2)
        assert buffers._output_bytes == held
        assert not np.shares_memory(left, another)
        assert not np.shares_memory(right, another)
        np.testing.assert_array_equal(left + 2, another[1::7])
        np.testing.assert_array_equal(right + 1, another[1::7])
        del left, right, another
    gc.collect()
    assert buffers._output_bytes == before


def check_pageable_transfers(devices):
    """Validate large, unpinned copies on each caller-selected stream."""
    import cupy as cp

    n = (1 << 23) + 17
    expected = np.arange(n, dtype=np.int32)
    pinned = buffers._output_bytes
    # A non-page-aligned end and unequal channel lengths cover the last page.
    with ExitStack() as stack:
        stack.enter_context(patch.object(buffers, "_OUTPUT_BUDGET", pinned))
        parts = []
        for i, d in enumerate(devices):
            lo, hi = n * i // len(devices), n * (i + 1) // len(devices)
            stack.enter_context(cp.cuda.Device(d))
            stream = stack.enter_context(cp.cuda.Stream(non_blocking=True))
            part = cp.arange(lo, hi, dtype=cp.int32)
            parts.append((d, part))
            if i == 0:
                source = cp.arange(n, dtype=cp.int32)
                single = buffers.download(source)
                assert cp.cuda.get_current_stream().ptr == stream.ptr
                del source
        all_rows = buffers.gather_rows(parts)
        assert buffers._output_bytes == pinned
        for d, part in parts:
            with cp.cuda.Device(d):
                part.fill(-1)
                cp.cuda.get_current_stream().synchronize()
        del parts, part
    assert not np.shares_memory(single, all_rows)
    for result in (single, all_rows):
        assert result.dtype == np.int32 and result.flags.writeable
        np.testing.assert_array_equal(result, expected)
    last = all_rows[-19:]
    del result, all_rows
    gc.collect()
    np.testing.assert_array_equal(last, expected[-19:])
    last[0] = -1
    assert single[-19] == expected[-19]
    print(
        json.dumps(
            dict(
                devices=devices,
                op="pageable",
                n=n,
                held=buffers._output_bytes - pinned,
                sha=hashlib.sha256(single).hexdigest(),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs="+", type=int, required=True)
    p.add_argument(
        "--large", action="store_true", help="also verify large pageable copies"
    )
    args = p.parse_args()
    ids = tuple(args.devices)
    if not __debug__ or min(ids) < 0 or len(set(ids)) != len(ids):
        p.error("Use distinct CUDA ordinals and enable assertions")
    for n in (65537, 1048583):
        check(ids, n)
    if args.large:
        check_stream_transfers(ids)
        check_live_views(ids[0])
        check_pageable_transfers(ids)
