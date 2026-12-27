"""Check staged PageRank kernels, including shard boundaries and replay.

Each device is compared to an independent NumPy iteration. For physical
two-device traffic use verify_paired_snapshot.py as a separate test.
"""
import argparse
import json

import numpy as np


def channels(cp, get):
    from easygraph.gpu import _rank_delta as delta
    from easygraph.gpu import _rank_exchange as ex

    n = 515
    length = np.int32(n)
    host = np.arange(n, dtype=np.int32)
    ids = host[::3].copy()
    count = np.int32(ids.size)
    col, prefix = cp.asarray(host), cp.asarray(np.arange(n + 1, dtype=np.int32))
    mask = cp.empty((n + 31) // 32, dtype=cp.uint32)
    # Row i contains exactly one arc to i. None can cross the cut.
    get(ex._kernel("crosses"))(
        (3,), (256,), (prefix, col, length, np.int32(62), np.int32(311), mask)
    )
    np.testing.assert_array_equal(mask.get(), 0)
    null = np.uint64(0)
    get(ex._kernel("mark"))(
        (3,), (256,), (col, mask, length, np.int32(62), np.int32(311), null)
    )
    bits = get(ex._kernel("count_bits"))
    before = cp.empty(mask.size, cp.int32)
    bits((1,), (256,), (mask, before, np.int32(mask.size)))
    np.testing.assert_array_equal(before.get().sum(), n - 249)
    start = ex._prefix(mask)
    assert int(start[-1]) == n - 249
    remote = cp.empty(n - 249, dtype=cp.int32)
    get(ex._kernel("enumerate_bits"))((3,), (256,), (mask, start, remote, length))
    np.testing.assert_array_equal(remote.get(), host[(host < 62) | (host >= 311)])
    slots = cp.asarray(ids)
    src = host.astype(np.float64) / 8
    expected = np.zeros_like(src)
    expected[ids] = src[ids]
    x, out, tmp = cp.asarray(src), cp.zeros(n), cp.empty(ids.size)
    get(ex._kernel("pack"))((1,), (256,), (x, slots, tmp, count))
    get(ex._kernel("unpack"))((1,), (256,), (tmp, slots, out, count))
    np.testing.assert_array_equal(out.get(), expected)
    out.fill(0)
    get(ex._kernel("read_remote"))((1,), (256,), (x, slots, out, count, np.int32(0)))
    np.testing.assert_array_equal(out.get(), expected)
    shadow = cp.empty(ids.size)
    encoded = cp.empty(ids.size, dtype=cp.uint16)
    before = cp.zeros_like(x)
    # Powers of two keep the BF16 feedback check exact.
    for first, value in ((1, 0.125), (0, 0.09375)):
        x.fill(value)
        expected[ids] = value
        get(delta._kernel("encode"))(
            (1,),
            (256,),
            (x, slots, np.int32(0), count, shadow, encoded, np.int32(first)),
        )
        get(delta._kernel("decode"))(
            (1,),
            (256,),
            (encoded, slots, np.int32(0), count, before, out, np.int32(first)),
        )
        np.testing.assert_array_equal(out.get(), expected)
        np.testing.assert_array_equal(shadow.get(), expected[ids])
        before, out = out, before


def check(cp, device, require):
    from easygraph.gpu import _bundled_paths as bundle
    from easygraph.gpu import _rank_prepare as prep
    from easygraph.gpu import _rank_rows as rows
    from easygraph.gpu import _resident_rank as rank

    used = set()

    def get(kernel):
        if (
            isinstance(kernel, bundle._SelectedKernel)
            and kernel._current() is not kernel.source
        ):
            used.add(kernel.symbol)
        elif require:
            raise AssertionError("Missing a staged PageRank implementation")
        kernel.compile()
        return kernel

    channels(cp, get)
    if bundle._BUNDLE.is_file() and bundle._load(device, "eg_rank_shard", False):
        used.add("eg_rank_shard")
    elif require:
        raise AssertionError("Missing shard initialization")
    n, lo, hi = 2579, 79, 718
    m = hi - lo
    degree = np.resize(np.array([0, 1, 2, 32, 33, 43]), m)
    degree[0], degree[-1] = 2065, 2050
    offsets = np.cumsum(np.r_[0, degree], dtype=np.int32)
    src = np.concatenate(
        [(np.arange(k) + i * 59) % (n - 64) for i, k in enumerate(degree)]
    ).astype(np.int32)
    src[src >= 99] += 64
    outgoing = np.bincount(src, minlength=n)
    scale = 1.0 / np.maximum(outgoing, 1)
    leak = (outgoing[lo:hi] == 0).astype(np.uint8)
    order = np.repeat(np.arange(m), degree)
    ptr, ids = cp.asarray(offsets), cp.asarray(src)
    factors, sinks = cp.asarray(scale), cp.asarray(leak)
    hubs, starts, owners = rows.schedule(ptr, len(src))
    pieces = cp.empty(owners.size, dtype=cp.float64)
    head = (
        ptr,
        ids,
        factors,
        sinks,
        hubs,
        np.int32(hubs.size),
        starts,
        owners,
        np.int32(owners.size),
        pieces,
    )
    blocks, threads = (5,), (128,)
    null = np.uint64(0)
    total = get(rank._kernel(False, True, False, total=True))
    uniform = np.full(n, 1.0 / n)
    alpha = np.float64(0.85)
    mass = np.float64((outgoing == 0).sum() / n)
    before = np.float64(0.0)
    completed = captures = 0
    for (
        normalized,
        separate,
        accelerated,
        projected,
        compact,
        shifted,
        grouped,
        replay,
    ) in (
        (0, 0, 0, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0, 0, 0, 1),
        (0, 0, 1, 0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0, 0, 0, 1),
        (1, 1, 0, 0, 0, 0, 0, 0),
        (1, 1, 0, 0, 0, 0, 0, 1),
        (1, 1, 1, 0, 0, 0, 0, 0),
        (1, 1, 0, 1, 0, 0, 0, 0),
        (1, 1, 0, 1, 0, 0, 0, 1),
        (1, 1, 0, 1, 1, 0, 0, 0),
        (1, 1, 0, 1, 1, 1, 0, 0),
        (1, 1, 0, 1, 0, 0, 1, 0),
        (1, 1, 0, 1, 1, 0, 1, 0),
    ):
        raw = cp.empty(m) if normalized else None
        prior = cp.empty(m) if accelerated or projected else None
        x = prep.shard(n, m, raw, prior, factors if normalized else None)
        vec = uniform * scale if normalized else uniform
        np.testing.assert_array_equal(x.get(), vec)
        for arr in (raw, prior):
            if arr is not None:
                np.testing.assert_array_equal(arr.get(), uniform[:m])
        if prior is not None:
            prior.fill(0)
        raw = raw if normalized else null
        old = prior if prior is not None else null
        seed = x.astype(cp.float32) if compact else x
        answer = cp.full(n, -2.0)
        stats = cp.empty((5, 2))
        reduced = cp.empty((1, 2))
        param = cp.asarray([mass]) if replay else mass
        beta = np.float64(0.25 if accelerated else 0.0)
        gather = get(
            rank._kernel(
                False,
                True,
                normalized,
                separate=separate,
                compact_gather=compact,
                replay=replay,
                grouped=grouped,
                accelerated=accelerated,
            )
        )
        tile = get(
            rank._kernel(
                False,
                True,
                normalized,
                tile=True,
                separate=compact,
                compact_gather=compact,
                grouped=grouped,
            )
        )
        if separate:
            finish = get(
                rank._kernel(
                    False,
                    True,
                    True,
                    accelerated=accelerated,
                    finish=True,
                    replay=replay,
                    projected=projected,
                    shifted=shifted,
                )
            )
        more = (cp.asarray(np.full(m, 0.25 / n)), before) if shifted else ()
        a, b, length = np.int32(lo), np.int32(hi), np.int32(n)
        stream = cp.cuda.get_current_stream()
        if replay:
            stream.synchronize()
            stream.begin_capture()
        tile(blocks, threads, (*head[:3], hubs, *head[6:9], seed, pieces))
        gather(
            blocks,
            threads,
            (
                *head,
                raw,
                seed,
                answer,
                length,
                alpha,
                param,
                np.int32(1),
                np.float64(0),
                stats,
                a,
                b,
                old,
                beta,
            ),
        )
        if separate:
            finish(
                blocks,
                threads,
                (
                    factors,
                    sinks,
                    raw,
                    x,
                    answer,
                    length,
                    alpha,
                    param,
                    stats,
                    a,
                    b,
                    old,
                    beta,
                    *more,
                ),
            )
        total((1,), threads, (stats, np.int32(5), reduced))
        if replay:
            captured = stream.end_capture()
            captured.launch(stream)
            stream.synchronize()
            captures += 1
        values = (vec.astype(np.float32).astype(np.float64) if compact else vec)[src]
        if not normalized:
            values *= scale[src]
        gathered = np.bincount(order, weights=values, minlength=m)
        if shifted:
            direct = 0.25 / n + alpha * (gathered + (mass - before) / n)
        else:
            direct = (1.0 - alpha + alpha * mass) / n + alpha * gathered
        solved = direct * (1.0 + beta)
        expected = np.full(n, -2.0)
        expected[lo:hi] = solved * scale[lo:hi] if normalized else solved
        np.testing.assert_allclose(answer.get(), expected, atol=5e-15, rtol=5e-13)
        expected_pair = np.abs(direct - uniform[:m]).sum(), solved[leak != 0].sum()
        np.testing.assert_allclose(
            reduced.get()[0], expected_pair, atol=5e-15, rtol=5e-13
        )
        completed += 1
    assert not require or len(used) == 33
    return dict(
        device=device, checks=completed, captures=captures, bundled=sorted(used)
    )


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
