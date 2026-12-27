"""Compare bundled PageRank inputs, row assignment and normalization to NumPy.

Use --require-bundle on a supported CUDA wheel. This probe never chooses
devices automatically. It operates on each requested non-default stream.
"""
import argparse
import json

import numpy as np


def check(cp, device, require):
    from easygraph.gpu import _bundled_paths as bundle
    from easygraph.gpu import _rank_prepare as prepare
    from easygraph.gpu import _rank_rows as rows

    kernels = ("eg_rank_degrees", "eg_rank_seed", "eg_rank_normalize", "classify")
    loaded = sum(
        bundle._BUNDLE.is_file() and bundle._load(device, name, False) is not None
        for name in kernels
    )
    if require:
        assert loaded == len(kernels)
    from easygraph.gpu._prefix import inclusive

    count = 0
    for n in (1, 31, 127, 128, 129, 255, 256, 257, 8193):
        degree = np.resize(np.array([0, 1, 32, 33, 2048, 2049, 2560, 2561]), n)
        degree = np.minimum(degree, n)
        bounds = np.cumsum(np.r_[0, degree], dtype=np.int32)
        for dtype in (np.int32, np.int64, np.uint32):
            initial = degree.astype(dtype)
            if dtype == np.int64:
                initial |= np.where(degree > 32, 1 << 32, 0)
            values = cp.asarray(initial)
            result = inclusive(values)
            expected = np.cumsum(initial, dtype=dtype)
            np.testing.assert_array_equal(result.get(), expected)
            np.testing.assert_array_equal(values.get(), expected)
            count += 1
        ptr = cp.asarray(bounds)
        factors = 1.0 / np.maximum(1, degree)
        first = prepare.coefficients(ptr, n)
        if first is not None:
            np.testing.assert_array_equal(first[0].get(), factors)
            np.testing.assert_array_equal(first[1].get(), degree == 0)
        else:
            assert not require
        assert prepare.coefficients(ptr.astype(cp.int64), n) is None
        assert prepare.coefficients(ptr[1:], n) is None
        hubs, starts, owners = rows.schedule(ptr, int(bounds[-1]))
        ids = np.flatnonzero(degree > 32)
        np.testing.assert_array_equal(hubs.get(), ids)
        tile = np.where(degree[ids] > 2048, (degree[ids] + 511) // 512, 0)
        if tile.sum():
            np.testing.assert_array_equal(starts.get(), np.cumsum(np.r_[0, tile]))
            np.testing.assert_array_equal(
                owners.get(), np.repeat(np.arange(len(ids)), tile)
            )
        else:
            assert starts is None and owners is None
        count += 1
        for dtype in (None, np.float32, np.float64):
            for resume in (False, True):
                prior = cp.empty(n, dtype=cp.float64)
                target = None if dtype is None else cp.empty(n, dtype=dtype)
                weights = None if dtype is None else cp.asarray(factors)
                x = (
                    (np.arange(n, dtype=np.float64) + 1) / (n + 3)
                    if resume
                    else np.full(n, 1.0 / n)
                )
                restart = cp.asarray(x) if resume else None
                for stride in (1, 2):
                    raw = cp.full(stride * n + 2, -9.0, dtype=cp.float64)
                    v = raw[1:-1:stride]
                    prepare.seed(v, weights, target, prior=prior, restart=restart)
                    np.testing.assert_array_equal(v.get(), x)
                    np.testing.assert_array_equal(prior.get(), x)
                    if target is not None:
                        np.testing.assert_array_equal(
                            target.get(), (x * factors).astype(dtype)
                        )
                    prepare.normalize(v, 1.125)
                    ref = np.full(stride * n + 2, -9.0)
                    ref[1:-1:stride] = x / 1.125
                    np.testing.assert_array_equal(raw.get(), ref)
                    count += 1
    prepare.seed(cp.empty(0, dtype=cp.float64))
    assert count == 144
    return dict(device=device, checks=count, bundled=loaded)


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
