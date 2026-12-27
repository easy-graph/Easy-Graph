"""Verify exact reconstruction of a two-card host-staged path result."""

import argparse
import hashlib
import itertools
import json

from contextlib import ExitStack

import cupy as cp
import numpy as np

from easygraph.gpu import _path_merge as merge


def small(devices):
    # Exercise one-way overflow, odd boundaries, reordered IDs and non-default streams.
    random = np.random.default_rng(792093)
    for i, (dtype, unit, n, kind) in enumerate(
        itertools.product(
            ("u4", "f8", "f4"),
            (1, 2, 0),
            (2, 3, 17, 2049, 2053, 32773, 131071, 524291),
            ("plain", "rare", "wide", "spill", "invalid"),
        )
    ):
        missing = np.iinfo("u4").max if dtype == "u4" else np.inf
        a, b = random.integers(0, 250, size=(2, n)).astype(dtype)
        a[::5] = missing
        b[::9] = missing
        mid = n // 2
        if kind == "rare":
            a[-1] = 65535
            b[mid - 1] = 255
        elif kind == "wide":
            a[mid:] = 33022
        elif kind == "spill":
            b[:mid] = 700001
        elif kind == "invalid" and dtype != "u4":
            b[0] = -0.25
            a[mid] = 1e11
        order = devices[::-1] if i % 2 else devices
        with ExitStack() as stack:
            for d in order:
                stack.enter_context(cp.cuda.Device(d))
                stack.enter_context(cp.cuda.Stream(non_blocking=True))
            parts = []
            for d, x in zip(order, (a, b)):
                with cp.cuda.Device(d):
                    parts.append((d, cp.asarray(x), cp.empty(2 * n, dtype="i4")))
            result = merge._pair(parts, dtype, unit)
            np.testing.assert_array_equal(result, np.minimum(a, b))
            assert result.flags.c_contiguous and result.dtype == dtype
        yield dict(
            devices=order,
            dtype=dtype,
            unit=unit,
            kind=kind,
            n=n,
            sha256=hashlib.sha256(result).hexdigest(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs=2, required=True)
    ids = tuple(parser.parse_args().devices)
    if min(ids) < 0 or ids[0] == ids[1]:
        parser.error("Select two distinct logical devices")
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for record in small(ids):
        print(json.dumps(record, allow_nan=False), flush=True)
