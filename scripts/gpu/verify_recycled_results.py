"""Check compact output ownership on one or two allocated GPUs in a fresh process.

Only the small integer graph description and input vectors are shared.
Mutating every answer, keeping slices and dropping the reader must not
change any other answer. Use --require-reuse on a Linux build supporting
private output mappings to also check the recycling counters and addresses.
"""
import argparse
import gc
import json

import numpy as np


def check(extension, devices, *, require_reuse=False, require_registration=False):
    count = 1 << 22
    ptr = np.arange(count + 1, dtype=np.int32)
    cols = np.arange(count, dtype=np.int32)
    cost = np.ones(count, dtype=np.uint8)
    idle = extension._recyclable_output_bytes
    registered = extension._registered_output_bytes
    assert idle() == registered() == 0
    paired = len(devices) == 2
    if paired:
        reader = extension._CompactPair(*devices, ptr, cols, None, True, False)
    else:
        reader = extension._compact_snapshot(*devices, ptr, cols, cost, True, False)

    def request(op):
        if op == "pr":
            if paired:
                x, steps, _ = reader._rank_exchange(0.85, 1.0e-7, 12)
            else:
                x, steps, _ = reader._rank_steps(0.85, 1.0e-7, 12, False)
            assert 0 < steps <= 12 and x.dtype == np.float64
            assert np.max(np.abs(x - 1.0 / count)) < 1.0e-16
        else:
            x = reader.query(op, 0, op == "sssp")[0]
            assert x[0] == 0
            if op == "bfs":
                assert x.dtype == np.int32 and (x[1:] == -1).all()
            else:
                assert x.dtype == np.float64 and np.isposinf(x[1:]).all()
        assert x.shape == (count,) and x.flags.c_contiguous and x.flags.writeable
        return x

    history = []
    for op in ("pr",) if paired else ("bfs", "sssp", "pr"):
        # Discard any slot left by an earlier operation, then keep a
        # strided view alive. Neither the same reader nor another Python
        # object may overwrite that view in the next request.
        first = request(op)
        address = first.ctypes.data
        first.fill(17)
        saved = first[1::11]
        size = first.nbytes
        del first
        gc.collect()
        assert idle() == 0
        second = request(op)
        assert not np.shares_memory(saved, second)
        assert second.ctypes.data != address and (saved == 17).all()
        second.fill(-37)
        del saved
        gc.collect()
        available = idle()
        assert available in (0, size)
        if require_reuse:
            assert available == size
        third = request(op)
        if available:
            assert third.ctypes.data == address
        active = registered()
        # Portable registration can pin a reused slot for both devices.
        assert active in (0, size)
        if require_registration:
            assert available == active == size
        assert idle() == 0 and (second == -37).all()
        assert not np.shares_memory(third, second)
        third.fill(9)
        del third
        history.append((second[::23], op, size, available, active))
        del second
    # A memoryview also keeps the capsule alive. Its weak link must
    # not retain device allocations or an idle slot after the reader dies.
    current = request("pr")
    current.fill(42)
    kept = memoryview(current)
    del current
    reader = None
    gc.collect()
    assert idle() == registered() == 0
    assert (np.asarray(kept) == 42).all()
    del kept
    for view, op, nbytes, reused, active in history:
        assert (view == -37).all()
        yield dict(
            devices=devices,
            operation=op,
            bytes=nbytes,
            recycled_bytes=reused,
            registered_bytes=active,
        )
    del view
    history.clear()
    gc.collect()
    assert idle() == registered() == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0", help="one or two allocated CUDA IDs")
    parser.add_argument("--require-reuse", action="store_true")
    parser.add_argument("--require-registration", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions must be enabled")
    try:
        devices = tuple(map(int, args.devices.split(",")))
    except ValueError:
        parser.error("pass comma-separated device indices")
    if (
        len(devices) not in (1, 2)
        or len(devices) != len(set(devices))
        or min(devices) < 0
    ):
        parser.error("pass one or two different nonnegative device indices")
    import cpp_easygraph

    for row in check(
        cpp_easygraph,
        devices,
        require_reuse=args.require_reuse,
        require_registration=args.require_registration,
    ):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
