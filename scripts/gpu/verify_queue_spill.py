"""Check a bounded SSSP frontier larger than the vertex count.

Run explicitly on one allocated GPU. The default case allocates about 0.7 GiB
each on the host and device, plus the CUDA context. Use --boundaries to check
both sides of the dispatch thresholds as well.
"""

import argparse
import json

import numpy as np


def star(members, additional):
    # In each block of 128 leaves, 127 enter the distance-2 bin and
    # 60 of those need a second tile. The spill uses more than n slots.
    n = members + 1
    assert members % 128 == 0 and additional in (0, 32, 33)
    degree = np.empty(n, dtype="i4")
    degree[0] = members
    degree[1:] = np.tile(
        np.where(np.arange(64) < 30, 65, 1).astype("i4"), members // 64
    )
    if additional:
        degree[1 : 1 + additional] += 1
    row = np.empty(n + 1, dtype="i4")
    row[0] = 0
    np.cumsum(degree, dtype="i4", out=row[1:])
    count = int(row[-1])
    assert count == 32 * members + additional
    active = degree[1:].reshape(-1, 128)[:, :-1]
    full = int(np.sum((active + 63) // 64))
    assert n < full <= n + count // 64 <= 2 * n and full > 3 * n // 17
    col = np.empty(count, dtype="i4")
    col[:members] = np.arange(1, n, dtype="i4")
    # All non-source rows are local. Keys strictly increase inside a row.
    layout = []
    for i in range(128):
        num = 65 if i % 64 < 30 else 1
        layout.extend(range(num) if num > 1 else [i])
    row_template = np.asarray(layout, "i4")
    for q in range(128):
        at = q + 1
        num = degree[at]
        col[row[at] : row[at + 1]] = 1 + np.arange(num, dtype="i4") if num > 1 else at
    for first in range(128, members, 32768):
        end = min(members, first + 32768)
        view = col[row[first + 1] : row[end + 1]].reshape(-1, len(row_template))
        start = (np.arange(first, end, 128, dtype="i4") + 1).reshape(-1, 1)
        np.add(row_template, start, out=view)
    assert col[-1] == members
    cost = np.full(count, 2, dtype="u1")
    # Only edge 65 of leaf 66 can improve the block's last leaf from 16 to 4.
    col[row[66::128] + 64] = np.arange(128, n, 128, dtype="i4")
    cost[127:members:128] = 16
    return row, col, cost, full


def check_distances(out, source):
    assert out[source] == 0
    if source == 0:
        leaves = out[1:].reshape(-1, 128)
        assert np.all(leaves[:, :-1] == 2)
        assert np.all(leaves[:, -1] == 4), "Missing second-tile improvements"
    else:
        # The last leaf has only a self-loop.
        assert np.isposinf(out[:-1]).all()


def check(device, members, extra):
    import cpp_easygraph as cpp

    row, col, cost, frontier = star(members, extra)
    n, m = members + 1, len(col)
    view = cpp._compact_snapshot(device, row, col, cost, False, True)

    # The dense queue borrows the output buffer. Above and below the
    # cutoff the old workspace bound should be sufficient.
    bits = (n + 31) // 32
    words = max(
        4 * n + 2,
        3 * n + 8,
        3 * n + 2 * (m // 64) + 3 + 2 * bits,
        4 * n + 18 + m // 256 + bits,
    )
    capacity = (((n + 1 + m) * 4 + (m + 7) // 8 * 8 + words * 4 + 7) // 8 + n) * 8
    actual = view._device_allocation[1]
    assert actual == capacity, (actual, capacity)
    for source in (0, members, 0):
        out, steps = view.query("sssp", weighted=True, source=source)
        assert out.shape == (n,) and out.dtype == np.float64 and steps == 0
        check_distances(out, source)
        out.fill(-7)
    return dict(vertices=n, edges=m, frontier=frontier, device_bytes=actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--boundaries", action="store_true")
    args = parser.parse_args()
    if not __debug__ or args.device < 0:
        parser.error("Use a nonnegative CUDA ordinal and enable assertions")
    import cpp_easygraph as cpp

    if not cpp._compact_cooperative(args.device):
        parser.error("a cooperative CUDA build and device are required")
    vertices = 1 << 22
    cases = [(vertices, 32)]
    if args.boundaries:
        cases.extend([(vertices - 128, 0), (vertices, 0), (vertices, 33)])
    print(json.dumps([check(args.device, n, extra) for n, extra in cases]))


if __name__ == "__main__":
    main()
