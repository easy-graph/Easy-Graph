"""Exercise the private CUDA copy used by eg.gpu.run_csr in a fresh process.

Use only allocated devices. Requires a matching native CUDA build and SciPy.
"""

if not __debug__:
    raise RuntimeError("Verification requires assertions (no -O or PYTHONOPTIMIZE)")

import argparse
import json
import sys

import cpp_easygraph as cpp
import numpy as np

from scipy.sparse import csr_matrix
from verify_compact_workflow import reference

import easygraph as eg


def malformed(device):
    """Each case must fail before a kernel can follow an unchecked index."""
    bad = [
        ([1, 1, 2], [1, 0], None),
        ([0, -1, 2], [1, 0], None),
        ([0, 3, 2], [1, 0], None),
        ([0, 1, 1], [1, 0], None),
        ([0, 1, 2], [1, 2], None),
        ([0, 1, 2], [-1, 0], None),
        ([0, 2, 2], [1, 0], None),
        ([0, 2, 2], [1, 1], None),
        ([0, 1, 1], [1], None),
        ([0, 0, 1], [0], None),
        ([0, 1, 2], [1, 0], [0, 2]),
        ([0, 1, 1, 2], [1, 1], None),
        ([0, 1, 1, 2], [2, 1], None),
    ]
    for row, col, w in bad:
        try:
            eg.gpu.run_csr(
                np.asarray(row, dtype="i4"),
                np.asarray(col, dtype="i4"),
                "bfs",
                source=0,
                devices=[device],
                directed=False,
                weights=None if w is None else np.asarray(w, dtype="u1"),
            )
        except ValueError as e:
            messages = ("symmetric", "matching reverse", "compact offsets", "sorted")
            if not any(s in str(e) for s in messages):
                raise
        else:
            raise AssertionError((row, col, w))
    return len(bad)


def sample(n, directed):
    rng = np.random.default_rng(71 + n)
    a, b = rng.integers(n, size=(2, 4 * n), dtype=np.int32)
    a[::3] = 0
    if not directed:
        a, b = np.r_[a, b], np.r_[b, a]
    graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    graph.sort_indices()
    left, right = graph.nonzero()
    w = ((left + right) * 119 % 256).astype(np.uint8)
    return graph.indptr, graph.indices, w


def workflow(device, n, directed):
    row, col, w = sample(n, directed)
    source = n // 2
    bfs, sssp, wcc, walk = reference(row, col, w, source)
    rank, _ = walk(0.85, 200, 1e-6)
    expected = {"bfs": bfs, "sssp": sssp[None, :], "wcc": wcc, "pr": rank}
    inputs = [x.copy() for x in (row, col, w)]
    run = eg.gpu.run_csr(
        row, col, "w1", weights=w, source=source, directed=directed, devices=[device]
    )
    assert len(run.steps) == 8 and run.cache["transient_csr_bytes"] > 0
    for step in run.steps:
        assert step.solver == "verified_device_csr" and step.devices == (device,)
        if step.operation == "pr":
            assert np.abs(step.value - rank).sum() < 1.0e-10
        else:
            np.testing.assert_array_equal(step.value, expected[step.operation])
    for i in range(4):
        x, y = run.steps[i].value, run.steps[i + 4].value
        np.testing.assert_array_equal(x, y)
        assert not np.shares_memory(x, y)
    for original, current in zip(inputs, (row, col, w)):
        np.testing.assert_array_equal(original, current)
    # Make a private copy and change the host values only after construction.
    handle = cpp._compact_snapshot(device, row, col, w, True, directed)
    row.fill(0)
    col.fill(-1)
    w.fill(0)
    out, _ = handle.query("sssp", source=source, weighted=True)
    np.testing.assert_array_equal(out, expected["sssp"][0])


def reversible(device, shape):
    """Check the fixed-point residual and an explicit two-sweep request."""
    n = (1 << 17) + 3
    i = np.arange(n, dtype=np.int32)
    if shape == "hub":
        a, b = i[1:], np.zeros(n - 1, dtype=np.int32)
    elif shape == "isolated":
        a, b = i[5:], i[4:-1]
    else:
        rng = np.random.default_rng(319)
        a = np.r_[i, i.repeat(5)]
        b = np.r_[(i + 1) % n, rng.integers(n, size=5 * n, dtype=np.int32)]
    mat = csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    mat.data.fill(1.0)
    mat.sort_indices()
    r, c = mat.indptr, mat.indices
    degree = np.diff(r)
    nz = np.flatnonzero(degree)
    ld = np.longdouble

    def step(values):
        alpha = ld(0.85)
        per_arc = values.astype(ld) / np.maximum(1, degree)
        pull = np.zeros(n, dtype=ld)
        pull[nz] = np.add.reduceat(per_arc[c], r[nz])
        base = 1 - alpha + alpha * values[degree == 0].sum(dtype=ld)
        return base / n + alpha * pull

    sequence = [("pr", {"tol": 1.0e-9 / n, "max_iter": k}) for k in (2, 1000)]
    run = eg.gpu.run_csr(r, c, sequence, directed=False, devices=[device])
    first, last = run.steps
    assert first.rank_sweeps == 2 and last.rank_sweeps <= 1000
    assert all(t.solver == "verified_device_csr" for t in run.steps)
    start = np.full(n, 1 / ld(n), dtype=ld)
    limited = float(np.abs(step(step(start)) - first.value).sum())
    residual = float(np.abs(step(last.value) - last.value).sum())
    assert limited < 2e-13 and residual < 1e-9, (shape, limited, residual)
    assert np.min(last.value) >= 0 and abs(last.value.sum() - 1.0) < 1e-10
    return {"shape": shape, "residual": residual, "two_sweeps": limited}


def automatic(allowed):
    """Auto placement may use only the caller's already allocated cards."""
    import gc
    import tempfile
    import weakref

    from pathlib import Path

    visible = {d.id for d in eg.gpu.info().devices if d.supported}
    if not visible or not visible <= set(allowed):
        raise ValueError("Mask unallocated cards before automatic placement checks")
    row, col, w = sample(16483, directed=True)
    bfs = reference(row, col, w, 0)[0]
    cases = []
    with tempfile.TemporaryDirectory() as directory:
        for i, arr in enumerate((row, col, w)):
            arr.tofile(Path(directory) / str(i))
        for mode in ("automatic", "fixed_count"):
            arrays = [
                np.memmap(Path(directory) / str(i), dtype=dtype, mode="r")
                for i, dtype in enumerate(("i4", "i4", "u1"))
            ]
            refs = [weakref.ref(array) for array in arrays]
            options = {} if mode == "automatic" else {"count": 1}
            run = eg.gpu.run_csr(
                arrays[0],
                arrays[1],
                ["bfs", "sssp", "bfs"],
                weights=arrays[2],
                source=0,
                **options,
            )
            del arrays
            gc.collect()
            assert all(ref() is None for ref in refs)
            assert run.cache["transient_csr_bytes"] > 0 and run.cache["bytes"] == 0
            selected = run.steps[0].devices
            assert len(selected) == 1 and selected[0] in visible
            assert all(
                x.solver == "verified_device_csr"
                and x.placement == mode
                and x.devices == selected
                for x in run.steps
            )
            np.testing.assert_array_equal(run.steps[0].value, bfs)
            np.testing.assert_array_equal(run.last("bfs"), bfs)
            np.testing.assert_array_equal(
                run.last("sssp")[0], reference(row, col, w, 0)[1]
            )
            cases.append({"mode": mode, "device": selected[0]})
    return cases


def edit_sequence(device, n, directed):
    """Only the next weighted reader needs patched costs. Earlier results survive."""
    targets = np.arange(1, n, dtype=np.int32)
    row = np.full(n + 1, n - 1, dtype=np.int32)
    row[0] = 0
    if not directed:
        row[1:] += np.arange(n, dtype=np.int32)
        targets = np.r_[targets, np.zeros(n - 1, dtype=np.int32)]
    costs = np.full(len(targets), 9, dtype=np.uint8)
    graph = eg.gpu.from_csr(row, targets, costs, directed=directed)
    before = np.full(n, 9.0)
    before[0] = 0.0
    later = before.copy()
    later[1:3] = [3.0, 0.0]
    final = later.copy()
    final[1 : n // 3] = 5.0
    solver = "verified_device_csr" if n > (1 << 18) else "compiled_csr"
    with eg.gpu.use(devices=[device]):
        first = graph.run(["bfs", "sssp", "wcc"], source=0)
        assert all(t.solver == solver and t.devices == (device,) for t in first.steps)
        assert first.cache["views"] == first.cache["misses"] == 1
        base = first.cache["prepared_bytes"]
        assert base > 0
        graph.update_weights([(0, 1, 7), (0, 2, 0)])
        graph.update_weights([(0, 1, 3)])
        topology = graph.run("bfs", source=0)
        np.testing.assert_array_equal(first.last("bfs"), topology.last("bfs"))
        assert topology.cache["weight_patches"] == 0
        second = graph.run("sssp", source=0)
        count = 2 if directed else 4
        assert second.cache["patched_elements"] == count
        assert second.cache["patch_bytes"] == 5 * count
        graph.update_weights((0, i, 5) for i in range(1, n // 3))
        third = graph.run("sssp", source=0)
        info = third.cache
        assert info["misses"] == 1 and info["weight_patches"] == 2
        assert info["prepared_bytes"] == base == info["bytes"]
        assert info["patch_bytes"] == 5 * count + len(targets)
        assert info["patched_elements"] == count + len(targets)
    for result, reference_value in zip((first, second, third), (before, later, final)):
        np.testing.assert_array_equal(result.last("sssp")[0], reference_value)
    return {
        "nodes": n,
        "directed": directed,
        "patch": 5 * count,
        "reload": len(targets),
        "allocation": base,
    }


def large_cost_edits(device):
    """Change only the first four-node clique of a retained byte-cost graph."""
    n = (1 << 21) + 4
    row = np.arange(n + 1, dtype=np.int32) * 4
    start = np.arange(n, dtype=np.int32) & ~3
    col = (start[:, None] + np.arange(4, dtype=np.int32)).ravel()
    costs = np.ones(4 * n, dtype=np.uint8)
    graph = eg.gpu.from_csr(row, col, costs, directed=True)
    size = row.nbytes + col.nbytes + costs.nbytes

    def read(patched):
        run = graph.run("sssp", source=0)
        (step,) = run.steps
        assert step.solver == "verified_device_csr" and step.devices == (device,)
        assert step.new_input_bytes == (0 if patched else size)
        assert step.reused_input_bytes == (size if patched else 0)
        assert run.cache["patched_elements"] == patched
        assert run.cache["patch_bytes"] == 5 * patched
        result = run.last("sssp")
        assert result.shape == (1, n) and np.isposinf(result[0, 4:]).all()
        return result[0, :4]

    with eg.gpu.use(devices=[device]):
        first = read(0)
        graph.update_weights([(0, 1, 5), (0, 1, 17)])
        detour = read(1)
        graph.update_weights([(0, 2, 0), (0, 3, 0)])
        np.testing.assert_array_equal(read(3), [0, 1, 0, 0])
        graph.update_weights([(0, 1, 1), (0, 2, 1), (0, 3, 1)])
        restored = read(6)
    np.testing.assert_array_equal(first, [0, 1, 1, 1])
    np.testing.assert_array_equal(detour, [0, 2, 1, 1])
    np.testing.assert_array_equal(restored, first)
    assert (costs == 1).all()
    return {"nodes": n, "arcs": len(col), "initial": size, "patch": 30}


def long_rows(device):
    """Exercise both sides of the tile threshold, including a dangling hub."""
    n = (1 << 16) + 1
    i = np.arange(n - 1, dtype=np.int32)
    a = np.r_[i, i[:2049], i[:2048], i[:2047], i[:65], i[:64]]
    b = np.repeat(
        np.arange(n - 1, n - 7, -1, dtype=np.int32), [n - 1, 2049, 2048, 2047, 65, 64]
    )
    mat = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    mat.sort_indices()
    r, c = mat.indptr, mat.indices
    jobs = [("pr", {"tol": 1e-10 / n, "max_iter": 1000})] * 2
    y = eg.gpu.run_csr(r, c, jobs, directed=True, devices=[device])
    assert all(t.solver == "verified_device_csr" for t in y.steps)
    first, last = [step.value for step in y.steps]
    np.testing.assert_array_equal(first, last)
    tr = mat.T.tocsr()
    degree = np.diff(r)
    value = np.longdouble
    alpha = value(0.85)
    fraction = last.astype(value) / np.maximum(degree, 1)
    reference_value = np.full(n, (1 - alpha + alpha * last[-1]) / n, dtype=value)
    nonempty = np.flatnonzero(np.diff(tr.indptr))
    reference_value[nonempty] += alpha * np.add.reduceat(
        fraction[tr.indices], tr.indptr[nonempty]
    )
    residual = float(np.abs(reference_value - last).sum())
    assert residual < 1e-10 and last.min() >= 0 and abs(last.sum() - 1) < 1e-12
    return residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--automatic",
        action="store_true",
        help="Also verify automatic selection if all visible cards are allocated",
    )
    args = parser.parse_args()
    if len(set(args.devices)) != len(args.devices) or min(args.devices) < 0:
        parser.error("Provide distinct nonnegative logical device IDs")
    if args.automatic:
        print(json.dumps({"placement": automatic(args.devices)}), flush=True)
    for device in args.devices:
        rejected = malformed(device)
        count = 0
        for n in (1, 2, 3, 31, 33, 129, 2049, 8193, 65537):
            for directed in (False, True):
                workflow(device, n, directed)
                count += 1
        ranks = [reversible(device, shape) for shape in ("hub", "isolated", "random")]
        edits = [
            edit_sequence(device, n, d)
            for n in (257, (1 << 18) + 3)
            for d in (True, False)
        ]
        large = large_cost_edits(device)
        tile_error = long_rows(device)
        assert "cupy" not in sys.modules
        print(
            json.dumps(
                {
                    "device": device,
                    "edits": edits,
                    "large_cost_edits": large,
                    "long_rows": tile_error,
                    "workflows": count,
                    "declined": rejected,
                    "ranks": ranks,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
