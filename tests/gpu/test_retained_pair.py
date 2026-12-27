"""A retained device pair has two separate charges and one lifetime."""

import os
import subprocess
import sys

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _prepared_graph
from easygraph.gpu._retained_views import DeviceViews


@pytest.mark.parametrize("policy", ["lru", "demand", "closure", "closure_refault"])
def test_pair_eviction_must_release_enough_on_the_constrained_card(policy):
    cache = DeviceViews(200)
    cache.policy = policy
    cache.automatic_limits = {0: 100, 1: 40}
    # Pointers may be identical on separate devices.
    pair = SimpleNamespace(_device_allocations=((8, 84), (8, 4)))
    key = object()
    cache.get(key, None, (0, 1), ("compiled.csr", False), lambda: pair)
    assert cache.bytes == 88 and cache.device_bytes == {0: 84, 1: 4}
    one = SimpleNamespace(_device_allocation=(12, 35))
    cache.get(key, None, 1, "other", lambda: one)
    if policy != "lru":
        assert set(cache._victims(1, 28)) == {(key, None, 1, "other")}
    with cache.request():
        assert cache.borrow_compiled(key, (0, 1), reverse=False, weighted=False) is pair
        assert cache.borrow_compiled(key, (1, 0), reverse=False, weighted=False) is None
        cache.automatic_limits[0] = 80
        cache._trim()
        assert cache.bytes == 123
    assert cache.device_bytes[0] == 0 and cache.device_bytes[1] == 35
    assert cache.bytes == 35 and cache.released_bytes == 88
    assert not cache.active and cache.references == {(1, 12): 1}


@pytest.mark.parametrize("devices", [(1, 0), (0, 1)])
def test_pair_over_one_limit_is_transient(devices):
    cache = DeviceViews(4096)
    cache.automatic_limits = {devices[0]: 768, devices[1]: 256}
    pair = SimpleNamespace(_device_allocations=((100, 512), (124, 257)))
    key = object()
    assert cache.get(key, None, devices, "path", lambda: pair) is pair
    assert cache.bytes == 0 and not cache.references and not cache.entries


def test_invalid_pair_does_not_become_resident():
    cache = DeviceViews(1024)
    wrong = SimpleNamespace(_device_allocations=((9, 7),))
    with pytest.raises(ValueError, match="one allocation"):
        cache.get(object(), None, (0, 1), "path", lambda: wrong)
    assert cache.prepared_bytes == 0 and not cache.references


def test_failed_pair_patch_retires_both_copies():
    cache = DeviceViews(4096)
    pair = SimpleNamespace(
        _device_allocations=((100, 64), (120, 64)), _update_shape=(8, 24)
    )
    key = object()
    cache.get(key, "weight", (0, 1), ("compiled.csr", False), lambda: pair)
    cache.invalidate_weights(
        key, {"weight"}, {"weight": np.array([1], "i4")}, byte_rank=True
    )

    def failed(entry, changes):
        assert entry is pair and len(changes) == 1
        raise RuntimeError("second copy failed")

    with cache.request(), pytest.raises(RuntimeError, match="second copy"):
        cache.borrow_compiled(key, (0, 1), reverse=False, weighted=True, patch=failed)
    assert cache.bytes == 0 and not any(cache.device_bytes.values())
    assert not cache.entries and not cache.references and not cache.pending


def _public_pair(order, case):
    # Public paired dispatch requires CuPy to be discoverable but not imported.
    source = Path(__file__).resolve()
    path = os.pathsep.join(map(str, sys.path))
    result = subprocess.run(
        [sys.executable, "-B", str(source), eg.__file__, case, *map(str, order)],
        env=dict(os.environ, PYTHONPATH=path, PYTHONOPTIMIZE="0"),
        capture_output=True,
        text=True,
        timeout=90,
    )
    if result.returncode == 77:
        pytest.skip(result.stdout.strip())
    assert result.returncode == 0, result.stdout + result.stderr


def _check_public_pair(order, case):
    assert "cupy" not in sys.modules
    if find_spec("cupy") is None:
        pytest.skip("public dispatch requires CuPy on the import path")

    native = _prepared_graph._native()
    pair = getattr(native, "_CompactPair", None)
    if not hasattr(pair, "_device_allocations") or not all(
        hasattr(native, name)
        for name in ("_CompactWorkflow", "_compact_snapshot", "_compact_pair_bytes")
    ):
        pytest.skip("requires a CUDA build with paired allocation accounting")
    if case != "bfs" and not all(
        hasattr(pair, name) for name in ("_update_shape", "_update_costs")
    ):
        pytest.skip("requires paired weight updates")
    if native._compact_pair_bytes(*order) < 256 << 20:
        pytest.skip("requires two available CUDA devices")
    if case == "updates":
        _updates(order)
    else:
        assert case in ("sssp", "bfs")
        _paths(order, case == "sssp")


def _run_pair(graph, order, op, source, generation):
    result = graph.run(op, source=source)
    (step,) = result.steps
    assert step.operation == op and step.placement == "explicit"
    assert step.backend == "cooperative" and step.solver == "paired_device_csr"
    assert step.devices == order and step.generation == generation
    assert step.value.shape == ((1, len(graph)) if op == "sssp" else (len(graph),))
    assert step.value.dtype == (np.float64 if op == "sssp" else np.int32)
    return result


@pytest.mark.gpu
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_paired_updates_wait_for_a_weight_reader(order):
    _public_pair(order, "updates")


def _updates(order):
    n = 97
    offsets = np.full(n + 1, n - 1, "i4")
    offsets[0] = 0
    neighbors = np.arange(1, n, dtype="i4")
    costs = np.full(n - 1, 2, "u1")
    graph = eg.gpu.from_csr(offsets, neighbors, costs)
    with eg.gpu.use(devices=order):
        original = _run_pair(graph, order, "sssp", 0, 0)
        before = original.last("sssp").ravel()
        for generation, w in enumerate((200, 0), 1):
            graph.update_weights([(0, 1, w), (0, n - 1, 255)])
            hops = _run_pair(graph, order, "bfs", 0, generation)
            assert hops.cache["patch_bytes"] == 0
            np.testing.assert_array_equal(hops.last("bfs").ravel()[1:], 1)

        sparse = _run_pair(graph, order, "sssp", 0, 2)
        assert sparse.cache["patched_elements"] == 4
        assert sparse.cache["patch_bytes"] == 20
        assert not sparse.steps[0].new_input_bytes
        after = sparse.last("sssp").ravel()
        graph.update_weights([(0, i, 3) for i in range(1, n)])
        full = _run_pair(graph, order, "sssp", 0, 3)
        assert not full.steps[0].new_input_bytes
        assert full.cache["patch_bytes"] == 20 + 2 * len(costs)
        assert full.cache["bytes"] == original.cache["bytes"]
        np.testing.assert_array_equal(full.last("sssp").ravel()[1:], 3)
    np.testing.assert_array_equal(before[1:], 2)
    np.testing.assert_array_equal(after[1:-1], [0] + [2] * (n - 3))
    assert after[-1] == 255


def _paths(order, weighted):
    r = np.array([0, 2, 3, 3, 3], "i4")
    c = np.array([1, 2, 2], "i4")
    w = np.array([0, 8, 0], "u1")
    graph = eg.gpu.from_csr(r, c, w)
    op = "sssp" if weighted else "bfs"
    expected = [0, 0, 0, np.inf] if weighted else [0, 1, 1, -1]
    logical = 2 * (r.nbytes + c.nbytes + (w.nbytes if weighted else 0))
    with eg.gpu.use(devices=order):
        first = _run_pair(graph, order, op, 0, 0)
        before = first.last(op)
        assert first.steps[0].new_input_bytes == logical
        assert not first.steps[0].reused_input_bytes
        assert first.cache["views"] == 1
        amounts = first.cache["device_bytes"]
        assert all(amounts[d] > 0 for d in order)
        assert sum(amounts.values()) == first.cache["bytes"]
        again = _run_pair(graph, order, op, 0, 0)
        assert again.steps[0].reused_input_bytes == logical and again.cache["hits"] == 1
        assert not np.shares_memory(before, again.last(op))
        np.testing.assert_array_equal(again.last(op).ravel(), expected)
        other = _run_pair(graph, order, op, 1, 0)
        assert other.steps[0].reused_input_bytes == logical
        np.testing.assert_array_equal(
            other.last(op).ravel(),
            [np.inf, 0, 0, np.inf] if weighted else [-1, 0, 1, -1],
        )
        graph.update_weights([(0, 1, 10)])
        changed = _run_pair(graph, order, op, 0, 1)
        assert changed.steps[0].reused_input_bytes == logical
        if weighted:
            # A three-byte column is cheaper to send than one indexed edit.
            assert changed.cache["patch_bytes"] == 2 * len(w)
            np.testing.assert_array_equal(changed.last(op).ravel(), [0, 10, 8, np.inf])
        else:
            assert changed.cache["patch_bytes"] == 0
            np.testing.assert_array_equal(changed.last(op), expected)
        assert changed.cache["views"] == 1
    np.testing.assert_array_equal(before.ravel(), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.parametrize("weighted", [False, True])
def test_pair_cuda_reuse_after_an_edit(order, weighted):
    _public_pair(order, "sssp" if weighted else "bfs")


@pytest.mark.gpu
@pytest.mark.parametrize("weighted", [False, True])
def test_recycled_pair_does_not_overwrite_live_results(weighted):
    from concurrent.futures import ThreadPoolExecutor

    native = _prepared_graph._native()
    if not hasattr(getattr(native, "_CompactPair", None), "_device_allocations"):
        pytest.skip("needs paired CUDA snapshots")
    if native._compact_pair_bytes(1, 0) < 768 << 20:
        pytest.skip("needs two CUDA devices with room for the layout")
    # Force a large result in either dtype on devices without peer access.
    n = (1 << (21 if weighted else 22)) + 3
    r = np.full(n + 1, 3, "i4")
    r[:2] = [0, 2]
    col = np.array([1, 2, 2], "i4")
    cost = np.array([2, 10, 6], "u1") if weighted else None
    op = "sssp" if weighted else "bfs"
    before = native._registered_output_bytes()
    idle = native._recyclable_output_bytes()
    pair = native._CompactPair(1, 0, r, col, cost, False, True)

    def query(source):
        return pair.query(op, source, weighted)[0]

    def check(result, source):
        expected = (
            ([0, 2, 8] if weighted else [0, 1, 1])
            if source == 0
            else ([np.inf, 0, 6] if weighted else [-1, 0, 1])
        )
        np.testing.assert_array_equal(result[:3], expected)
        assert np.all(result[3:] == (np.inf if weighted else -1))

    check(query(0), 0)
    # In-place packets need no second result-sized host buffer.
    assert native._recyclable_output_bytes() <= idle + n * (8 if weighted else 4)
    first = query(1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        left, right = pool.map(query, (0, 1))
    check(query(0), 0)
    assert native._registered_output_bytes() <= 192 << 20
    assert native._recyclable_output_bytes() <= 384 << 20
    pair = None
    assert native._registered_output_bytes() == before
    assert native._recyclable_output_bytes() == idle
    check(first, 1)
    check(left, 0)
    check(right, 1)


@pytest.mark.gpu
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(
    "bits, sparse, extra",
    [(16, True, 9), (18, True, 9), (18, False, 129), (19, False, 9), (19, True, 257)],
)
def test_exchange_preserves_distances_at_and_above_the_marker(
    weighted, bits, sparse, extra
):
    native = _prepared_graph._native()
    if not hasattr(getattr(native, "_CompactPair", None), "_device_allocations"):
        pytest.skip("needs paired CUDA snapshots")
    if native._compact_pair_bytes(0, 1) < 512 << 20:
        pytest.skip("needs two CUDA devices")
    # A single first edge assigns the entire chain to card 1. Its answers
    # lie in the interval returned by card 0, including the marker itself.
    n = (1 << bits) + 3
    width = 2 if sparse else 1
    marker = (1 << (8 * width)) - 1
    cost = (255 if sparse else 15) if weighted else 1
    if sparse and not weighted:
        # A road-like chain that would overflow the narrow packet.
        k, extra = 530, 0
    else:
        k = marker // cost + extra - 1
    offsets = np.full(n + 1, k, "i4")
    offsets[:k] = np.arange(k)
    targets = np.arange(1, k + 1, dtype="i4")
    if not sparse:
        # Raise the mean degree using a disjoint, unreachable component.
        count = n - k - 1
        offsets[k + 1 :] = k + 5 * np.arange(count + 1)
        extra_rows = (np.arange(count)[:, None] + np.arange(1, 6)) % count
        extra_rows.sort(axis=1)
        targets = np.concatenate([targets, (extra_rows.ravel() + k + 1).astype("i4")])
    weights = np.full(len(targets), cost, "u1") if weighted else None
    pair = native._CompactPair(
        0, 1, offsets, targets, weights, False, True, exchange=bits == 18
    )
    output, _, staged, peer, *_ = pair.query(
        "sssp" if weighted else "bfs", 0, weighted, transport=True
    )
    np.testing.assert_array_equal(output[: k + 1], np.arange(k + 1) * cost)
    assert np.all(output[k + 1 :] == (np.inf if weighted else -1))

    if pair._linked:
        assert staged == 0 and peer == output.nbytes
        return
    assert peer == 0
    if bits == 16:
        # Small rows go straight to the host instead of crossing twice.
        assert staged == 0
        return
    spans = (n // 2, n - n // 2)
    words = sum((size * width + 3) // 4 for size in spans)
    download = words + sum(1 + 2 * (size // 1024) for size in spans)
    # Too many long distances leave the original arrays intact for a full read.
    upload = words + 2 * extra if extra <= spans[0] // 1024 else 0
    assert staged == 4 * (download + upload)


@pytest.mark.gpu
@pytest.mark.parametrize("paired", [False, True])
def test_sparse_windows_after_weight_and_topology_reads(paired):
    native = _prepared_graph._native()
    if not hasattr(getattr(native, "_CompactPair", None), "_update_shape"):
        pytest.skip("requires CUDA snapshots with weight updates")
    if paired:
        if native._compact_pair_bytes(0, 1) < 512 << 20:
            pytest.skip("requires two CUDA devices")
    elif native._compact_free_bytes(0) < 512 << 20:
        pytest.skip("requires one CUDA device")

    # Only the tree arcs lead away from the root. Five edges back to
    # ancestors every fourth row exhaust the optional packed-row spill.
    # Use an odd size to exercise alignment and a partial last block.
    n = (1 << 18) + 3
    child = np.arange(1, n, dtype="i4")
    parent = (child - 1) // 2
    level = np.floor(np.log2(np.arange(1, n + 1))).astype("i4")
    tail = np.arange(32, n, 4, dtype="i4")
    sources = np.concatenate([parent, np.repeat(tail, 5)])
    ancestors = ((tail[:, None] + 1) >> np.arange(1, 6)) - 1
    targets = np.concatenate([child, ancestors.ravel()]).astype("i4")
    order = np.lexsort((targets, sources))
    rows = np.empty(n + 1, dtype="i4")
    rows[0] = 0
    np.cumsum(np.bincount(sources, minlength=n), out=rows[1:])
    columns = targets[order]
    costs = np.full(len(columns), 16, dtype="u1")
    if paired:
        layout = native._CompactPair(1, 0, rows, columns, costs, False, True)
    else:
        layout = native._compact_snapshot(0, rows, columns, costs, False, True)

    def solve():
        return layout.query("sssp", 0, True)[0]

    first = solve()
    np.testing.assert_array_equal(first, level * 16)
    # Both root edges change. No other path can visit a lower level first.
    layout._update_costs(np.arange(2, dtype="i4"), np.zeros(2, dtype="u1"))
    np.testing.assert_array_equal(solve(), np.maximum(level - 1, 0) * 16)
    np.testing.assert_array_equal(layout.query("bfs", 0)[0], level)
    for cost in (255, 0, 15, 16):
        costs.fill(cost)
        layout._update_costs(None, costs)
        np.testing.assert_array_equal(solve(), level * cost)
    np.testing.assert_array_equal(first, level * 16)


if __name__ == "__main__":
    assert os.path.samefile(eg.__file__, sys.argv[1]), (eg.__file__, sys.argv[1])
    try:
        _check_public_pair(tuple(map(int, sys.argv[3:])), sys.argv[2])
    except pytest.skip.Exception as exc:
        print(exc)
        sys.exit(77)
