"""Numerical and allocation checks for native CUDA snapshots."""

from functools import partial

import numpy as np
import pytest

from easygraph.gpu import _prepared_graph


pytestmark = pytest.mark.gpu


def _reader(paired):
    native = _prepared_graph._native()
    if paired:
        if not hasattr(native, "_CompactPair") or not native._compact_pair_bytes(0, 1):
            pytest.skip("requires a cooperative CUDA pair")
        return partial(native._CompactPair, 0, 1, directed=True)
    if not hasattr(native, "_compact_snapshot") or not native._compact_cooperative(0):
        pytest.skip("requires a cooperative CUDA device")
    return partial(native._compact_snapshot, 0, directed=True)


@pytest.mark.parametrize("exchange", [False, True])
def test_paired_rank_stops_before_first_delta(exchange):
    build = _reader(True)
    # Exactly one group on each side crosses the cut. Three arcs per
    # vertex give a uniform fixed point, but 1/(3*n) rounds on the wire.
    q = 1 << 18
    n = 4 * q
    row = np.arange(n + 1, dtype="i4") * 3
    group = (np.arange(q, dtype="i4")[:, None] + np.arange(1, 4, dtype="i4")) % q
    group.sort(axis=1)
    col = np.concatenate([group + k * q for k in (2, 1, 0, 3)]).ravel()
    for changed in (False, True):
        if changed:
            # Each half now contributes 1/(2*n) to the first residual.
            col[3 * q + 2] += 1
            col[9 * q + 2] += 1
        pair = build(row, col, None, incoming=True, exchange=exchange)
        if exchange and not pair._linked:
            topology = _prepared_graph._native().cpp_egmgpu_probe_topology()
            peer = topology["peer_access"]
            if not (peer[0][1] and peer[1][0]):
                pytest.skip("no bidirectional peer access on this CUDA pair")
        assert bool(pair._linked) == exchange
        expected = (1 + np.bincount(col, minlength=n)) * (0.25 / n)
        options = dict(alpha=0.75, threshold=1e-6, limit=200, transport=True)
        exact, count, *_ = pair.query("pr", feedback=False, **options)
        scores, sweeps, staged, peer, delta, sent, saved = pair.query(
            "pr", feedback=True, **options
        )
        assert count == sweeps == 1
        assert staged == peer == delta == sent == saved == 0
        np.testing.assert_array_equal(exact, expected)
        np.testing.assert_array_equal(scores, expected)

    # Equality at the global threshold must continue, even though each
    # local residual is smaller. Check the FP64 result independently.
    options["threshold"] = 1.0 / n
    scores, sweeps, staged, peer, delta, sent, saved = pair.query(
        "pr", feedback=True, **options
    )
    assert 0 < delta <= sweeps - 2 and saved == 6 * (2 * q) * delta
    payload = 8 * (2 * q) * (sweeps - 1) - saved
    if pair._linked:
        assert exchange and peer == payload and staged == sent == 0
    else:
        tail = 8 * (2 * q) if sweeps < options["limit"] else 0
        assert peer == 0 and sent == payload + tail and staged == payload + sent
    updated = 0.25 / n + np.bincount(
        col, weights=np.repeat(scores * 0.25, 3), minlength=n
    )
    assert np.linalg.norm(updated - scores, 1) <= 1.0 / n


@pytest.mark.parametrize("paired", [False, True])
def test_dense_and_split_component_roots(paired):
    build = _reader(paired)
    n = 4096
    row = np.arange(n + 1, dtype="i4") * (n - 1)
    targets = np.tile(np.arange(n - 1, dtype="i4"), (n, 1))
    targets += targets >= np.arange(n, dtype="i4")[:, None]
    labels, _ = build(row, targets.ravel(), None, incoming=False).query("wcc")
    np.testing.assert_array_equal(labels, np.zeros(n, "i4"))

    # Both edge shards are needed to connect 4 -> 0 -> 6 -> 3 -> 1 -> 5.
    row = np.array([0, 1, 2, 2, 3, 4, 4, 5, 6, 6], "i4")
    col = np.array([6, 5, 1, 0, 3, 2], "i4")
    labels, _ = build(row, col, None, incoming=False).query("wcc")
    np.testing.assert_array_equal(labels, [0, 0, 2, 0, 0, 0, 0, 2, 8])


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("incoming", [False, True])
def test_short_rows_charge_only_the_column_before_weighted_queries(paired, incoming):
    build = _reader(paired)
    n = (1 << 18) + 1
    row = np.arange(n + 1, dtype="i4")
    col = row[1:].copy()
    col[7::8] -= 8
    col[-1] = n - 1
    costs = np.full(n, 15, dtype="u1")
    plain = build(row, col, None, incoming)
    layout = build(row, col, costs, incoming)
    before = layout._device_allocation
    extra = before[1] - plain._device_allocation[1]
    assert extra == (2 if paired else 1) * ((costs.nbytes + 7) // 8 * 8)
    hops, _ = layout.query("bfs")
    expected = np.full(n, -1, "i4")
    expected[:8] = np.arange(8)
    np.testing.assert_array_equal(hops, expected)
    first, _ = layout.query("sssp", weighted=True)
    layout._update_costs(np.array([0], "i4"), np.array([0], "u1"))
    second, _ = layout.query("sssp", weighted=True)
    if incoming:
        scores, _ = layout.query("pr", alpha=0.5, limit=1)
        np.testing.assert_array_equal(scores, np.full(n, 1.0 / n))
    assert layout._device_allocation == before
    np.testing.assert_array_equal(first, np.where(expected < 0, np.inf, 15 * expected))
    np.testing.assert_array_equal(second, np.where(expected > 0, first - 15, first))
    np.testing.assert_array_equal(hops, expected)
