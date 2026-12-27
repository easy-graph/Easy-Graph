"""CPU checks of the independent references and CUDA receipt validation."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.gpu import verify_paired_snapshot
from scripts.gpu import verify_queue_spill

from easygraph.gpu import Run
from easygraph.gpu import StepResult
from easygraph.gpu import _prepared_graph


@pytest.mark.parametrize("directed", [False, True])
def test_fractional_triangle_and_isolate(directed):
    nx = pytest.importorskip("networkx")
    from scripts.gpu import verify_operators

    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 0.125), (1, 2, 0.125), (2, 0, 0.125)])
    graph.add_node(3)
    scores = verify_operators.structural(graph, [2, 3, 0, 1], "weight")
    # Each contact has probability 1/2 and indirect contribution 1/4.
    np.testing.assert_array_equal(scores["constraint"], [9 / 8, np.nan, 9 / 8, 9 / 8])
    np.testing.assert_array_equal(scores["effective_size"], [1, np.nan, 1, 1])
    np.testing.assert_array_equal(scores["efficiency"], [4, np.nan, 4, 4])
    np.testing.assert_array_equal(scores["hierarchy"], np.zeros(4))


@pytest.mark.parametrize("extra", [0, 32, 33])
def test_spill_requires_the_second_edge_tile(extra):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    row, col, cost, frontier = verify_queue_spill.star(384, extra)
    graph = csr_matrix((cost, col, row), shape=(385, 385))
    assert graph.has_canonical_format and frontier == 3 * 187
    verify_queue_spill.check_distances(dijkstra(graph, indices=0), 0)
    verify_queue_spill.check_distances(dijkstra(graph, indices=384), 384)
    # Keep the entire source row but omit later tiles from the distance-2 bin.
    src = np.repeat(np.arange(385), np.diff(row))
    keep = (src == 0) | (np.arange(len(col)) - row[src] < 64)
    partial = csr_matrix((cost[keep], (src[keep], col[keep])), shape=graph.shape)
    wrong = dijkstra(partial, indices=0)
    np.testing.assert_array_equal(wrong[128::128], 16)
    with pytest.raises(AssertionError):
        verify_queue_spill.check_distances(wrong, 0)


@pytest.mark.parametrize("devices", [(0, 1), (1, 0)])
@pytest.mark.parametrize("route", ["peer", "host"])
def test_paired_traversal_accounting(devices, route, monkeypatch):
    hops = np.arange(65573, dtype="i4")
    peer = route == "peer"
    bfs = StepResult(
        "bfs",
        0,
        0,
        hops,
        1.0,
        "cooperative",
        devices,
        0,
        solver="paired_device_csr",
        peer_payload_bytes=hops.nbytes if peer else 0,
        staged_payload_bytes=0,
    )
    wcc = replace(
        bfs,
        operation="wcc",
        peer_payload_bytes=16 if peer else None,
        staged_payload_bytes=0 if peer else 32,
    )
    sssp = replace(
        bfs,
        operation="sssp",
        shared_with="bfs",
        value=hops[None, :].astype(float),
        peer_payload_bytes=None,
        staged_payload_bytes=None,
    )

    def check(path, shared):
        run = Run((wcc, path, shared), 3.0, {})
        return verify_paired_snapshot.check_run(run, devices, require_peer=peer)

    kind, totals = check(bfs, sssp)
    assert kind == route and totals["bfs.peer_payload_bytes"] == (262292 if peer else 0)
    with pytest.raises(AssertionError):
        check(replace(bfs, peer_payload_bytes=0 if peer else hops.nbytes), sssp)
    with pytest.raises(AssertionError):
        check(replace(bfs, staged_payload_bytes=hops.nbytes), sssp)
    with pytest.raises(AssertionError):
        check(bfs, replace(sssp, staged_payload_bytes=0))
    missing = replace(bfs, peer_payload_bytes=None, staged_payload_bytes=None)
    pair = SimpleNamespace()
    monkeypatch.setattr(
        _prepared_graph, "_native", lambda: SimpleNamespace(_CompactPair=pair)
    )
    assert check(missing, sssp)[0] == route
    pair._device_allocations = ()
    with pytest.raises(AssertionError):
        check(missing, sssp)


def test_four_device_matrix_references(monkeypatch):
    from scripts.gpu import verify_output_budget

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    graph, matrix = verify_output_budget.graph(65537)
    sizes = {}
    for name, task, reference, pinned in verify_output_budget.output_cases(matrix, 4):
        if name in ("matrix", "matrix_full"):
            (step,) = graph.run(task, source=0).steps
            assert not step.devices
            np.testing.assert_array_equal(step.value, reference)
            sizes[len(step.value)] = pinned
    assert sizes == {3: 0, 4: 4 * len(graph) * 8}


def test_lease_detects_swapped_equal_length_partitions(monkeypatch):
    folder = Path(__file__).resolve().parents[2] / "scripts" / "gpu"
    monkeypatch.syspath_prepend(str(folder))
    from verify_rank_placement import checked_views

    columns = (np.array([1.5, 2.5]), np.array([2.5, 1.5]))
    base = SimpleNamespace(partition_array=lambda rank, name: columns[rank])
    rows = [
        dict(device_id=device, algorithm=op, values=columns[1 - device])
        for device in (0, 1)
        for op in ("pr", "sssp")
    ]
    checked_views(rows, base, (1, 0))
    with pytest.raises(AssertionError):
        checked_views(rows, base, (0, 1))
