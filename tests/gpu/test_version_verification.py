"""Offline checks for the native verification scripts' expected results."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.gpu import verify_version_storage as versions
from scripts.gpu import verify_workflows as workflows

import easygraph as eg


def ranges(*cuts):
    return [
        {"ownership": {"vertex_begin": lo, "vertex_end": hi}}
        for lo, hi in zip(cuts, cuts[1:])
    ]


@pytest.fixture(scope="module")
def csr():
    return versions.fixture()


def test_three_partial_pages(csr):
    ptr, columns, weights = csr
    parts = ranges(0, 21845, 43690, 65536)
    for indexed in (False, True):
        layout = versions.partitions(ptr, columns, parts, indexed)
        starts = [part.edges.start for part in layout]
        assert starts == [0, 349520, 699040]
        assert weights[starts[1]] == 6
        assert sum(part.index_bytes for part in layout) == (65568 if indexed else 0)


def test_native_commit_prefixes(csr, monkeypatch):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(getattr(cpp, "_EGMGPUPartitionCSR", None), "_column"):
        pytest.skip("requires native host partition slices")
    monkeypatch.setenv("EGGPU_HOST_SNAPSHOT_STORAGE", "shared")
    monkeypatch.setenv("EGGPU_HOST_SPARSE_WEIGHTS", "1")
    ptr, columns, weights = csr
    base = eg.gpu.from_csr(*csr).prepare(devices=(2, 1, 0))
    layout = versions.partitions(ptr, columns, base.document["partitions"], False)
    edits = [(0, 1, 3.0), (32769, 32770, 4.25), (65535, 19012, 7.6)]
    actual = cpp.cpp_egmgpu_commit_weights_memory(
        base._native, "v1", base.updates(edits)
    )
    expected = weights.copy()
    expected[[0, 524304, -3]] = [3.0, 4.25, 7.6]
    for rank, part in enumerate(layout):
        sample = actual["graph"].partition(rank)._column("weights", slice(0, 160))
        start = part.edges.start
        np.testing.assert_array_equal(sample, expected[start : start + 160])


def test_incoming_index_threshold_is_local():
    ptr = np.arange(1025) * 256
    columns = np.tile(np.arange(0, 1024, 4), 1024)
    # Both outgoing columns are 1 MiB. Move one destination across the cut.
    columns[128] = 509
    layout = versions.partitions(ptr, columns, ranges(0, 512, 1024), True)
    assert [p.index_bytes for p in layout] == [257 * 32, 0]
    changed = {128, 129}
    commit, rank, reload = versions.storage(
        layout, columns, changed, changed, True, "overlay", "lease_sparse"
    )
    assert commit["weight_overlay_bytes"] == 24
    assert rank["overlay_bytes"] == 24
    assert rank["overlay_encoded_bytes"] == 121  # one indexed column, one edit
    assert rank["incoming_detached_bytes"] == 0
    assert reload["materialized_bytes"] == 2 << 20


@pytest.mark.parametrize("digest", ["flat", "overlay"])
@pytest.mark.parametrize("route", ["lease_sparse", "persistent_full"])
def test_edited_columns_after_release(csr, digest, route):
    ptr, columns, _ = csr
    mib = 1 << 20
    last = len(columns) - 3
    first = {0, 524304, last}
    active = first | {524320, 524336, 524352, 524368}
    # In three partitions the two last outgoing columns and the two first
    # incoming columns differ by one 16-edge row.
    for cuts, copy_first, copy_last, materialized in (
        ((0, 65536), 0, 0, 8 * mib),
        ((0, 32768, 65536), 0, 0, 8 * mib),
        ((0, 21845, 43690, 65536), 8 * mib, 5592448, 5592320),
        ((0, 16384, 32768, 49152, 65536), 6 * mib, 4 * mib, 6 * mib),
    ):
        layout = versions.partitions(ptr, columns, ranges(*cuts), True)
        v1, _, _ = versions.storage(layout, columns, first, first, True, digest, route)
        v5, rank, reload = versions.storage(
            layout, columns, {524368, last}, active, True, digest, route
        )
        dense = digest == "flat" and copy_first > 0
        assert v1["copied_array_payload_bytes"] == (copy_first if dense else 0)
        assert v5["copied_array_payload_bytes"] == (copy_last if dense else 0)
        assert v1["weight_overlay_bytes"] == (0 if dense else 36)
        assert v5["weight_overlay_bytes"] == (0 if dense else 84)
        if len(layout) == 4 and digest == "overlay":
            assert (
                v1["weight_overlay_identity_columns"]
                == v5["weight_overlay_identity_columns"]
                == 3
            )
        assert rank["overlay_bytes"] == 84
        replay = len(layout) <= 2 and route == "lease_sparse"
        assert reload["base_and_full_bytes"] == 16 * mib
        assert reload["reload_base_bytes"] == (16 * mib if replay else 0)
        assert reload["all_patch_bytes"] == (168 if replay else 0)
        assert reload["materialized_bytes"] == (0 if replay else materialized)


def test_weighted_update_cannot_report_unit_paths():
    pairs = [workflows.case(True, True, i) for i in range(2)]
    hops = np.array([[0, 1, 1, 2] + [np.inf] * 4])
    step = eg.gpu.StepResult("sssp", 0, 0, hops, 0.0, "native", (0,), 1, solver="bfs")
    workflows.check_step("custom", 1, step, pairs, True)
    with pytest.raises(AssertionError):
        workflows.check_step("w2", 1, step, pairs, True)
    weighted = replace(step, solver="sssp")
    with pytest.raises(AssertionError):
        workflows.check_step("w2", 1, weighted, pairs, True)
    costs = np.array([[0, 1.25, 2.25, 4.25] + [np.inf] * 4])
    workflows.check_step("w2", 1, replace(weighted, value=costs), pairs, True)


def test_wrong_graph_with_matching_distances():
    pairs = [workflows.case(True, True, i) for i in range(3)]
    hops = np.array([0, 1, 1, 2, -1, -1, -1, -1], dtype=np.int32)
    step = eg.gpu.StepResult("bfs", 0, 0, hops, 0.0, "native", (0,), 0, solver="bfs")
    workflows.check_step("w3", 0, step, pairs, True)
    with pytest.raises(AssertionError):
        workflows.check_step("w3", 2, step, pairs, True)
    isolated = np.array([0] + [-1] * 7, dtype=np.int32)
    workflows.check_step(
        "w3", 2, replace(step, graph_index=1, value=isolated), pairs, True
    )
