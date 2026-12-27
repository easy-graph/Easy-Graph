"""A weight-update replay is defined on the caller's vertex order and graph."""
import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative as engine
from easygraph.gpu._native import _rank_parameters


def mutable(directed=True, weight="weight"):
    g = eg.DiGraph() if directed else eg.Graph()
    for u, v, w in [("s", "a", 2), ("s", "z", 9), ("a", "z", 3)]:
        g.add_edge(u, v, **{weight: w})
    g.add_node("isolate")
    return g


@pytest.mark.parametrize("start", ["uniform", "previous", "resident"])
def test_preview_never_applies_a_batch(monkeypatch, start):
    graph = mutable()
    monkeypatch.setattr(
        engine, "mygpu", lambda: pytest.fail("Unexpected placement probe")
    )
    work = eg.gpu.run(
        graph,
        "Q3",
        source="s",
        devices=(1, 0),
        updates=iter([[("s", "z", 4)], [], [("s", "z", 8)]]),
        backend="native",
        output="array",
        rank_start=start,
        dry_run=True,
    )
    assert work.cycles == 3
    assert [(s.operation, s.devices) for s in work.steps] == [
        (op, (1, 0)) for op in ("bfs", "sssp", "wcc", "pr")
    ]
    assert work.updates_per_cycle == (1, 0, 1)
    assert work.retained_array_bytes == 3 * 4 * (4 + 8 + 4 + 8)
    assert graph["s"]["z"]["weight"] == 9


@pytest.mark.parametrize("directed", [True, False])
def test_updates_reach_weighted_rank_and_paths_but_leave_hops_unchanged(
    directed, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    graph = mutable(directed, "fee")
    steps = eg.gpu.run(
        graph,
        "q3",
        source="s",
        weight="fee",
        updates=[[("s", "z", 1)], [], [("s", "z", 0), ("s", "z", 11)]],
    )
    assert len(steps.steps) == 12
    assert [step.operation for step in steps.steps] == ["bfs", "sssp", "wcc", "pr"] * 3
    assert graph["s"]["z"]["fee"] == 11
    for cycle, direct in enumerate((1, 1, 11)):
        bfs, sssp, wcc, pr = steps.steps[cycle * 4 : cycle * 4 + 4]
        assert bfs.value["z"] == 1
        assert sssp.value["s"]["z"] == min(direct, 5)
        assert {frozenset(group) for group in wcc.value} == {
            frozenset(("s", "a", "z")),
            frozenset(("isolate",)),
        }
        adj = np.array(
            [[0, 2, direct, 0], [0, 0, 3, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=float
        )
        if not directed:
            adj += adj.T.copy()
        adj[adj.sum(axis=1) == 0] = 1.0
        adj /= adj.sum(axis=1)[:, None]
        x = np.array([pr.value[u] for u in ("s", "a", "z", "isolate")])
        assert np.abs(0.85 * adj.T @ x + 0.15 / 4 - x).sum() <= 1.0e-6
    assert steps.steps[3].value != steps.steps[-1].value


@pytest.mark.parametrize(
    "bad",
    [
        {"updates": [[("s", "z", 1)], [("a", "isolate", 2)]]},
        {"updates": [[("s", "z", 1)], [("a", "z", -2)]]},
        {"updates": [[]], "cycles": 2},
        {"updates": []},
        {},
        {"updates": [[]], "rank_start": "previous"},
        {"updates": [[]], "rank_start": "resident"},
        {"updates": [[]], "rank_start": "auto", "backend": "native"},
        {"updates": [[]], "rank_start": True},
    ],
)
def test_preflight_rejects_bad_requests_before_mutation(bad):
    g = mutable()
    with pytest.raises((TypeError, ValueError, KeyError)):
        eg.gpu.run(g, "q3", source="s", **bad)
    assert g["s"]["z"]["weight"] == 9
    for start in ("previous", "resident"):
        with pytest.raises(ValueError, match="rank_start"):
            eg.gpu.run(g, "w1", source="s", backend="native", rank_start=start)


def test_compact_edits_deduplicate_and_mirror_both_orientations(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    graph = eg.gpu.from_csr(
        np.array([0, 2, 4, 6, 6], dtype="i4"),
        np.array([1, 2, 0, 2, 0, 1], dtype="i4"),
        np.array([2, 9, 2, 3, 9, 3], dtype="u1"),
        directed=False,
    )
    run = eg.gpu.run(
        graph,
        "q3",
        source=2,
        updates=[[(2, 0, 2), (0, 2, 1)], [(0, 2, 512.5)]],
        output="array",
    )
    for start, d in ((0, 1), (4, 5)):
        bfs, sssp, wcc, pr = run.steps[start : start + 4]
        np.testing.assert_array_equal(bfs.value, [1, 1, 0, -1])
        np.testing.assert_array_equal(sssp.value, [[d, 3, 0, np.inf]])
        np.testing.assert_array_equal(wcc.value, [0, 0, 0, 3])
        assert np.isclose(pr.value.sum(), 1)
    assert run.steps[3].value[0] != run.steps[7].value[0]


@pytest.mark.parametrize(
    "value",
    [
        [0, 0],
        [1, -1],
        [1, float("inf")],
        [1, np.nan],
        [True, False],
        [[2.0, 1.0]],
        np.array([1j, 0j]),
        ["3", "4"],
        {"v": 1},
        [1],
        [1, 1, 1],
        None,
        [],
    ],
)
def test_invalid_initial_rank(value):
    with pytest.raises((TypeError, ValueError), match="nstart"):
        _rank_parameters({"nstart": value}, 2)


def test_initial_rank_scaling_is_frozen_in_request_order():
    scores = np.array([4, 2, 2, 1], dtype=">f8")[::2]
    snap = _rank_parameters({"nstart": scores}, 2)["nstart"]
    scores[:] = 0
    np.testing.assert_allclose(np.frombuffer(snap.payload, dtype="f8"), [2 / 3, 1 / 3])
    assert snap.size == 2 and "payload" not in repr(snap)
    assert _rank_parameters({"nstart": snap}, 2)["nstart"] is snap
    with pytest.raises(ValueError):
        _rank_parameters({"nstart": snap}, 3)
    for value in (np.finfo(float).max, np.nextafter(0.0, 1.0)):
        row = _rank_parameters({"nstart": [value, value]}, 2)["nstart"]
        np.testing.assert_array_equal(
            np.frombuffer(row.payload, dtype="f8"), [0.5, 0.5]
        )


def test_raw_arrays_are_inputs_not_the_version_store(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    row = np.array([0, 1, 2, 2], dtype="i4")
    col = np.array([1, 2], dtype="i4")
    w = np.array([1, 1], dtype="u1")
    for a in (row, col, w):
        a.flags.writeable = False
    run = eg.gpu.run_csr(
        row, col, "q3", source=0, updates=[[(0, 1, 2)], [(1, 2, 10)]], weights=w
    )
    np.testing.assert_array_equal(run.steps[1].value, [[0, 2, 3]])
    np.testing.assert_array_equal(run.steps[5].value, [[0, 2, 12]])
    np.testing.assert_array_equal(w, [1, 1])
