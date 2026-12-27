"""Distance and cut estimates are part of the placement policy."""
import sys

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _planner
from easygraph.gpu import _prepared_graph


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("shape", ["chain", "skew", "islands"])
def test_placement_samples_match_adjacency(monkeypatch, directed, shape):
    # Include loops, isolated rows and an interrupted level with multiple
    # possible starting points for the second sweep.
    n = 4111
    edges = [(u, u + 1) for u in range(1, n - 1)]
    if shape == "skew":
        edges.extend((1, v) for v in range(1, n, 5))
        edges.extend((u, 1) for u in range(3, n, 23))
    if shape == "islands":
        edges = [(v, v) for v in range(1, n, 8)]
    rows = [set() for _ in range(n)]
    for u, v in edges:
        rows[u].add(v)
        if not directed:
            rows[v].add(u)
    ptr = np.cumsum([0] + [len(row) for row in rows], dtype=np.int32)
    col = np.array([v for row in rows for v in sorted(row)], dtype=np.int32)
    g = eg.gpu.from_csr(ptr, col, directed=directed)
    adj = [sorted(row) for row in rows]
    native = _prepared_graph._native()
    for budget in [0, 1, 2, 5, 63, 254, 1025, 4095, 4096, 16384, 16385]:
        g._profile = None
        actual = eg.gpu.graph_profile(g, sample_edges=budget)
        if budget:
            far, d1, e1 = _planner._sample_distance(adj, 1, (budget + 1) // 2)
            _, d2, e2 = _planner._sample_distance(adj, far, budget - e1)
            assert actual.sampled_arcs == e1 + e2 <= budget
            assert actual.diameter_lower_bound == max(d1, d2)
            ids = np.linspace(0, n - 1, min(n, budget), dtype=np.int32)
            expected = sum(
                any((i < n // 2) != (v < n // 2) for v in rows[i]) for i in ids
            )
            assert actual.remote_source_fraction == expected / len(ids)
        with monkeypatch.context() as m:
            m.setattr(_prepared_graph, "_native", lambda: None)
            g._profile = None
            assert eg.gpu.graph_profile(g, sample_edges=budget) == actual
    if native is not None and hasattr(native, "_graph_probe_rows"):
        assert native._graph_probe_rows(ptr, col, 4096, actual.mean_degree) is not None


def test_sampling_does_not_load_the_extension(monkeypatch):
    g = eg.gpu.from_csr([0, 2, 3], [0, 1, 0])

    def fail():
        raise AssertionError("unexpected optional import")

    monkeypatch.delitem(sys.modules, "cpp_easygraph", raising=False)
    monkeypatch.setattr(_prepared_graph, "_native", fail)
    assert eg.gpu.graph_profile(g).diameter_lower_bound == 1


def test_compact_probes_respect_buffer_bounds():
    native = _prepared_graph._native()
    if native is None or not hasattr(native, "_graph_probe_distances"):
        pytest.skip("optional compact probes are unavailable")
    dist = native._graph_probe_distances
    sample = native._graph_probe_rows
    row = np.array([0, 1, 1, 2], dtype=np.int32)
    col = np.array([2, 0], dtype=np.int32)
    assert dist(row, col, 0, 3) == (1, 3)
    assert dist(row, col, 0, 16385) is None
    assert sample(row, col, 16385, 0.5) is None
    assert dist(row, col[::2].astype(np.int64), 0, 7) is None
    assert sample(row[::2], col, 4, 0.5) is None
    with pytest.raises(ValueError):
        dist(row, col, 3, 3)
    with pytest.raises(ValueError):
        dist(row, col + 1, 0, 3)
    for bad in ([0, -1, 1, 2], [0, 3, 1, 2]):
        offsets = np.asarray(bad, dtype=np.int32)
        with pytest.raises(ValueError):
            dist(offsets, col, 0, 3)
        with pytest.raises(ValueError):
            sample(offsets, col, 3, 0.5)
