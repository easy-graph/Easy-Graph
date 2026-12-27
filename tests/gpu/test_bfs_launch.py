"""BFS launch sizes depend on cached topology, never on vertex labels."""

import numpy as np
import pytest

from easygraph.gpu import _frontier as paths
from easygraph.gpu import _prepared_graph as prepared


def grid(dtype, diagonals=False):
    h, w = 61, 73
    n = h * w
    u = np.arange(n).reshape(h, w)
    offsets = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if diagonals:
        offsets.extend([(1, 1), (1, -1), (-1, 1), (-1, -1)])
    p = np.random.default_rng(7394).permutation(n)
    neighbors = np.stack([np.roll(u, t, (0, 1)).ravel() for t in offsets], axis=1)
    cols = np.empty_like(neighbors, dtype=dtype)
    cols[p] = p[neighbors]
    cols.sort(axis=1)
    return np.arange(n + 1, dtype=dtype) * len(offsets), cols.ravel(), n


@pytest.mark.parametrize("kind", [np.int32, np.int64])
@pytest.mark.parametrize("diagonals", [False, True])
def test_rings_agree_after_relabeling(kind, diagonals, monkeypatch):
    rows, columns, n = grid(kind, diagonals)
    shortcuts = columns.copy()
    shortcuts[::13] = 0
    uneven = rows.copy()
    uneven[n // 8] += 1
    probe = getattr(prepared._native(), "_graph_thin_wave", None)
    monkeypatch.setattr(prepared, "_native", lambda: None)
    for r, c, expected in [
        (rows, columns, True),
        (rows, shortcuts, False),
        (uneven, columns, False),
    ]:
        assert paths._thin_wave(r, c, n) is expected
        if probe:
            assert probe(r, c) is expected


@pytest.mark.parametrize("kind", [np.int32, np.int64])
def test_native_probe_bounds(kind):
    probe = getattr(prepared._native(), "_graph_thin_wave", None)
    if probe is None:
        pytest.skip("The optional compiled host helper is unavailable")
    rows, columns, n = grid(kind)
    assert probe(rows[::2], columns) is None
    assert probe(rows.reshape(1, -1), columns) is None
    assert probe(rows, columns.astype(float)) is None
    assert probe(rows, columns[:0]) is False
    for v in (-1, n, np.iinfo(kind).max):
        assert probe(rows, np.full_like(columns, v)) is False
        assert probe(np.full_like(rows, v), columns) is False


def test_cap_is_per_topology_and_respects_the_device_limit(monkeypatch):
    calls = []

    class Graph:
        n = 1 << 23
        cache = {}

        def host_cache(self, key, builder, *, dependency):
            assert dependency is None
            if key not in self.cache:
                self.cache[key] = builder()
            return self.cache[key]

    def sample(*args):
        calls.append(True)
        return True

    monkeypatch.setattr(paths, "_thin_wave", sample)
    g = Graph()
    arcs = range(4 * g.n)
    assert paths._wave_blocks(g, (), range(3 * g.n), 256, 1024) == 1024
    assert paths._wave_blocks(g, (), range(13 * g.n), 256, 1024) == 1024
    assert not calls
    assert paths._wave_blocks(g, (), arcs, 256, 1024) == 128
    assert paths._wave_blocks(g, (), arcs, 160, 640) == 160
    assert paths._wave_blocks(g, (), arcs, 48, 96) == 96
    assert len(calls) == 1
