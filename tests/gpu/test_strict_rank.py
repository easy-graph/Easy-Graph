"""The strict mapping API and the ordinary last-iterate API have different promises."""

import math

import numpy as np
import pytest

import easygraph as eg

from easygraph import analysis


@pytest.fixture
def compiled(monkeypatch):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(getattr(cpp, "_RankView", None), "strict_scores"):
        pytest.skip("requires strict native PageRank")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for key in ("EASYGRAPH_CPU_PR_TOL", "EASYGRAPH_CPU_PR_MAX_ITER"):
        monkeypatch.delenv(key, raising=False)


def test_exact_budget_rejects_an_unfinished_result(compiled, monkeypatch):
    g = eg.DiGraph()
    g.add_nodes_from(["t", 9, "r"])
    g.add_edges_from([("r", "t"), (9, "t")])

    def no_conversion(*args):
        pytest.fail("ordinary rows should not need another matrix")

    monkeypatch.setattr(analysis, "_transition", no_conversion)
    with pytest.raises(analysis.PageRankNotConverged):
        analysis.sparse_pagerank(g, max_iter=1, tol=1e-12)
    assert list(analysis.sparse_pagerank(g, alpha=0, max_iter=1)) == list(g)
    assert math.isclose(sum(eg.pagerank(g, max_iter=1, tol=0).values()), 1.0)
    first = analysis.sparse_pagerank(g)
    g.add_edge("r", 9)
    assert analysis.sparse_pagerank(g)[9] > first[9]


@pytest.mark.parametrize("key", [None, "strength"])
def test_uniform_rank_across_live_rows_and_tiny_strengths(compiled, key, monkeypatch):
    g = eg.DiGraph()
    g.add_nodes_from([7, 9, "a", "z"])
    tiny = float.fromhex("0x0.0000000000001p-1022")
    g.add_edge(7, "a", strength=1.7e308)
    g.add_edge(7, "z", strength=1.7e308)
    g.add_edge("a", 9, strength=tiny)
    g.add_edge("z", 7, strength=0)
    actual = analysis.sparse_pagerank(g, weight=key)
    monkeypatch.setattr(analysis, "_strict_rank", lambda *args: NotImplemented)
    reference = analysis.sparse_pagerank(g, weight=key)
    assert list(actual) == list(g)
    assert actual == pytest.approx(reference, abs=1e-14, rel=1e-14)


@pytest.mark.parametrize("directed", [True, False])
def test_concentrated_incoming_mass_matches_stationary_equation(compiled, directed):
    # One extra edge breaks the symmetry of a star. Check the full residual
    # independently rather than comparing two implementations of the same sum.
    n = 4102
    g = (eg.DiGraph if directed else eg.Graph)()
    g.add_nodes_from(range(n))
    g.add_edges_from((k, 0) for k in range(1, n))
    g.add_edge(1, 2)
    rows = np.fromiter((len(g.adj[k]) for k in range(n)), dtype=np.int32)
    columns = np.fromiter((v for k in range(n) for v in g.adj[k]), dtype=np.int32)
    table = eg.gpu.from_csr(np.r_[0, rows.cumsum()], columns, directed=directed)
    for scores in (
        eg.pagerank(g),
        analysis.sparse_pagerank(g),
        table.run("pr").last("pr"),
    ):
        common = (0.15 + (0.85 * scores[0] if directed else 0.0)) / n
        leaf = common if directed else common + 0.85 * scores[0] / (n - 1)
        hub = common + 0.85 * math.fsum(scores[k] / rows[k] for k in range(1, n))
        residual = [
            abs(scores[0] - hub),
            abs(scores[1] - (leaf + (0.425 * scores[2] if not directed else 0.0))),
            abs(scores[2] - (leaf + 0.425 * scores[1])),
        ]
        residual.extend(abs(scores[k] - leaf) for k in range(3, n))
        assert math.fsum(residual) < 1e-13


@pytest.mark.parametrize("weight", [None, "strength"])
def test_live_readers_share_only_the_layout(compiled, weight, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    # Several hubs reach each checkpoint in the same row. Empty rows and
    # all-zero strengths must still distribute their mass as sinks.
    g = eg.DiGraph()
    g.add_nodes_from(range(1025))
    for u in range(0, len(g), 2):
        for v in range(3):
            g.add_edge(u, v, strength=0 if u % 7 == 0 else (u + v) % 5 + 1)
    # Build one transition. Its first high-precision plan will be created
    # concurrently, while other readers are running ordinary queries.
    eg.pagerank(g, weight=weight, tol=1e-6)
    options = [
        dict(weight=weight, alpha=a, tol=t, max_iter=500)
        for a in (0.5, 0.85, 0.91)
        for t in (1e-6, 1e-16)
    ]
    with monkeypatch.context() as m:
        m.setattr(analysis, "_strict_rank", lambda *args: NotImplemented)
        expected = [analysis.sparse_pagerank(g, **params) for params in options]
    together = Barrier(len(options))

    def solve(i):
        together.wait(timeout=20)
        return eg.pagerank(g, **options[i])

    with ThreadPoolExecutor(max_workers=len(options)) as pool:
        for actual, ref in zip(pool.map(solve, range(len(options))), expected):
            assert list(actual) == list(g)
            assert actual == pytest.approx(ref, rel=1e-12, abs=5e-14)
