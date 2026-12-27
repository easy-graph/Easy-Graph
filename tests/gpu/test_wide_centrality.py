"""Weighted source distances that may exceed the FP64 range before reduction."""

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _prepared_graph


@pytest.mark.parametrize(
    "first, second, direct, expected",
    [
        (2**53 + 1, 2.0, 2**53 + 2, 0),
        (np.float32(2), np.uint64(2**53 + 3), 2**53 + 6, 1),
        (2**53 + 1, 2.0, 2**53 + 3, 0.5),
        (2**53 - 1, 2.0, 2**53, 0),
        (2**52, 1.5, 2**52 + 2, 1),
        (2**52 - 2, 1.125, 2**52 - 1, 0),
        (2**52 - 2, 0.875, 2**52 - 1, 1),
    ],
)
def test_betweenness_wide_path_order(first, second, direct, expected):
    graph = eg.DiGraph()
    graph.add_weighted_edges_from(
        [("s", "t", direct), ("s", "a", first), ("a", "t", second)]
    )
    scores = eg.betweenness_centrality(
        graph, sources=["s"], weight="weight", normalized=False
    )
    assert scores == [0, 0, expected]


@pytest.mark.parametrize("branches", ["uv", "vu", "v", "fu"])
def test_mixed_distance_survives_equal_prefixes(branches):
    h = 2**53
    graph = eg.DiGraph()
    for node in branches:
        # The float-only branch can reach x before the integer branch.
        graph.add_edge("s", node, weight=float(h - 2) if node == "f" else h - 2)
        graph.add_edge(node, "x", weight=2 if node == "u" else 2.0)
    graph.add_edge("x", "t", weight=3.0)
    graph.add_edge("s", "t", weight=h + 4)
    scores = eg.betweenness_centrality(
        graph, sources=["s"], weight="weight", normalized=False
    )
    assert scores[graph.node_index["x"]] == 1


@pytest.mark.parametrize("python_only", [True, False])
def test_mixed_path_can_round_even_when_each_weight_fits(monkeypatch, python_only):
    from easygraph.classes import _native_graphs

    if python_only:
        monkeypatch.setattr(_native_graphs, "_cpp", None)
    k = 2**51
    graph = eg.DiGraph()
    graph.add_weighted_edges_from(
        [("s", "a", k + 1), ("a", "t", 4.0 * k), ("s", "t", 5.0 * k)]
    )
    assert eg.betweenness_centrality(
        graph, sources=["s"], weight="weight", normalized=False
    ) == [0, 0, 0]


@pytest.mark.parametrize("wrap", [np.longdouble, np.array])
def test_mixed_path_with_extended_precision_weight(wrap):
    h = np.ldexp(np.longdouble(1), np.finfo(np.longdouble).nmant + 1)
    graph = eg.DiGraph()
    graph.add_weighted_edges_from(
        [("s", "a", 3), ("a", "t", wrap(h)), ("s", "t", h + np.longdouble(4))]
    )
    assert eg.betweenness_centrality(
        graph, sources=["s"], weight="weight", normalized=False
    ) == [0, 1, 0]


@pytest.mark.parametrize("order", ["xy", "yx"])
def test_zero_cost_tie_preserves_unrelated_float_rounding(order):
    h = 2.0**53
    graph = eg.DiGraph()
    graph.add_weighted_edges_from([("s", "a", h), ("a", "t", 3.0), ("s", "t", h + 4)])
    for node in order:
        graph.add_edge("s", node, weight=1 if node == "y" else 1.0)
    graph.add_edge("y", "x", weight=0)
    scores = eg.betweenness_centrality(
        graph, sources=["s"], weight="weight", normalized=False
    )
    assert scores[graph.node_index["a"]] == 0.5
    assert scores[graph.node_index["y"]] == 0.5


@pytest.mark.parametrize(
    "costs, direct, expected",
    [
        ((2.0**50, 1.125, 1), 2**50 + 2, 0),
        ((1, 1.125, 2.0**50), 2**50 + 2, 0),
        ((2.0**53, 3.0, 2), 2**53 + 5, 0.5),
        ((2.0**53, 3.0, 1), 2.0**53 + 4, 0.5),
        ((2**36, 1.0 + 2**-17, 2**36), 2**37 + 1, 0),
        ((2**36, 2**36, 1.0 + 2**-17), 2**37 + 1, 0),
    ],
)
def test_wide_rounding_before_or_after_integer(costs, direct, expected):
    graph = eg.DiGraph()
    graph.add_weighted_edges_from(zip("sab", "abt", costs))
    graph.add_edge("s", "t", weight=direct)
    assert eg.betweenness_centrality(
        graph, sources=["s"], weight="weight", normalized=False
    ) == [0, 1 + expected, expected, 0]


@pytest.mark.parametrize("order, last", [("xu", 2), ("ux", 2), ("xu", 1)])
def test_wide_replay_preserves_separate_decimal_tie(order, last):
    h = 2.0**53
    graph = eg.DiGraph()
    graph.add_weighted_edges_from([("s", "a", 0.1), ("a", "t", 0.9), ("s", "t", 1.0)])
    graph.add_weighted_edges_from(("s", v, h) for v in order)
    graph.add_weighted_edges_from([("x", "y", 3.0), ("u", "z", 4.0), ("y", "z", last)])
    scores = eg.betweenness_centrality(
        graph, sources=["s"], weight="weight", normalized=False
    )
    assert scores[graph.node_index["a"]] == 0.5


def test_wide_rounding_can_evict_a_better_prefix():
    k = 2**54
    graph = eg.DiGraph()
    graph.add_weighted_edges_from(zip("sab", "abt", [float(k), 6.5, 4]))
    graph.add_weighted_edges_from([("s", "t", k + 11), ("s", "b", k + 7)])
    scores = eg.betweenness_centrality(
        graph, sources=["s"], weight="weight", normalized=False
    )
    assert scores == [0, 2, 1, 0]


def test_wide_replay_includes_both_competing_prefixes():
    h = 2**53
    graph = eg.DiGraph()
    for path, first in [("ab", h), ("uv", float(h))]:
        graph.add_weighted_edges_from(zip("s" + path, path + "t", [first, 3.0, 4.0]))
    scores = eg.betweenness_centrality(
        graph, sources=["s"], weight="weight", normalized=False
    )
    assert scores == [0, 1.5, 0.5, 0, 1.5, 0.5]


@pytest.mark.parametrize("last", [1, 1.0])
def test_vanishing_step_restores_rounded_prefix(last):
    h = 2**53
    graph = eg.DiGraph()
    graph.add_weighted_edges_from(zip("sab", "abt", [float(h), 3.0, last]))
    graph.add_edge("s", "t", weight=h + 5)
    assert eg.betweenness_centrality(
        graph, sources=["s"], weight="weight", normalized=False
    ) == [0, 2, 1, 0]


def test_user_fraction_keeps_ordinary_mixed_addition():
    from fractions import Fraction

    for a, b in [(Fraction(1, 10), 0.9), (0.9, Fraction(1, 10))]:
        graph = eg.DiGraph()
        graph.add_weighted_edges_from([(0, 1, a), (1, 2, b), (0, 2, 1.0)])
        assert eg.betweenness_centrality(
            graph, sources=[0], weight="weight", normalized=False
        ) == [0, 0.5, 0]


def test_mixed_decimals_keep_float_tie(monkeypatch):
    from easygraph.classes import _native_graphs

    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 1), (1, 2, 0.1), (2, 3, 0.9), (0, 3, 2)])
    params = dict(sources=[0], weight="weight", normalized=False)
    assert eg.betweenness_centrality(graph, **params) == [0, 1.5, 0.5, 0]
    monkeypatch.setattr(_native_graphs, "_cpp", None)
    assert eg.betweenness_centrality(graph, **params) == [0, 1.5, 0.5, 0]


@pytest.mark.parametrize("first, step", [(1e12, None), (10**12, 1.0)])
def test_wide_positive_chain_shares_native_traversal(first, step):
    from easygraph._gpu_context import call_without_gpu

    native = pytest.importorskip("cpp_easygraph")
    if not hasattr(getattr(native, "_CentralityRows", None), "pair"):
        pytest.skip("native extension lacks the paired host traversal")
    graph = eg.DiGraph()
    graph.add_edge(0, 1, weight=first)
    if step is None:
        graph.add_edges_from((i, i + 1) for i in range(1, 9999))
    else:
        graph.add_weighted_edges_from((i, i + 1, step) for i in range(1, 9999))
    run = call_without_gpu(
        lambda: eg.gpu.centralities(graph, [0], weight="weight", normalized=False)
    )
    assert run.last("bc")[1] == 9998
    np.testing.assert_allclose(run.last("closeness"), [1 / (1e12 + 4999)], rtol=1e-12)
    assert run.steps[1].shared_with == "bc"


def test_positive_back_edge_preserves_float_tie():
    graph = eg.DiGraph()
    h = 2.0**53
    # A zero-dimensional float keeps the original tie on the Python path.
    graph.add_weighted_edges_from(
        [("s", "a", h), ("a", "t", np.array(3.0)), ("s", "t", h + 4)]
    )
    options = dict(sources=["s"], weight="weight", normalized=False)
    assert eg.betweenness_centrality(graph, **options) == [0, 0.5, 0]
    graph.add_edge("a", "s", weight=2**53 + 1)
    assert eg.betweenness_centrality(graph, **options) == [0, 0.5, 0]
    graph.add_edge("t", "t", weight=8)
    assert eg.betweenness_centrality(graph, **options) == [0, 0.5, 0]


@pytest.mark.parametrize("workers", [None, 2])
def test_scipy_closeness_preserves_distance_units(monkeypatch, workers):
    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    # Overflow respectively in the WF denominator, row sum and second hop.
    for costs, starts, expected in (
        ([3e307] * 3, [0, 0, 0], 1),
        ([1e308] * 3, [0, 0, 0], 1),
        ([1e308] * 2, [0, 1], 2 / 3),
        ([1e308, 0, 1e308], [0, 1, 2], 3 / 4),
    ):
        last = len(costs)
        graph = eg.gpu.from_coo(starts, range(1, last + 1), costs)
        with np.errstate(over="raise", invalid="raise"):
            values = eg.closeness_centrality(
                graph, weight="weight", sources=[0, last, 0], n_workers=workers
            )
        np.testing.assert_allclose(
            np.asarray(values) * costs[0], [expected, 0, expected], atol=0, rtol=2e-15
        )
        np.testing.assert_array_equal(graph._weight, costs)


def test_scipy_mixed_scales_keep_the_smallest_step(monkeypatch):
    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    graph = eg.gpu.from_csr([0, 1, 2, 2], [1, 2], [5e-324, 1e308])
    values = eg.closeness_centrality(graph, weight="weight", sources=[0, 1])
    np.testing.assert_allclose(np.asarray(values) * 1e308, [2, 0.5], atol=0, rtol=2e-15)


@pytest.mark.gpu
@pytest.mark.parametrize("n", [4, 4097])
def test_frontier_keeps_equal_paths_beyond_fp64(monkeypatch, n):
    from easygraph.gpu import _source_reduction

    cp = pytest.importorskip("cupy")
    try:
        devices = tuple(reversed(range(min(2, cp.cuda.runtime.getDeviceCount()))))
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA driver unavailable")
    if not devices or not all(
        cp.cuda.runtime.getDeviceProperties(d).get("cooperativeLaunch") for d in devices
    ):
        pytest.skip("requires CUDA cooperative launch")

    # Both routes have length 2*h. Exercise one and multiple reduction tiles.
    h = 2.0**1023
    graph = eg.gpu.from_coo(
        [0, 0, 1, 2], [1, 2, 3, 3], [h, h / 2, h, 1.5 * h], num_nodes=n
    )
    traversed = set()
    traversal = _source_reduction.traversal

    def observed(*args, **kwargs):
        batches = traversal(*args, **kwargs)
        assert batches is not None
        for batch in batches:
            device, _, _, costs, distances, _ = batch[0]
            with cp.cuda.Device(device):
                first = float(costs[0].get())
                assert 0 < first < h
                assert float(distances.reshape(-1, n)[0, 3].get()) == first * length
            traversed.add(device)
            yield batch

    monkeypatch.setattr(_source_reduction, "traversal", observed)
    with eg.gpu.use(devices=devices):
        for length, bc in [(2, [0, 1, 1, 0]), (1.5, [0, 0, 2, 0])]:
            if length < 2:
                graph.update_weights([(2, 3, h)])
            traversed.clear()
            run = eg.gpu.centralities(
                graph, [0, 0], weight="weight", normalized=False, output="array"
            )
            assert traversed == set(devices)
            assert run.steps[1].shared_with == "bc"
            np.testing.assert_array_equal(run.last("bc")[:4], bc)
            expected = 9 / (n - 1) / (1.5 + length) / h
            np.testing.assert_array_max_ulp(
                run.last("closeness"), [expected] * 2, maxulp=2
            )
