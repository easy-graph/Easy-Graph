"""Regression checks for hypergraph generators and centrality measures."""

import math

from itertools import combinations
from itertools import product

import numpy as np
import pytest

import easygraph as eg

from easygraph._optional import HAS_TORCH
from easygraph.functions.hypergraph.centrality import cycle_ratio
from easygraph.functions.hypergraph.centrality.vector_centrality import (
    eigenvector_centrality,
)


requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="Hypergraph requires PyTorch")


@requires_torch
@pytest.mark.parametrize("workers", [None, 2])
def test_gnm_cardinality_and_capacity(workers, monkeypatch):
    for k, n, count in [(3, 5, 4), (2, 3, 3)]:
        h = eg.uniform_hypergraph_Gnm(k, n, count, n_workers=workers)
        assert h.v == list(range(n))
        assert len(set(h.e[0])) == h.num_e == count
        assert set(h.e[0]) <= set(combinations(range(n), k))

    def unexpected(*args, **kwargs):
        pytest.fail("Infeasible request reached sampling or worker creation")

    monkeypatch.setattr("random.sample", unexpected)
    monkeypatch.setattr("multiprocessing.Pool", unexpected)
    for args in [(2, 3, 4), (4, 3, 1)]:
        with pytest.raises(ValueError):
            eg.uniform_hypergraph_Gnm(*args, n_workers=workers)


@requires_torch
def test_uniform_block_membership_and_weights():
    h = eg.uniform_HSBM(5, 2, np.diag([1, 0]), [2, 3])
    assert h.e[:2] == ([(0, 1)], [1.0])
    assert h.deg_v == [1, 1, 0, 0, 0]

    p = np.zeros((2, 2, 2))
    p[0, 1, 1] = p[1, 0, 1] = p[1, 1, 0] = 1
    h = eg.uniform_HSBM(5, 3, p, [2, 3])
    expected = {(i, j, k) for i in range(2) for j, k in combinations(range(2, 5), 2)}
    assert set(h.e[0]) == expected
    assert h.e[1] == [1.0] * len(expected)
    planted = eg.uniform_HPPM(4, 2, 0.5, 4, 1, seed=42)
    assert planted.e[:2] == ([(0, 1), (2, 3)], [1.0, 1.0])


@requires_torch
def test_uniform_erdos_renyi_probability_and_degree():
    generate = eg.uniform_erdos_renyi_hypergraph
    assert generate(5, 3, 0, "prob").num_e == 0
    for value, mode in [(1, "prob"), (6, "degree")]:
        h = generate(5, 3, value, mode)
        assert h.e[0] == list(combinations(range(5), 3))
        assert h.e[1] == [1.0] * 10
        assert h.deg_v == [6] * 5
    with pytest.raises(eg.EasyGraphError):
        generate(5, 3, 7)

    # With a single possible edge, trying both orders would give 0.75.
    hits = sum(generate(2, 2, 0.5, "prob", seed=s).num_e for s in range(512))
    assert 0.42 < hits / 512 < 0.58
    h = generate(32, 3, 186, seed=12)
    assert np.mean(h.deg_v) == pytest.approx(186, rel=0.06)
    assert all(len(edge) == 3 for edge in h.e[0])

    # The expected number of edges is two, even though p/comb(1099, 549)
    # is smaller than the least positive double.
    h = generate(1100, 550, 1.0, seed=42)
    assert h.deg_e == [550]


@requires_torch
@pytest.mark.parametrize("edge_id", [1, "edge"])
def test_incidence_models_preserve_edge_ids(edge_id):
    k1, k2 = {0: 1, 1: 1}, {edge_id: 2}
    for h in (
        eg.chung_lu_hypergraph(k1, k2, seed=5),
        eg.dcsbm_hypergraph(
            k1, k2, {0: 0, 1: 0}, {edge_id: 0}, np.array([[2]]), seed=5
        ),
    ):
        assert h.e[:2] == ([(0, 1)], [1.0])


@requires_torch
def test_dcsbm_output_follows_input_edge_order():
    h = eg.dcsbm_hypergraph(
        {0: 1, 1: 1, 2: 1, 3: 0},
        {"small": 1, 100: 2, -1: 0},
        {0: 1, 1: 0, 2: 1, 3: 2},
        {"small": 0, 100: 1, -1: 2},
        np.diag([1, 2, 0]),
        seed=7,
    )
    assert h.e[0] == [(1,), (0, 2)]
    assert h.deg_v == [1, 1, 1, 0]


@requires_torch
def test_local_clustering_uses_incident_edges_after_edits():
    edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5)]
    for order in (edges, edges[::-1]):
        h = eg.Hypergraph(7, e_list=order)
        expected = {0: 1, 1: 1, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0}
        assert eg.hypergraph_local_clustering_coefficient(h) == expected
        h.add_hyperedges((2, 3))
        expected[2] = 1 / 3
        assert eg.hypergraph_local_clustering_coefficient(h) == expected
    h = eg.Hypergraph(4, e_list=[(0, 1, 2), (0, 3), (2, 3)])
    assert eg.hypergraph_local_clustering_coefficient(h)[0] == 2 / 3


@requires_torch
def test_vector_centrality_bipartite_line_graph():
    h = eg.Hypergraph(5, e_list=[(0, 1), (1, 2), (2, 3)])
    interior = (1 + math.sqrt(2)) / 4
    result = eg.vector_centrality(h)
    assert list(result) == h.v
    np.testing.assert_allclose(
        list(result.values()), [[0.25], [interior], [interior], [0.25], [0]], rtol=1e-6
    )
    with pytest.raises(eg.EasyGraphError, match="converge"):
        eigenvector_centrality(h.get_linegraph(), max_iter=1)


@requires_torch
def test_vector_centrality_ladder_line_graph():
    edges = [(i, j + i, j + i + 1) for j in (15, 31) for i in range(15)]
    result = eg.vector_centrality(eg.Hypergraph(47, e_list=edges))
    assert np.isfinite(list(result.values())).all()
    # Each of the two middle hyperedges has normalized centrality 1/4.
    assert result[7][1] == pytest.approx(1 / 6, abs=1e-5)


@requires_torch
def test_vector_centrality_preserves_groups_and_isolates():
    h = eg.Hypergraph(3)
    assert eg.vector_centrality(h) == {0: [], 1: [], 2: []}
    h.add_hyperedges((0, 1))
    assert eg.vector_centrality(h) == {0: [0.5], 1: [0.5], 2: [0.0]}
    h.add_hyperedges((0, 1), group_name="other")
    assert eg.vector_centrality(h)[0] == pytest.approx([1 / math.sqrt(2)])


@requires_torch
def test_hypercoreness_high_degree():
    h = eg.uniform_erdos_renyi_hypergraph(14, 6, 1, "prob")
    assert h.deg_v == [1287] * 14
    assert eg.size_independent_hypercoreness(h) == dict.fromkeys(h.v, 5.0)
    assert eg.frequency_based_hypercoreness(h) == dict.fromkeys(h.v, 1.0)


@requires_torch
def test_hypercoreness_shrinking_edges():
    # Removing 2 and 3 merges both triples with (0, 1), leaving a single edge.
    h = eg.Hypergraph(8, e_list=[(0, 1), (0, 1, 2), (0, 1, 3), (4, 5), (5, 6), (4, 6)])
    assert eg.size_independent_hypercoreness(h) == dict(
        enumerate([1.5] * 4 + [1] * 3 + [0])
    )
    assert eg.frequency_based_hypercoreness(h) == pytest.approx(
        dict(enumerate([2 / 3] * 7 + [0]))
    )


def test_cycle_ratio_keeps_input_intact():
    star = eg.Graph()
    star.add_edges_from([(0, 1), (0, 2), (0, 3)])
    generation = star._mutation_generation
    assert cycle_ratio.cycle_ratio_centrality(star) == {}
    assert list(star) == [0, 1, 2, 3]
    assert star._mutation_generation == generation

    g = eg.Graph()
    g.add_edge(0, 4, label="bridge")
    for i in (0, 4):
        g.add_edges_from([(i + j, i + (j + 1) % 4) for j in range(4)], weight=0)
    g.add_edge(2, "leaf", color="green")
    g.add_node("isolate")
    nodes = list(g)
    edges = [(u, v, dict(data)) for u, v, data in g.edges]
    generation = g._mutation_generation
    assert cycle_ratio.cycle_ratio_centrality(g) == dict.fromkeys(range(8), 4.0)
    cycles = cycle_ratio.getSmallestCycles(
        g, dict.fromkeys(g, 11), dict(zip(g, eg.k_core(g))), 11
    )
    assert next(cycles) == (0, 1, 2, 3)
    cycles.close()
    assert list(g) == nodes and g.edges == edges
    assert g._mutation_generation == generation


@pytest.mark.parametrize("size", [2, 3])
def test_all_tied_shortest_cycles(size):
    left, right = range(size), range(size, size + 3)
    g = eg.Graph()
    g.add_edges_from(product(left, right))
    expected = {a + b for a in combinations(left, 2) for b in combinations(right, 2)}
    girth = dict.fromkeys(g, len(g) + 1)
    cycles = cycle_ratio.getSmallestCycles(
        g, girth, dict(zip(g, eg.k_core(g))), len(g) + 1
    )
    assert sorted(cycles) == sorted(expected)
    assert girth == dict.fromkeys(g, 4)
    if size == 2:
        ratio = cycle_ratio.cycle_ratio_centrality(g)
        assert [ratio[v] for v in right] == pytest.approx([10 / 3] * 3)


def test_shortest_cycles_skip_long_detours(monkeypatch):
    # The closing edge has 2**n shortest detours, all longer than a square.
    n = 10
    junctions = [0, *range(2, n + 1), 1]
    edges = [(0, 1)]
    squares = set()
    for i, (u, v) in enumerate(zip(junctions, junctions[1:])):
        a = n + 1 + 2 * i
        edges.extend(product((u, v), (a, a + 1)))
        squares.add(tuple(sorted((u, v, a, a + 1))))

    paths = cycle_ratio.my_all_shortest_paths

    def counted_paths(*args):
        nonlocal count
        for path in paths(*args):
            count += 1
            yield path

    monkeypatch.setattr(cycle_ratio, "my_all_shortest_paths", counted_paths)
    for order in (edges, edges[::-1]):
        count = 0
        g = eg.Graph()
        g.add_edges_from(order)
        limit = len(g) + 1
        girth = dict.fromkeys(g, limit)
        cycles = cycle_ratio.getSmallestCycles(
            g, girth, dict(zip(g, eg.k_core(g))), limit
        )
        assert sorted(cycles) == sorted(squares)
        assert girth == dict.fromkeys(g, 4)
        assert count <= len(edges)


@requires_torch
def test_density_with_large_integer_denominator():
    h = eg.Hypergraph(1024, e_list=[(0, 1)])
    for ignore in (False, True):
        assert eg.hypergraph_density(h, ignore) == math.ldexp(1.0, -1024)
