"""Behavior of random hypergraph generators."""

import random

from itertools import combinations
from math import comb

import numpy as np
import pytest

import easygraph as eg


pytest.importorskip("torch")


@pytest.mark.parametrize(
    "generate, extra",
    [
        (eg.chung_lu_hypergraph, ()),
        (eg.dcsbm_hypergraph, ({0: 0, 1: 0}, {"a": 0, "b": 0}, [[4]])),
    ],
)
def test_distinct_edge_ids_with_identical_members(generate, extra):
    h = generate({0: 2, 1: 2}, {"a": 2, "b": 2}, *extra, seed=5)
    assert h.e[:2] == ([(0, 1), (0, 1)], [1.0, 1.0])
    assert h.num_e == 2 and h.deg_v == [2, 2]


def test_repeated_columns_keep_input_order():
    h = eg.dcsbm_hypergraph(
        {0: 3, 1: 3, 2: 1},
        {"a": 2, "b": 2, "c": 1, "d": 2},
        {0: 0, 1: 0, 2: 1},
        {"a": 0, "b": 0, "c": 1, "d": 0},
        np.diag([6, 1]),
        seed=7,
    )
    assert h.incidence_matrix.toarray().tolist() == [
        [1, 1, 0, 1],
        [1, 1, 0, 1],
        [0, 0, 1, 0],
    ]


@pytest.fixture
def forbid_enumeration(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected candidate enumeration or worker creation")

    monkeypatch.setattr(
        "easygraph.functions.hypergraph.null_model.random.combinations", unexpected
    )
    return unexpected


@pytest.mark.parametrize("args", [(4, 3, 0.5), (4, 1000, 0)])
def test_gnp_empty_requests(args, monkeypatch, forbid_enumeration):
    monkeypatch.setattr("multiprocessing.Pool", forbid_enumeration)
    for workers in (None, 2):
        h = eg.uniform_hypergraph_Gnp(*args, n_workers=workers)
        assert h.num_v == args[1] and h.num_e == 0


def test_gnp_sparse_gaps_beyond_float_range(forbid_enumeration):
    # Only eight edges are expected, but even the first gap can overflow.
    state = random.getstate()
    try:
        random.seed(1)
        h = eg.uniform_hypergraph_Gnp(518, 1036, 8 / comb(1036, 518))
    finally:
        random.setstate(state)
    assert 0 < h.num_e < 30 and h.deg_e == [518] * h.num_e


def test_gnp_parallel_covers_each_combination_once():
    h = eg.uniform_hypergraph_Gnp(3, 7, 1, n_workers=2)
    assert h.e[0] == list(combinations(range(7), 3))
    assert h.e[1] == [1.0] * 35


@pytest.mark.parametrize("workers", [None, 2])
@pytest.mark.parametrize("prob", [0.02, 0.25])
def test_gnp_probability_across_both_halves(prob, workers):
    h = eg.uniform_hypergraph_Gnp(8, 16, prob, n_workers=workers)
    edges = h.e[0]
    assert edges == sorted(set(edges))
    assert all(len(edge) == 8 for edge in edges)
    # Exactly the first half of all 8-subsets contain vertex 0.
    half = comb(16, 8) // 2
    left = h.deg_v[0]
    for count in (left, len(edges) - left):
        assert abs(count - half * prob) < 7 * np.sqrt(half * prob * (1 - prob))


@pytest.mark.parametrize("n, d, k, l", [(4, 2, 2, 0), (6, 4, 4, 2), (1, 1, 2, 0)])
def test_rewiring_keeps_anchor_and_distinct_members(n, d, k, l):
    original = eg.ring_lattice(n, d, k, l)
    assert eg.watts_strogatz_hypergraph(n, d, k, l, 0).e == original.e
    h = eg.watts_strogatz_hypergraph(n, d, k, l, 1, seed=1)
    for before, after in zip(original.e[0], h.e[0]):
        assert min(before) in after and len(set(after)) == d
    assert h.num_e == original.num_e


def test_rewiring_samples_every_other_vertex_and_keeps_collisions():
    counts = [0] * 4
    for seed in range(192):
        h = eg.watts_strogatz_hypergraph(4, 2, 2, 0, 1, seed=seed)
        assert h.e[1] == [1.0] * 4
        anchor, other = h.e[0][0]
        assert anchor == 0
        counts[other] += 1
    # All three alternatives, including the old neighbor, are equally likely.
    assert all(40 < count < 88 for count in counts[1:])
