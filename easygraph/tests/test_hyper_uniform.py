"""Sampling laws and input preservation for uniform hypergraphs."""

import math

from copy import deepcopy

import numpy as np
import pytest

import easygraph as eg


pytest.importorskip("torch")


def test_large_block_single_edge_symmetry():
    # There are about 2**106 candidates. The low rank bit selects vertex 0 or 1.
    p = np.zeros((2,) * 17)
    for i in range(17):
        p[(1,) * i + (0,) + (1,) * (16 - i)] = 2.0**-106
    singles = [0, 0]
    for seed in range(192):
        h = eg.uniform_HSBM(652, 17, p, [2, 650], seed=seed)
        if h.num_e == 1:
            edge = h.e[0][0]
            assert len(edge) == 17 and edge[0] < 2 <= edge[1]
            singles[edge[0]] += 1
    # With about one expected hit, about 1/e of the draws have one edge.
    assert 45 <= sum(singles) <= 100
    assert 0.3 < singles[0] / sum(singles) < 0.7


@pytest.mark.parametrize("reverse, expected", [(0.4, 0.4), (0.6, 0.76)])
def test_hsbm_permutation_probabilities(reverse, expected):
    h = eg.uniform_HSBM(128, 2, [[0, 0.4], [reverse, 0]], [64, 64], seed=7)
    assert h.num_e / 64**2 == pytest.approx(expected, abs=0.04)
    assert all(u < 64 <= v for u, v in h.e[0])
    assert h.e[1] == [1.0] * h.num_e


def test_hsbm_repeated_community_labels():
    p = np.zeros((2, 2, 2))
    p[0, 0, 1] = p[0, 1, 0] = 0.25
    # The third label order has probability zero. Each order of labels
    # corresponds to two orders of the vertices in the first community.
    h = eg.uniform_HSBM(40, 3, p, [20, 20], seed=7)
    assert h.num_e / (math.comb(20, 2) * 20) == pytest.approx(1 - 0.75**4, abs=0.04)
    assert all(v < 20 <= w for _, v, w in h.e[0])


def test_hppm_ordered_probabilities():
    # Ordered probabilities are 1/4 within communities and 1/8 across.
    h = eg.uniform_HPPM(128, 2, 0.5, 48, 1 / 3, seed=7)
    cross = sum(u < 64 <= v for u, v in h.e[0])
    assert (h.num_e - cross) / (64 * 63) == pytest.approx(7 / 16, abs=0.04)
    assert cross / 64**2 == pytest.approx(15 / 64, abs=0.04)


def test_hppm_one_possible_edge():
    assert eg.uniform_HPPM(32, 32, 0.5, 1, 0.5, seed=42).num_e == 0
    h = eg.uniform_HPPM(32, 32, 0.5, 32**32, 0, seed=42)
    assert h.e[:2] == ([tuple(range(32))], [1.0])
    # The ordered probability is below float range, yet the edge has
    # probability about 1 - exp(-1) after all 200! trials.
    k = 200**200 / math.factorial(200)
    h = eg.uniform_HPPM(200, 200, 0.5, k, 0, seed=42)
    assert h.e[:2] == ([tuple(range(200))], [1.0])


def test_configuration_model_preserves_input_degrees():
    h = eg.Hypergraph(3, e_list=[(0, 1)])
    degrees = h.deg_v_dict
    before = degrees.copy(), h.deg_v, deepcopy(h.e)
    with pytest.warns(UserWarning, match="degree sequence"):
        sample = eg.uniform_hypergraph_configuration_model(degrees, 3, seed=5)
    assert sample.e[0] == [(0, 1, 2)]
    assert degrees == h.degree_node == before[0]
    assert h.deg_v == before[1]
    assert h.e == before[2]
