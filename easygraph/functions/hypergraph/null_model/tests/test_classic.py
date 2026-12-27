from importlib.util import find_spec

import pytest

import easygraph as eg

from easygraph.functions.hypergraph import null_model
from easygraph.utils.exception import EasyGraphError


requires_torch = pytest.mark.skipif(
    find_spec("torch") is None, reason="Hypergraph requires PyTorch"
)


@requires_torch
class TestClassic:
    def test_complete_hypergraph(self):
        assert len(eg.complete_hypergraph(10).e[0]) == 2**10 - 1 - 10

    def test_random_hypergraph(self):
        import random

        import numpy as np

        n = 100
        k1 = {i: random.randint(1, 100) for i in range(n)}
        k2 = {i: sorted(k1.values())[i] for i in range(n)}
        H = eg.chung_lu_hypergraph(k1, k2)
        H2 = eg.watts_strogatz_hypergraph(n=n, d=10, k=16, p=0.5, l=3)
        k1 = {i: random.randint(1, n) for i in range(n)}
        k2 = {i: sorted(k1.values())[i] for i in range(n)}
        g1 = {i: random.choice([0, 1]) for i in range(n)}
        g2 = {i: random.choice([0, 1]) for i in range(n)}
        omega = np.array([[n // 2, 10], [10, n // 2]])
        H3 = eg.dcsbm_hypergraph(k1, k2, g1, g2, omega)

        assert H.num_v == H2.num_v == H3.num_v == n

    def test_simple_hypergraph(self):
        H = eg.star_clique(6, 7, 2)
        assert H.num_v == 13

    def test_uniform_hypergraph(self):
        m = 3
        k = {0: 1, 1: 2, 2: 3, 3: 3}
        H = eg.uniform_hypergraph_configuration_model(k, m)
        assert H.num_v == len(k)

        H2 = eg.uniform_erdos_renyi_hypergraph(10, 5, 0.5, "prob")
        assert H2.num_v == 10

        H3 = eg.uniform_HPPM(10, 6, 0.9, 10, 0.9)
        assert H3.num_v == 10


class TestHypergraphGenerators:
    @requires_torch
    def test_empty_hypergraph_default(self):
        hg = eg.empty_hypergraph()
        assert hg.num_v == 1
        assert len(hg.e[0]) == 0

    @requires_torch
    def test_empty_hypergraph_custom_size(self):
        hg = eg.empty_hypergraph(5)
        assert hg.num_v == 5
        assert len(hg.e[0]) == 0

    def test_complete_hypergraph_zero_nodes_raises(self):
        with pytest.raises(EasyGraphError):
            null_model.complete_hypergraph(0)

    @requires_torch
    def test_complete_hypergraph_n_1_excludes_singletons(self):
        hg = eg.complete_hypergraph(1, include_singleton=False)
        assert hg.num_v == 1
        assert len(hg.e[0]) == 0

    @requires_torch
    def test_complete_hypergraph_n_3_excludes_singletons(self):
        hg = eg.complete_hypergraph(3, include_singleton=False)
        expected_edges = [[0, 1], [0, 2], [1, 2], [0, 1, 2]]
        assert sorted(sorted(e) for e in hg.e[0]) == sorted(
            sorted(e) for e in expected_edges
        )

    @requires_torch
    def test_complete_hypergraph_n_3_includes_singletons(self):
        hg = eg.complete_hypergraph(3, include_singleton=True)
        expected_edges = [[0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]]
        assert sorted(sorted(e) for e in hg.e[0]) == sorted(
            sorted(e) for e in expected_edges
        )
