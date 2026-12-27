"""Mixed model planning and result order under unequal row assignments."""

from dataclasses import replace
from itertools import combinations
from itertools import product

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu._cooperative_cuda import split_rows
from easygraph.gpu._operations import row_counts
from easygraph.gpu._planner import _rank


def test_integer_distribution_against_all_allocations_on_small_groups():
    for width in (2, 3, 4):
        for rates in product((0.25, 1.0, 3.0), repeat=width):
            for count in range(width, 10):

                def cost(amounts):
                    return max(k / speed for k, speed in zip(amounts, rates))

                rows = row_counts(count, rates)
                assert sum(rows) == count and min(rows) > 0
                best = min(
                    cost([b - a for a, b in zip((0,) + cuts, cuts + (count,))])
                    for cuts in combinations(range(1, count), width - 1)
                )
                assert cost(rows) == pytest.approx(best)
                pieces = tuple(split_rows(count, (4, 3, 9, 2)[:width], rates))
                assert tuple(j - i for _, i, j in pieces) == rows
                assert [v for _, i, j in pieces for v in range(i, j)] == list(
                    range(count)
                )
    assert not tuple(split_rows(0, (0, 1), (3.0, 1.0)))
    assert tuple(split_rows(1, (0, 1), (3.0, 1.0))) == ((0, 0, 1),)
    assert tuple(split_rows(123, (2, 1), (3.0, 1.0), tile=32)) == (
        (2, 0, 96),
        (1, 96, 123),
    )


def test_placement_uses_different_bandwidth_and_weighted_row_completion():
    from easygraph.gpu import Device
    from easygraph.gpu import GraphProfile
    from easygraph.gpu import Inventory

    a = Device(
        0,
        "GDDR",
        "a",
        "01",
        (8, 9),
        60,
        24 << 30,
        memory_mhz=9000,
        memory_bus_bits=192,
        clock_mhz=1700,
        free_bytes=23 << 30,
        compute_processes=0,
        supported=True,
        utilization=0,
    )
    b = replace(
        a,
        id=1,
        name="HBM",
        uuid="b",
        sm_count=108,
        memory_mhz=1215,
        memory_bus_bits=5120,
    )
    graph = GraphProfile(
        360000, 2000000, 4000000, False, 11.0, 183, 1.6, 0.001, 8, 4096
    )
    machine = Inventory((a, b), (), 2, "test", "test", True)
    unequal = _rank(graph, "bc", dict(sources=range(400)), machine, count=2)
    c = unequal.candidates[0]
    assert c.devices == (1, 0)
    assert c.work_share[0] > 0.65 and sum(c.work_share) == pytest.approx(1.0)
    # A memory or load constraint is a hard exclusion, regardless of speed.
    assert _rank(
        graph, "bc", {}, replace(machine, devices=(a, replace(b, free_bytes=0)))
    ).devices == (0,)
    assert _rank(
        graph, "bc", {}, replace(machine, devices=(a, replace(b, compute_processes=2)))
    ).devices == (0,)
    assert not _rank(graph, "pr", {}, machine, count=2).candidates[0].work_share


@pytest.mark.gpu
@pytest.mark.parametrize("directed", [True, False])
def test_unequal_shards_preserve_order_on_real_kernels(monkeypatch, directed):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 2:
            pytest.skip("requires two CUDA devices")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    from easygraph.gpu import _cooperative
    from easygraph.gpu import _cooperative_topology as topology

    n = 2057
    g = eg.DiGraph() if directed else eg.Graph()
    g.add_nodes_from(range(n + 1))
    g.add_weighted_edges_from(
        (i, (i + j) % n, (i + j) % 6 + 1)
        for i in range(n)
        for j in (1, 3, 24, 126, 472)
    )
    # Close triangles through 0 while leaving the final vertex isolated.
    g.add_edge(0, 2, weight=3)
    sources = np.random.default_rng(575).permutation(n + 1)[:135].tolist()
    query = [0] + [v for v in sources if v not in (0, n)][:11] + [n]
    seq = [
        "lcc",
        ("lcc", {"weight": "weight"}),
        "effective_size",
        "efficiency",
        "hierarchy",
        "constraint",
        ("bc", {"sources": sources[:19]}),
        ("closeness", {"sources": sources}),
        ("closeness", {"sources": sources[:9], "weight": "weight"}),
    ]
    baseline = eg.gpu.run(g, seq, devices=[0], output="array")
    unweighted, weighted = (step.value for step in baseline.steps[:2])
    # Among 11 neighbors, 1, 3 and n-1 close a triangle with 2.
    pairs = 110 if directed else 55
    assert unweighted[0] == pytest.approx(3 / pairs)
    mass = np.cbrt([2 * 3 * 3, 4 * 4 * 3, 6 * 2 * 3]).sum() / 6
    assert weighted[0] == pytest.approx(mass / pairs)
    assert weighted[n] == unweighted[n] == 0
    gather = topology.gather_rows
    shards = []

    def observe(pending):
        shards.extend((device, len(part)) for device, part in pending)
        return gather(pending)

    for rates, expected_shards in (
        ((3.0, 1.0), [(1, 10), (0, 3)]),
        ((1.0, 5.0), [(1, 2), (0, 11)]),
    ):
        with eg.gpu.use(devices=[1, 0]), monkeypatch.context() as patch:
            patch.setattr(
                _cooperative.Configuration, "rates", lambda self, ids, op: rates
            )
            result = eg.gpu.run(g, seq, output="array")
            assert len(result.steps) == len(baseline.steps) == len(seq)
            for step, reference in zip(result.steps, baseline.steps):
                assert step.backend == reference.backend == "cooperative"
                assert step.devices == (1, 0) and reference.devices == (0,)
                np.testing.assert_allclose(
                    step.value,
                    reference.value,
                    atol=1.0e-11,
                    rtol=1.0e-9,
                    err_msg=step.operation,
                )
            # Node subsets follow the caller's ordering and remain dictionaries.
            patch.setattr(topology, "gather_rows", observe)
            for weight, expected in ((None, unweighted), ("weight", weighted)):
                shards.clear()
                subset = eg.clustering(g, nodes=query, weight=weight)
                assert shards == expected_shards
                info = eg.gpu.last_execution()
                assert info["backend"] == "cooperative" and info["devices"] == (1, 0)
                assert list(subset) == query
                np.testing.assert_allclose(list(subset.values()), expected[query])


@pytest.mark.parametrize("width", [2, 3, 4, 8, 16])
def test_bit_closeness_uses_whole_source_words_when_they_fit(width):
    devices = tuple(range(width - 1, -1, -1))
    for count in range(32 * (width - 1) + 1, 32 * (width + 7) + 1):
        words = (count + 31) // 32
        for rates in (None, (1.0,) * width, tuple(i + 1.0 for i in devices)):
            pieces = tuple(split_rows(count, devices, rates, tile=32))
            assert tuple(d for d, _, _ in pieces) == devices
            start = 0
            scans = []
            for _, low, high in pieces:
                assert low == start and low % 32 == 0
                assert low < high <= count
                scans.append((high - low + 31) // 32)
                start = high
            assert start == count and sum(scans) == words
            if rates is None:
                assert max(scans) == (words + width - 1) // width
            else:
                assert tuple(scans) == row_counts(words, rates)


def test_bit_closeness_fixed_width_and_ordinary_shards():
    assert tuple(split_rows(66, (1, 0), tile=32)) == ((1, 0, 32), (0, 32, 66))
    assert tuple(split_rows(66, (1, 0))) == ((1, 0, 33), (0, 33, 66))
    for count in (1, 2, 4, 16, 31, 32, 33, 63, 64):
        for rates in (None, (1.0, 2.0, 9.0)):
            expected = tuple(split_rows(count, (3, 2, 0), rates))
            assert tuple(split_rows(count, (3, 2, 0), rates, tile=32)) == expected
