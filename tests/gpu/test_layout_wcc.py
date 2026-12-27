"""Native WCC admission and placement without a CUDA session."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative
from easygraph.gpu import _native_run


def inventory(*sizes, links=()):
    cards = tuple(
        eg.gpu.Device(
            i,
            "GPU",
            "",
            "",
            (8, 0),
            80,
            size,
            free_bytes=size,
            utilization=0,
            compute_processes=0,
            supported=True,
        )
        for i, size in enumerate(sizes)
    )
    return eg.gpu.Inventory(cards, links, len(cards), "test", None, True)


def preview(graph, **options):
    return eg.gpu.run(graph, "wcc", backend="native", dry_run=True, **options)


def test_single_forest_fits_the_selected_card_and_the_fixed_preview():
    n = 100_000
    ring = eg.gpu.from_csr(np.arange(n + 1), np.roll(np.arange(n), -1))
    cards = inventory(244_000_000, 246_000_000)
    plan = preview(ring, count=1, snapshot=cards)
    assert plan.devices == (1,)
    fixed = preview(ring, devices=(1,), snapshot=cards)
    assert fixed.steps[0].memory_per_device == plan.steps[0].memory_per_device
    with pytest.raises(ValueError, match="Insufficient free memory"):
        preview(ring, devices=(0,), snapshot=cards)


def test_one_owner_sends_the_same_vertices_to_seven_partitions(monkeypatch):
    # Work balancing puts each of the seven large rows on its own card.
    # The remaining card owns every target and sends seven copies of each ID.
    n = 80_000
    graph = eg.gpu.from_csr(
        np.minimum(np.arange(n + 8), 7) * n, np.tile(np.arange(7, n + 7), 7)
    )
    extension = SimpleNamespace(_eggpu_weak_replicas=True)
    monkeypatch.setattr(_native_run, "_native", lambda: extension)
    monkeypatch.setenv("EGGPU_WCC_LABEL_WIRE", "u32")
    with pytest.raises(RuntimeError, match="common compatible"):
        preview(
            graph, partition="work", count=8, snapshot=inventory(*([246_000_000] * 8))
        )
    cards = inventory(*([250_000_000] * 8))
    assert preview(graph, partition="work", count=8, snapshot=cards).devices == tuple(
        range(8)
    )
    monkeypatch.setenv("EGGPU_WCC_LABEL_WIRE", "u64")
    with pytest.raises(ValueError, match="Insufficient free memory"):
        preview(graph, partition="work", devices=range(8), snapshot=cards)


@pytest.mark.parametrize("partition", ["vertices", "work"])
def test_directed_projection_must_fit_the_local_extension(monkeypatch, partition):
    # Two disconnected halves. Every arc acquires a reverse in the weak CSR.
    n = 256
    degrees = np.tile(np.repeat([n, 0], n), 2)
    targets = np.tile(np.arange(n, 2 * n), n)
    graph = eg.gpu.from_csr(np.r_[0, degrees.cumsum()], np.r_[targets, targets + 2 * n])
    cards = inventory(242_000_000, 242_000_000)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: cards)
    extension = SimpleNamespace(_eggpu_weak_replicas=False)
    monkeypatch.setattr(_native_run, "_native", lambda: extension)
    with pytest.raises(RuntimeError, match="common compatible"):
        preview(graph, count=2, partition=partition)
    fixed = preview(graph, devices=(0, 1), partition=partition)
    assert fixed.steps[0].memory_per_device > cards.devices[0].free_bytes
    remote = preview(graph, count=2, partition=partition, snapshot=cards)
    extension._eggpu_weak_replicas = True
    current = preview(graph, count=2, partition=partition)
    assert current.devices == remote.devices == (0, 1)
    assert current.steps[0].memory_per_device == remote.steps[0].memory_per_device


def test_legacy_work_preview_matches_prepared_weak_graph(monkeypatch):
    cpp = pytest.importorskip("cpp_easygraph")
    if not getattr(cpp, "_eggpu_csr_range_cuts", False):
        pytest.skip("requires work-balanced host preparation")
    graph = eg.DiGraph()
    graph.add_edges_from([("hub", i) for i in range(9)] + [(0, "hub"), (0, 0)])
    # The reverse edges change the work cut. A loop and a reciprocal pair
    # must each survive the projection without duplicated adjacency.
    options = dict(devices=(1, 0), partition="work")
    weak = eg.gpu.prepare(graph, projection="weak", **options)
    monkeypatch.setattr(_native_run, "_native", lambda: None)
    expected = preview(weak).steps[0].memory_per_device
    assert preview(graph, **options).steps[0].memory_per_device == expected


def test_only_active_host_routes_contribute_to_price():
    graph = eg.gpu.from_csr([0, 1, 1, 1, 1, 1, 1], [2])
    links = tuple(
        eg.gpu.Link(
            a, b, False, "SYS", transfer_gbs=1 if (a, b) in ((0, 1), (2, 3)) else 10
        )
        for a, b in combinations(range(4), 2)
    )
    cards = inventory(*([1 << 30] * 4), links=links)
    assert preview(graph, count=3, snapshot=cards).devices == (0, 2, 3)
