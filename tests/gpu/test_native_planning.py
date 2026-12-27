"""Native placement must preserve the public row order without building Python rows."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative as engine
from easygraph.gpu import _pipeline
from easygraph.gpu import _planner
from easygraph.gpu._prepared_graph import PreparedGraph


cpp = pytest.importorskip("cpp_easygraph")
if not hasattr(cpp, "_graph_native_profile"):
    pytest.skip("requires the native planning helpers", allow_module_level=True)


def _no_views(monkeypatch):
    def unexpected(graph):
        pytest.fail("materialized the public native views while planning")

    for name in ("adj", "nodes", "edges"):
        monkeypatch.setattr(cpp.Graph, name, property(unexpected))


@pytest.mark.parametrize("kind", [eg.GraphC, eg.DiGraphC, cpp.Graph, cpp.DiGraph])
def test_native_samples_and_revisions(kind, monkeypatch):
    graph = kind()
    graph.add_nodes_from(["hub", 10, ("end", 1), "isolate", -3, *range(20, 100)])
    graph.add_edges_from([("hub", i) for i in range(20, 100)])
    graph.add_edges_from([(21, 10), (10, -3), (-3, ("end", 1)), (-3, -3)])
    graph.add_edge(23, 99, cost=2.5)
    state = PreparedGraph(graph, None)
    budgets = (0, 1, 2, 3, 11, 48, 90, 127, 4096, 2**66)

    for revision in range(2):
        # Replay the original adjacency-based implementation as an oracle.
        with monkeypatch.context() as ref:
            ref.delattr(cpp, "_graph_native_profile")
            ref.delattr(cpp, "_graph_native_arc_count")
            profiles = [_planner._profile(graph, b) for b in budgets]
            limit = _pipeline._budget((graph,), 0.25, "cost")
        with monkeypatch.context() as fast:
            _no_views(fast)
            for warm in (False, True):
                assert _pipeline._budget((graph,), 0.25, "cost") == limit
                assert _planner._profile(graph, sizing_only=True) == profiles[0]
                for b, expected in zip(budgets, profiles):
                    assert _planner._profile(graph, b, prepared=state) == expected
                if not warm:
                    with pytest.raises(ValueError, match="no materialized CSR"):
                        cpp.cpp_graph_csr_arrays(graph)
                    row, col, cost = state.csr("cost")
            assert state.labels == tuple(graph)
            assert state.csr("cost")[2] is cost and not cost.flags.writeable
            assert row[-1] == len(col) == profiles[-1].arcs
        if not revision:
            old = cost
            graph[23][99]["cost"] = 8
            graph.remove_node(10)
            with pytest.raises(RuntimeError, match="Graph changed"):
                _planner._profile(graph, prepared=state)
            state.refresh()
    assert old.max() == 2.5 and cost.max() == 8


@pytest.fixture
def inventory():
    cards = tuple(
        eg.gpu.Device(
            i,
            "Test",
            "",
            "",
            (8, 0),
            64,
            8 << 30,
            free_bytes=8 << 30,
            supported=True,
            utilization=0,
            compute_processes=0,
        )
        for i in (0, 1)
    )
    return eg.gpu.Inventory(cards, (), 2, "test", None, True)


@pytest.mark.parametrize("kind", [eg.GraphC, eg.DiGraphC, cpp.Graph, cpp.DiGraph])
@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, (0,)),
        ({"count": 2}, (0, 1)),
        ({"devices": (1,)}, (1,)),
        ({"devices": (1, 0)}, (1, 0)),
    ],
)
def test_native_preview_and_dispatch(kind, options, expected, inventory, monkeypatch):
    graph = kind()
    graph.add_edge("s", ("end", 1), cost=1.25)
    _no_views(monkeypatch)
    plan = eg.gpu.run(
        graph, "pr", dry_run=True, snapshot=inventory, beta=0.5, **options
    )
    assert plan.devices == expected
    if "devices" not in options:
        assert (
            eg.gpu.recommend(graph, "pr", snapshot=inventory, **options).devices
            == expected
        )

    def run(op, prepared, devices, **kwargs):
        assert op == "pr" and devices == expected
        assert (prepared.csr("cost")[2] == 1.25).all()
        return np.zeros(prepared.n)

    # Exercise normal public dispatch, replacing only device access and the kernel.
    with eg.gpu.use(cache_bytes=0, **options):
        config = engine.current()
        config.devices = config.requested or (0, 1)
        config.record_inventory(inventory)
        monkeypatch.setattr(config, "probe", lambda: config.devices)
        monkeypatch.setattr(config, "compatible", lambda devices: True)
        monkeypatch.setattr(engine, "_executor", lambda group: SimpleNamespace(run=run))
        assert eg.pagerank(graph, weight="cost") == [0.0, 0.0]
        assert eg.gpu.last_execution()["devices"] == expected


def test_native_eligibility_and_legacy_extension(inventory, monkeypatch):
    g = eg.GraphC()
    g.add_edge(0, 1)
    for offline in (replace(inventory, devices=()), replace(inventory, cupy=False)):
        assert not eg.gpu.recommend(g, "pr", snapshot=offline).devices
        assert not eg.gpu.run(g, "pr", snapshot=offline, dry_run=True).devices
        with pytest.raises(ValueError):
            eg.gpu.run(g, "pr", snapshot=offline, dry_run=True, devices=(0,))
    assert not eg.gpu.recommend(g, "scc", snapshot=inventory).devices
    assert not eg.gpu.recommend(eg.DiGraphC(), "mst", snapshot=inventory).devices
    for option in ({"n_workers": 1}, {"weight": object()}):
        assert not eg.gpu.recommend(g, "pr", snapshot=inventory, **option).devices
    monkeypatch.delattr(cpp.Graph, "_gpu_csr")
    assert not eg.gpu.recommend(g, "pr", snapshot=inventory).devices
    assert not eg.gpu.run(g, "pr", snapshot=inventory, dry_run=True).devices
    for option in ({"count": 1}, {"devices": (1, 0)}):
        with pytest.raises(_planner._NoPlacement, match="Rebuild"):
            eg.gpu.run(g, "pr", snapshot=inventory, dry_run=True, **option)
        with eg.gpu.use(**option), pytest.raises(RuntimeError, match="Rebuild"):
            eg.pagerank(g)


def test_custom_native_subclass_uses_its_public_view():
    class Custom(eg.GraphC):
        @property
        def adj(self):
            return {0: {}, 1: {}}

    graph = Custom()
    graph.add_edge(0, 1)
    assert eg.gpu.graph_profile(graph).arcs == 0
    assert _pipeline._budget((graph,), 0.5, "cost") == 512
