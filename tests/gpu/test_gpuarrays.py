"""Compact graph contracts with CPU-only execution and retained layouts."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _csr_metrics
from easygraph.gpu import _prepared_graph
from easygraph.gpu._compact_workflow import _Execution
from easygraph.gpu._cooperative import Configuration


@pytest.fixture
def host(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    monkeypatch.setattr(_csr_metrics, "_native", lambda: None)


def test_loop_ties_and_isolates_match_public_scores(host):
    graph = eg.gpu.from_coo([0, 1, 3], [1, 1, 3], directed=False, num_nodes=4)
    ordinary = eg.Graph()
    ordinary.add_nodes_from(range(4))
    ordinary.add_edges_from([(0, 1), (1, 1), (3, 3)])
    expected = {
        "effective_size": [0, 0.5, np.nan, 0],
        "efficiency": [0, 1 / 6, np.nan, 0],
    }
    request = dict(nodes=[2, 1, 0, 1, 3], metrics=["efficiency", "effective_size"])
    result = graph.run([*expected, ("ego_metrics", request)])
    for name, scores in expected.items():
        np.testing.assert_equal(list(getattr(eg, name)(ordinary).values()), scores)
        np.testing.assert_equal(result.last(name), scores)
    np.testing.assert_equal(
        result.last("ego_metrics"), [[np.nan, 1 / 6, 0, 0], [np.nan, 0.5, 0, 0]]
    )
    rows = graph.run([("ego_metrics", request)], output="python").last("ego_metrics")
    assert list(rows) == request["metrics"]
    for name in rows:
        assert list(rows[name]) == [2, 1, 0, 3]
        np.testing.assert_equal(
            list(rows[name].values()), [np.nan, expected[name][1], 0, 0]
        )
    assert graph.run([("ego_metrics", {"nodes": []})]).last("ego_metrics").shape == (
        4,
        0,
    )


def test_star_does_not_rescan_the_hub_per_leaf(host, monkeypatch):
    leaves = 4096
    graph = eg.gpu.from_coo([0] * leaves, range(1, leaves + 1), directed=False)
    visits = 0
    iterate = _csr_metrics._Row.__iter__

    def counted(row):
        nonlocal visits
        visits += len(row)
        assert visits <= 8 * leaves
        return iterate(row)

    monkeypatch.setattr(_csr_metrics._Row, "__iter__", counted)
    scores = graph.run([("ego_metrics", {"metrics": ["effective_size", "efficiency"]})])
    size, efficiency = scores.last("ego_metrics")
    np.testing.assert_array_equal(size, [leaves] + [1] * leaves)
    np.testing.assert_array_equal(efficiency, 1)


@pytest.mark.parametrize("directed", [True, False])
def test_predecessors_keep_order_and_warn_once_for_missing_node(directed):
    graph = eg.gpu.from_coo([2, 0, 1], [1, 1, 3], directed=directed, num_nodes=5)
    with pytest.warns(UserWarning, match="Node 9") as caught:
        assert list(graph.predecessors(9)) == []
    assert len(caught) == 1 and graph._reverse is None
    assert list(graph.predecessors(1)) == ([0, 2] if directed else [0, 2, 3])
    assert list(graph.predecessors(4)) == []


@pytest.mark.parametrize("large", [2**53 + 1, np.uint64(2**52 + 1)])
def test_mixed_integer_bound_precedes_symmetry_and_duplicate_resolution(large):
    costs = [large, float(large)]
    with pytest.raises(ValueError, match="FP64"):
        eg.gpu.from_csr([0, 1, 2], [1, 0], costs, directed=False)
    with pytest.raises(ValueError, match="FP64"):
        eg.gpu.from_coo([0, 1], [1, 0], tuple(costs))
    with pytest.raises(ValueError, match="FP64"):
        eg.gpu.from_coo([0, 1], [1, 0], costs, directed=False, duplicates="last")
    valid = [2**52, float(large)]
    for graph in (
        eg.gpu.from_csr([0, 1, 2], [1, 0], valid),
        eg.gpu.from_coo([0, 1], [1, 0], valid),
    ):
        assert graph[0][1]["weight"] == 2**52
        assert graph[1][0]["weight"] == float(large)


@pytest.mark.parametrize("value", [float(2**52 + 1), float(2**63)])
def test_float_patch_on_uint64_keeps_positive_distances_and_degrees(value):
    graph = eg.gpu.from_coo([0], [1], np.array([1], dtype=np.uint64))
    graph.update_weights([(0, 1, float(2**52))])
    assert graph._weight.dtype == np.uint64
    with pytest.raises(ValueError, match="FP64"):
        graph.update_weights([(0, 1, 2**52 + 1)])
    assert graph[0][1]["weight"] == 2**52
    graph.update_weights([(0, 1, value)])
    assert graph._weight.dtype == np.float64
    assert graph[0][1]["weight"] == graph.pred[1][0]["weight"] == value
    assert graph.in_degree() == {0: 0, 1: value}
    assert graph.out_degree() == {0: value, 1: 0}
    assert graph.degree() == eg.gpu.from_coo([0], [1], [value]).degree()
    np.testing.assert_array_equal(
        graph.run("sssp", source=0).last("sssp"), [[0, value]]
    )


@pytest.mark.parametrize("op", ["sssp", "bellman_ford", "closeness"])
def test_weight_edit_between_scipy_sources(host, monkeypatch, op):
    from scipy.sparse import csgraph

    graph = eg.gpu.from_coo([0], [1], [1.0], directed=False)
    original = csgraph.dijkstra
    calls = []

    def edit(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(kwargs["indices"])
        if len(calls) == 1:
            writer.submit(graph.update_weights, [(0, 1, 2.0)]).result(timeout=5)
        return result

    monkeypatch.setattr(csgraph, "dijkstra", edit)
    jobs = [(op, {"sources": [0, 1], "weight": "weight"})]
    with ThreadPoolExecutor(1) as writer:
        try:
            before = graph.run(jobs).last(op)
        except RuntimeError as exc:
            assert "Graph changed" in str(exc)
        else:
            np.testing.assert_equal(
                before, [1, 1] if op == "closeness" else [[0, 1], [1, 0]]
            )
    assert calls
    after = graph.run(jobs).last(op)
    np.testing.assert_equal(
        after, [0.5, 0.5] if op == "closeness" else [[0, 2], [2, 0]]
    )


def test_target_projection_cannot_mix_distances_and_new_weights(monkeypatch):
    from easygraph.gpu import _path_output

    graph = eg.gpu.from_coo([0, 1], [1, 2], [1.0, 3.0])
    original = _path_output.ordered_neighbors

    def edit(*args):
        neighbors = original(*args)
        graph.update_weights([(0, 1, 2.0)])
        return neighbors

    with monkeypatch.context() as patch:
        patch.setattr(_path_output, "ordered_neighbors", edit)
        with pytest.raises(RuntimeError, match="Graph changed"):
            eg.single_source_dijkstra(graph, 0, target=2)
    assert eg.single_source_dijkstra(graph, 0, target=2) == {0: 0, 1: 2, 2: 5}


def test_dense_fallback_releases_rows_and_keeps_source_order(host, monkeypatch):
    from scipy.sparse import csgraph

    graph = eg.gpu.from_coo([0, 0, 2], [1, 2, 1], [4, 0, 1.5], num_nodes=12)
    original = csgraph.dijkstra
    rows = []

    def distances(*args, **kwargs):
        row = original(*args, **kwargs)
        rows.append(ref(row))
        assert sum(r() is not None for r in rows) <= 2
        return row

    monkeypatch.setattr(csgraph, "dijkstra", distances)
    sources = [2, 0, 2, 11, 1, 4, 7, 0]
    expected = np.full((6, 12), np.inf)
    expected[np.arange(6), [2, 0, 11, 1, 4, 7]] = 0
    expected[:2, 1] = 1.5
    expected[1, 2] = 0
    for op in ("sssp", "bellman_ford"):
        jobs = [(op, {"sources": sources})]
        answer = graph.run(jobs).last(op)
        np.testing.assert_array_equal(answer, expected)
        assert answer.flags.c_contiguous and answer.flags.owndata
        assert graph.run([(op, {"sources": []})]).last(op).shape == (0, 12)
        mapping = graph.run(jobs, output="python").last(op)
        assert list(mapping) == [2, 0, 11, 1, 4, 7]
        assert mapping[0] == {0: 0, 1: 1.5, 2: 0}
        assert mapping[11] == {11: 0}
    one = [(eg.multi_source_dijkstra, {"sources": [2, 2]})]
    np.testing.assert_array_equal(graph.run(one).last("sssp"), expected[:1])


def test_prepared_views_without_device_storage_refresh_after_edits():
    class CopyingGraph(eg.Graph):
        @property
        def edges(self):
            return [(u, v, dict(data)) for u, v, data in reversed(super().edges)]

    graph = CopyingGraph()
    graph.add_nodes_from(["left", 5, "isolated"])
    graph.add_edge("left", 5, weight=2)
    graph.add_edge(5, 5, weight=4)
    state = _prepared_graph.PreparedGraph(graph, None)
    old = state.csr("weight")[2]
    graph["left"][5]["weight"] = 11
    state.refresh()
    assert state.labels == ("left", 5, "isolated")
    np.testing.assert_equal(old, [2, 2, 4])
    np.testing.assert_equal(state.csr("weight")[2], [11, 11, 4])
    np.testing.assert_equal(state.edges("weight")[2], [4, 11])

    compact = eg.gpu.from_coo([0], [1], [3])
    state = _prepared_graph.PreparedGraph(compact, None)
    state.profile = eg.gpu.graph_profile(compact)
    compact.update_weights([(0, 1, 1)])
    state.refresh()
    assert state.profile is None
    np.testing.assert_equal(state.csr("weight")[2], [1])


@pytest.mark.parametrize("devices", [(0,), (1, 0)])
def test_bounded_patches_refresh_every_replica_and_preserve_topology(
    monkeypatch, devices
):
    # Exercise the real retention policy with host arrays standing in for uploads.
    monkeypatch.setattr(_prepared_graph, "_PATCH_BYTES", 4 * 3)
    graph = eg.gpu.from_coo([0] * 32, range(1, 33), np.ones(32, "u1"))
    config = Configuration(devices, 4096)
    cache, state = config.cache, config.state(graph)
    request = _prepared_graph.RequestGraph(state, "weight")
    topology = request.host_cache("rows", object, dependency=None)
    key = devices if len(devices) > 1 else devices[0]
    token = (state.key, "weight", key, ("compiled.csr", False))
    index = SimpleNamespace(_device_allocation=(1, 128))
    cache.get(state.key, None, devices[0], "forward.i32", lambda: index)

    def build(*args):
        weights = args[len(devices) + 2]
        copies = [weights.copy() for _ in devices]

        def update(positions, values):
            for costs in copies:
                costs[slice(None) if positions is None else positions] = values

        return SimpleNamespace(
            copies=copies,
            _update_costs=update,
            _update_shape=(33, 32),
            _device_allocation=(2, 32),
            _device_allocations=((2, 32),) * len(devices),
        )

    def read():
        query = _Execution(
            graph._mutation_generation,
            None,
            config,
            graph,
            build,
            None,
            devices,
            [("sssp", {"weighted": True})],
            [],
            None,
            True,
            [],
            snapshot=len(devices) > 1,
        )
        with state.lock, cache.request():
            state.refresh()
            return query._obtain_layout()[0]

    first = read()
    graph.update_weights([(0, 1, 3)])
    graph.update_weights([(0, 2, 0), (0, 1, 4)])
    assert read() is first
    assert cache.patched_elements == 2 * len(devices)
    for costs in first.copies:
        np.testing.assert_equal(costs, [4, 0] + [1] * 30)
    graph.update_weights([(0, 1, 8)])
    state.refresh()
    assert token in cache.pending
    state.profile = eg.gpu.graph_profile(graph)
    weighted = request.host_cache("rows", object)
    for value in range(2, 102):
        graph.update_weights([(0, 2, value), (0, 3, value + 1)])
    assert state._patches is None
    final = read()
    for costs in final.copies:
        np.testing.assert_equal(costs, [8, 101, 102] + [1] * 29)
    assert not cache.pending and state.generation == graph._mutation_generation
    assert state.profile is None
    assert request.host_cache("rows", object, dependency=None) is topology
    assert request.host_cache("rows", object) is not weighted
    assert cache.borrow_topology(state.key, devices[0], "forward.i32") is index
    graph.update_weights([(0, 1, 1)])
    assert read() is final
    for costs in final.copies:
        assert costs[0] == 1
