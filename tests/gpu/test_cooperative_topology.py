"""Regression cases that distinguish directed/weighted CUDA semantics."""

import numpy as np
import pytest


@pytest.fixture(params=[1, 2])
def backend(request):
    cupy = pytest.importorskip("cupy")
    try:
        available = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        available = 0
    if available < request.param:
        pytest.skip(f"requires {request.param} visible CUDA devices")
    import easygraph as eg

    from easygraph import gpu

    gpu.enable(devices=range(request.param))
    try:
        yield eg
    finally:
        gpu.disable()


@pytest.mark.gpu
def test_directed_reciprocal_weights_and_core(backend):
    nx = pytest.importorskip("networkx")
    eg = backend
    edges = [
        ("a", "b", 1.25),
        ("b", "a", -0.75),
        ("b", "c", 2.25),
        ("c", "a", 0.25),
        ("d", "e", 1.0),
        ("e", "d", 3.5),
        ("a", "d", -0.5),
        ("f", "d", 1.0),
    ]
    g, ref = eg.DiGraph(), nx.DiGraph()
    for target in (g, ref):
        target.add_nodes_from(["e", "a", "isolated", "b", "d", "f", "c"])
        for u, v, w in edges:
            target.add_edge(u, v, cost=w)
    expected = nx.clustering(ref, weight="cost")
    actual = eg.clustering(g, weight="cost")
    assert actual.keys() == expected.keys()
    np.testing.assert_allclose([actual[v] for v in ref], [expected[v] for v in ref])
    assert eg.clustering(g, nodes="a", weight="cost") == pytest.approx(expected["a"])
    assert list(eg.clustering(g, nodes=["f", "a", "missing"])) == ["f", "a"]
    assert eg.k_core(g) == [nx.core_number(ref)[v] for v in g]
    assert {frozenset(c) for c in eg.strongly_connected_components(g)} == {
        frozenset(c) for c in nx.strongly_connected_components(ref)
    }
    g["b"]["a"]["cost"] = 4.0
    ref["b"]["a"]["cost"] = 4.0
    assert eg.clustering(g, nodes="a", weight="cost") == pytest.approx(
        nx.clustering(ref, nodes="a", weight="cost")
    )


@pytest.mark.gpu
@pytest.mark.parametrize("algorithm", ["kruskal", "prim", "boruvka"])
def test_spanning_forest_ties_attributes_and_nan(backend, algorithm):
    eg = backend
    g = eg.Graph()
    g.add_nodes_from([7, 11, "alone", "four", 2])
    for u, v, w in [(7, 11, 1.25), (11, 2, 1.25), (2, 7, -0.5), (7, "four", np.nan)]:
        g.add_edge(u, v, cost=w, description=f"{u}-{v}")
    with pytest.raises(ValueError, match="NaN"):
        eg.minimum_spanning_tree(g, weight="cost", algorithm=algorithm)
    result = eg.minimum_spanning_tree(
        g, weight="cost", algorithm=algorithm, ignore_nan=True
    )
    assert set(result.nodes) == set(g.nodes)
    assert len(result.edges) == 2
    assert sum(data["cost"] for _, _, data in result.edges) == pytest.approx(0.75)
    assert all(data == g[u][v] for u, v, data in result.edges)


@pytest.mark.gpu
def test_competing_minimum_edges_on_distinct_shards(backend):
    g = backend.Graph()
    g.add_nodes_from(range(5))
    for u, v, w in [
        (0, 1, 8),
        (0, 2, 1),
        (0, 3, 8),
        (0, 4, 5),
        (1, 2, 8),
        (1, 3, 3),
        (1, 4, 3),
        (2, 3, 5),
        (2, 4, 2),
        (3, 4, 7),
    ]:
        g.add_edge(u, v, weight=w)
    result = backend.minimum_spanning_tree(g)
    assert len(result.edges) == 4
    assert sum(data["weight"] for _, _, data in result.edges) == 9


@pytest.mark.gpu
def test_weighted_hub_segments_preserve_triangles(backend):
    nx = pytest.importorskip("networkx")
    # The hub's adjacency exceeds one work segment. The other vertices use
    # the ordinary one-warp path, with mixed reciprocal and one-way arcs.
    g, ref = backend.DiGraph(), nx.DiGraph()
    for graph in (g, ref):
        graph.add_nodes_from(range(602))
        for i in range(1, 602):
            graph.add_edge(0, i, cost=1.5)
            graph.add_edge(i, 1 + i % 601, cost=-0.25 if i % 4 else 0.75)
            if i % 3 == 0:
                graph.add_edge(i, 0, cost=0.875)
    expected = nx.clustering(ref, weight="cost")
    actual = backend.clustering(g, weight="cost")
    np.testing.assert_allclose(
        [actual[v] for v in ref], [expected[v] for v in ref], rtol=1e-12, atol=1e-14
    )


@pytest.mark.gpu
def test_simple_triangle_counts_share_path_topology_after_edits(backend):
    nx = pytest.importorskip("networkx")
    eg = backend
    g, ref = eg.Graph(), nx.Graph()
    for obj in (g, ref):
        obj.add_nodes_from(range(1030))
        obj.add_edges_from(
            [(i, (i + j) % 1027) for j in (1, 2, 4, 19) for i in range(1027)]
        )
    eg.bfs(g, 0)
    before = eg.gpu.cache_info()
    actual = eg.clustering(g)
    after = eg.gpu.cache_info()
    assert actual == pytest.approx(nx.clustering(ref), abs=1.0e-13)
    assert after["hits"] > before["hits"]
    assert after["prepared_bytes"] == before["prepared_bytes"]
    for u, v in [(0, 3), (2, 2)]:
        g.add_edge(u, v)
        ref.add_edge(u, v)
        assert eg.clustering(g) == pytest.approx(nx.clustering(ref), abs=1.0e-13)


@pytest.mark.gpu
def test_repeated_sparse_coefficients_have_no_shared_results(backend):
    eg = backend
    g = eg.Graph()
    g.add_edges_from([(i, i + 1) for i in range(4096)])
    first = eg.clustering(g)
    assert not any(first.values())
    first.clear()
    assert eg.clustering(g) == dict.fromkeys(g, 0.0)
    g.add_edge(0, 2)
    result = eg.clustering(g)
    assert result[0] == 1.0 and result[1] == 1.0 and result[2] == pytest.approx(1 / 3)
    result[0] = 99
    assert eg.clustering(g)[0] == 1.0


@pytest.mark.gpu
def test_resident_forest_stable_cuts_long_chains_and_weight_changes(
    backend, monkeypatch
):
    from easygraph.gpu import _forest
    from easygraph.gpu._cooperative import current

    active = current().requested
    # The cheapest edges form two long decreasing chains plus isolates.
    # The remaining edges introduce many ties and cross the device cut.
    n = 2051
    g = backend.Graph()
    nodes = [f"v-{i}" for i in range(2 * n + 4)]
    g.add_nodes_from(nodes)
    for offset in (0, n):
        for gap in (1, 3, 7, 17):
            g.add_weighted_edges_from(
                [
                    (
                        nodes[offset + i],
                        nodes[offset + i + gap],
                        n - i if gap == 1 else 3 * n + (i % 3),
                    )
                    for i in range(n - gap)
                ]
            )
    g.add_edge(nodes[-2], nodes[-2], weight=-3)
    import os

    from easygraph.gpu._cooperative_cuda import cooperative_blocks

    if not all(cooperative_blocks(os.getpid(), d) for d in active):
        pytest.skip("requires cooperative groups")
    resident = _forest.run
    evidence = []

    def checked(*args):
        ranked = resident(*args)
        assert ranked is not None
        evidence.append(tuple(args[1]))
        return ranked

    monkeypatch.setattr(_forest, "run", checked)
    for i, algo in enumerate(("kruskal", "boruvka", "prim")):
        tree = backend.minimum_spanning_tree(g, algorithm=algo)
        assert evidence[-1] == tuple(active)
        assert len(tree.edges) == 2 * n - 2
        if not i:
            assert sum(row["weight"] for _, _, row in tree.edges) == n * (n + 1) - 2
        else:
            assert tree.has_edge(nodes[0], nodes[17])
        with monkeypatch.context() as local:
            from easygraph.gpu import _prepared_graph

            local.setattr(_forest, "run", lambda *args: None)
            local.setattr(_prepared_graph, "_native", lambda: None)
            ref = backend.minimum_spanning_tree(g, algorithm=algo)
        assert tree.edges == ref.edges
        assert list(tree) == nodes and tree.degree()[nodes[-2]] == 0
        g[nodes[0]][nodes[17]]["weight"] = -1 - i
    assert len(evidence) == 3


def test_native_prim_order_matches_heap_and_rejects_invalid_cuts(monkeypatch):
    from easygraph.gpu import _prepared_graph
    from easygraph.gpu._cooperative_topology import _forest_prim

    native = getattr(_prepared_graph._native(), "_graph_prim_order", None)
    if native is None:
        pytest.skip("optional host extension")
    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    rng = np.random.default_rng(9202)
    for n in (130, 257, 32773):
        # Two trees with disjoint roots and one isolated vertex.
        u = np.arange(n - 3, dtype=np.int64)
        v = np.array([rng.integers(i + 1, n - 2) for i in u], dtype=np.int64)
        if n > 200:
            v[1::4] = n - 2
        ranked = rng.permutation(len(u)).astype(np.int64)
        chosen = rng.permutation(len(u)).astype(np.int64)
        expected = _forest_prim(n, u, v, ranked, chosen)
        np.testing.assert_array_equal(native(n, u, v, ranked, chosen), expected)
        for value in (-1, len(u), chosen[1]):
            invalid = chosen.copy()
            invalid[0] = value
            with pytest.raises(ValueError):
                native(n, u, v, ranked, invalid)


@pytest.mark.gpu
@pytest.mark.parametrize("path", ["paired", "sharded", "one_step"])
def test_strong_components_with_hubs_one_way_cuts_and_relabeling(
    backend, path, monkeypatch
):
    from easygraph.gpu import _relaxation
    from easygraph.gpu import _strong

    nx = pytest.importorskip("networkx")
    monkeypatch.setattr(_strong, "_SPLIT_ARCS", 1)
    if path != "paired":
        monkeypatch.setattr(_strong, "strong", lambda *args: None)
    if path == "one_step":
        monkeypatch.setattr(_relaxation, "cooperative_blocks", lambda *args: 0)
    # A large strongly connected hub, small cycles in a chain, an isolated
    # loop and a singleton. Labels deliberately differ from the row IDs.
    rng = np.random.default_rng(697)
    nodes = [f"v{i}" for i in rng.permutation(773)]
    edges = [(i, (i + 1) % 513) for i in range(513)]
    edges += [(i, (i * 17 + j) % 513) for i in range(513) for j in range(7)]
    edges += [(0, v) for v in range(1, 513)]
    for i in range(513, 769, 4):
        edges += [(i + j, i + (j + 1) % 4) for j in range(4)]
        edges.append((i - 1, i))
    edges += [(768, 769), (770, 770), (771, 513)]
    order = [nodes[i] for i in rng.permutation(len(nodes))]
    g = backend.DiGraph()
    ref = nx.DiGraph()
    for graph in [g, ref]:
        graph.add_nodes_from(order)
        graph.add_edges_from((nodes[i], nodes[j]) for i, j in edges)
    position = {v: i for i, v in enumerate(order)}
    for update in (False, True):
        if update:
            # Closing this gap merges all cycles but keeps the sink separate.
            for graph in [g, ref]:
                graph.add_edge(nodes[768], nodes[0])
        expected = {frozenset(group) for group in nx.strongly_connected_components(ref)}
        labels = np.empty(len(nodes), dtype=np.int32)
        for group in expected:
            ids = [position[v] for v in group]
            labels[ids] = min(ids)
        run = backend.gpu.run(
            g, ["scc", ("pr", {"max_iter": 5, "tol": 0}), "scc"], output="array"
        )
        assert all(step.backend == "cooperative" for step in run.steps)
        for step in run.steps[::2]:
            np.testing.assert_array_equal(step.value, labels)
        groups = backend.strongly_connected_components(g)
        assert {frozenset(group) for group in groups} == expected


@pytest.mark.gpu
@pytest.mark.parametrize("spokes", [96, 640])
def test_scc_priority_preserves_minimum_ids_on_both_sides_of_worklist_limit(
    backend, monkeypatch, spokes
):
    from easygraph.gpu import _strong

    monkeypatch.setattr(_strong, "_PRIORITY_NODES", 1)
    monkeypatch.setattr(_strong, "_PACK_NODES", 1)
    monkeypatch.setattr(_strong, "_SPLIT_ARCS", 1)
    # Vertex zero is isolated. The hub has the highest product of degrees
    # but the minimum of its SCC is 1. The other SCCs form a one-way chain.
    n = 1001
    hub = spokes
    arcs = [(hub, i) for i in range(1, hub)]
    arcs.extend((i, hub) for i in range(1, hub))
    arcs += [(hub - 1, 1), (hub, hub + 1)]
    expected = np.arange(n, dtype=np.int32)
    expected[1 : hub + 1] = 1
    for i in range(hub + 1, n, 4):
        arcs += [(i, i + 1), (i + 1, i + 2), (i + 2, i + 3), (i + 3, i)]
        expected[i : i + 4] = i
        if i + 4 < n:
            arcs.append((i + 3, i + 4))
    graph = backend.DiGraph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(arcs)
    for close in (False, True):
        if close:
            graph.add_edge(n - 1, 1)
            expected[1:] = 1
        run = backend.gpu.run(graph, ["scc", "scc"], output="array")
        for step in run.steps:
            assert step.backend == "cooperative"
            np.testing.assert_array_equal(step.value, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("reverse", [False, True])
def test_order_hint_cannot_hide_a_cross_partition_cycle(backend, reverse):
    from scipy.sparse import csr_matrix

    n = 32779
    # A short arc in the opposite direction closes a three-vertex cycle
    # across the partition boundary. It is absent from most row samples.
    p = n // 2 - 1
    for cycle in (False, True):
        a = np.arange(1, n, dtype=np.int32)
        b = a - 1
        if cycle:
            a, b = np.r_[a, p], np.r_[b, p + 2]
        # A self-loop creates no additional SCC members.
        a, b = np.r_[a, 13], np.r_[b, 13]
        if reverse:
            a, b = b, a
        m = csr_matrix((np.ones(len(a), dtype=np.uint8), (a, b)), shape=(n, n))
        graph = backend.gpu.from_csr(m.indptr, m.indices)
        expected = np.arange(n, dtype=np.int32)
        if cycle:
            expected[p : p + 3] = p
        result = graph.run("scc").steps[0]
        assert result.backend == "cooperative"
        np.testing.assert_array_equal(result.value, expected)
