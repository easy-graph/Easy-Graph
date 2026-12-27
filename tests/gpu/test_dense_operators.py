"""Dense workflow contract against independent public, label-based results."""

import numpy as np
import pytest

import easygraph as eg


def _devices(count):
    pytest.importorskip("cupy")
    cards = tuple(d.id for d in eg.gpu.info().devices if d.supported)
    if len(cards) < count:
        pytest.skip("insufficient supported CUDA devices")
    return cards[:count]


@pytest.fixture(params=[0, 1, 2], ids=["fallback", "single", "pair"])
def placement(request, monkeypatch):
    if request.param == 0:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        return {}
    return {"devices": _devices(request.param)}


def _sample(directed=False):
    g = eg.DiGraph() if directed else eg.Graph()
    g.add_nodes([7, "a", 99, 18, "b", "c", "isolated"])
    g.add_weighted_edges_from(
        [(7, "a", 1), ("a", 99, 2), (99, 7, 6), (99, 18, 4), ("b", "c", 5)]
    )
    return g


def _verify_placement(step, placement):
    assert step.devices == placement.get("devices", ()), step.operation
    if placement:
        assert step.backend == "cooperative", (step.operation, step.reason)
    else:
        assert step.backend == "default", step.operation


def _verify(r, expected, placement, dtype=np.float64):
    value = r.value
    assert isinstance(value, np.ndarray) and value.dtype == dtype, r.operation
    np.testing.assert_allclose(
        value, expected, atol=1e-12, rtol=1e-10, err_msg=r.operation
    )
    _verify_placement(r, placement)


@pytest.mark.parametrize("compact", [False, True])
def test_effective_size_rational_ties_and_tiled_hubs(placement, compact):
    # Three stars with different degrees and alter ties have the same
    # effective size, 5/3. The large separate star also exercises tiled rows.
    from itertools import combinations
    from itertools import islice

    centers, edges = [], []
    start = 0
    for d, t in ((3, 2), (6, 13), (36, 618), (160, 0)):
        alters = range(start + 1, start + d + 1)
        centers.append(start)
        edges.extend((start, a) for a in alters)
        edges.extend(islice(combinations(alters, 2), t))
        start += d + 1
    n = start + 1
    if compact:
        left, right = zip(*edges)
        g = eg.gpu.from_coo(left, right, num_nodes=n, directed=False)
    else:
        g = eg.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(edges)
    neighbors = [set() for _ in range(n)]
    for i, j in edges:
        neighbors[i].add(j)
        neighbors[j].add(i)
    expected = []
    for row in neighbors:
        d = len(row)
        shared = sum(len(row & neighbors[v]) for v in row)
        expected.append((d * d - shared) / d if d else np.nan)
    assert [expected[v] for v in centers] == [5 / 3] * 3 + [160]
    tasks = [
        ("effective_size", {"weight": None}),
        ("ego_metrics", {"metrics": ("effective_size", "constraint"), "weight": None}),
    ]
    with eg.gpu.use(**placement):
        run = eg.gpu.run(g, tasks, output="array")
        for step in run.steps:
            _verify_placement(step, placement)
            sizes = step.value if step.operation == "effective_size" else step.value[0]
            np.testing.assert_array_equal(sizes, expected)
        subset = eg.gpu.run(
            g,
            [("ego_metrics", {"nodes": centers[::-1], "metrics": ("effective_size",)})],
        ).last("ego_metrics")
        assert list(subset["effective_size"].items()) == [
            (v, expected[v]) for v in centers[::-1]
        ]


def test_array_workflow_with_labels_sources_and_isolates(placement):
    from collections.abc import Mapping
    from functools import partial

    from easygraph._gpu_context import call_without_gpu

    g = _sample()
    names = [n for n in eg.gpu.operators() if n not in ("mst", "scc", "wcc")]
    sequence = []
    expected = {}
    for op in names:
        params = {}
        if op in ("sssp", "bellman_ford"):
            params = dict(sources=["a", 99, "a"], weight="weight")
        elif op == "closeness":
            params = dict(sources=[18, "b", 7, 18])
        elif op in ("bfs", "dijkstra"):
            params = dict(source="a")
            if op == "dijkstra":
                params["weight"] = "weight"
        sequence.append((op, params))
        getter = getattr(eg, eg.gpu.operators()[op])
        value = call_without_gpu(partial(getter, g, **params))
        if op in ("sssp", "bellman_ford"):
            value = [[value[s].get(v, np.inf) for v in g] for s in ("a", 99)]
        elif hasattr(value, "get"):
            value = [value.get(v, -1 if op == "bfs" else np.inf) for v in g]
        expected["pr" if op == "pagerank" else op] = value
    plan = eg.gpu.run(g, sequence, output="array", dry_run=True, **placement)
    run = eg.gpu.run(g, sequence, output="array", **placement)
    for step in run.steps:
        _verify(
            step,
            expected[step.operation],
            placement,
            {"bfs": np.int32, "kcore": np.int64}.get(step.operation, np.float64),
        )
    assert plan.retained_array_bytes == sum(s.value.nbytes for s in run.steps)
    public = eg.clustering(g)
    assert isinstance(public, Mapping)
    assert set(public) == set(g)
    assert float(public[99]) == 1 / 3
    np.testing.assert_array_equal([public[v] for v in g], expected["lcc"])


def test_component_labels_use_first_vertex_in_iteration_order(placement):
    g = _sample(directed=True)
    run = eg.gpu.run(g, ["wcc", "scc"], output="array", **placement)
    _verify(run.steps[0], [0, 0, 0, 0, 4, 4, 6], placement, np.int32)
    _verify(run.steps[1], [0, 0, 0, 3, 4, 5, 6], placement, np.int32)
    run.last("scc")[0] = 5
    _verify(
        eg.gpu.run(g, "scc", output="array", **placement).steps[0],
        [0, 0, 0, 3, 4, 5, 6],
        placement,
        np.int32,
    )


@pytest.mark.parametrize("algorithm", ["kruskal", "prim", "boruvka"])
def test_dense_forest_skips_graph_construction(placement, monkeypatch, algorithm):
    from easygraph.gpu import _cooperative_topology

    g = _sample()

    def forbidden(*a, **k):
        raise AssertionError("unnecessary graph construction")

    monkeypatch.setattr(_cooperative_topology, "_materialize", forbidden)
    sequence = [("mst", dict(algorithm=algorithm))]
    plan = eg.gpu.run(g, sequence, output="array", dry_run=True, **placement)
    tree = eg.gpu.run(g, sequence, output="array", **placement).steps[0]
    _verify_placement(tree, placement)
    result = tree.value
    assert result.dtype == np.int64 and result.shape == (4, 2)
    assert sorted(tuple(sorted(row)) for row in result) == [
        (0, 1),
        (1, 2),
        (2, 3),
        (4, 5),
    ]
    if placement:
        step = eg.gpu.run(g, sequence, output="cupy", **placement).steps[0]
        assert step.output_path == ("upload" if algorithm == "prim" else "device")
        np.testing.assert_array_equal(step.value.get(), result)
    assert plan.retained_array_bytes == 16 * (len(g) - 1) >= result.nbytes
    empty = eg.Graph()
    empty.add_nodes(["only", 3])
    assert eg.gpu.run(empty, sequence, output="array", **placement).last(
        "mst"
    ).shape == (0, 2)


def test_preview_and_run_reject_lossy_dense_requests():
    for g, seq in [
        (_sample(), [("clustering", {"nodes": [7]})]),
        (_sample(), [("dijkstra", {"source": 7, "target": 18})]),
        (_sample(True), "mst"),
    ]:
        for dry in (True, False):
            with pytest.raises(ValueError, match="array output"):
                eg.gpu.run(g, seq, output="array", dry_run=dry)


@pytest.mark.parametrize("compact", [False, True])
def test_structural_hole_columns_use_public_first_occurrence_order(placement, compact):
    if compact:
        g = eg.gpu.from_csr([0, 2, 3, 4, 5, 5], [1, 2, 2, 0, 0], [2, 1, 4, 3, 1])
        subset = [4, 2, 0, 2]
    else:
        g = _sample(True)
        subset = ["isolated", 99, 7, 99]
    ids = list(dict.fromkeys(subset))
    names = ("hierarchy", "effective_size", "efficiency", "constraint")
    with eg.gpu.use(**placement):
        reference = eg.gpu.ego_metrics(g, weight="weight")
    expected = np.array([[reference[k][i] for i in ids] for k in names])

    def sequence():
        yield "ego_metrics", dict(nodes=iter(subset), metrics=names, weight="weight")
        for name in names:
            yield name, dict(nodes=iter(subset), weight="weight")
        yield "ego_metrics", dict(nodes=[], metrics=["constraint"])
        yield "effective_size", dict(nodes=[])

    plan = eg.gpu.run(g, list(sequence()), output="array", dry_run=True, **placement)
    assert [step.array_bytes for step in plan.steps] == [expected.nbytes] + [
        len(ids) * 8
    ] * 4 + [0, 0]
    results = eg.gpu.run(g, list(sequence()), output="array", cycles=2, **placement)
    assert len(results.steps) == 14
    for offset in (0, 7):
        trial = results.steps[offset : offset + 7]
        _verify(trial[0], expected, placement)
        for row, step in zip(expected, trial[1:5]):
            _verify(step, row, placement)
        assert trial[5].value.shape == (1, 0)
        assert trial[6].value.shape == (0,)
    for dry in (False, True):
        with pytest.raises(ValueError, match="belong"):
            eg.gpu.run(
                g,
                [("ego_metrics", dict(nodes=[-1]))],
                output="array",
                dry_run=dry,
                **placement,
            )


def test_indexed_sequence_distinguishes_graph_outputs_and_cycles(placement):
    left = _sample()
    right = _sample(directed=True)
    compact = eg.gpu.from_csr([0, 1, 2, 3, 3], [1, 2, 3])
    steps = [
        (0, "bfs"),
        (2, "dijkstra"),
        (1, "scc"),
        (1, "bfs", {"source": 18}),
        (2, "bfs"),
        (0, "bfs", {"source": "b"}),
    ]
    opts = dict(
        cycles=2, graph_sources=[7, "a", 1], output="array", beta=0.2, **placement
    )
    graphs = (left, right, compact)
    preview = eg.gpu.run(graphs, steps, dry_run=True, **opts)
    result = eg.gpu.run(graphs, steps, **opts)
    assert len(result.steps) == 12
    assert [(p.graph_index, p.operation) for p in preview.steps] == [
        (x[0], x[1]) for x in steps
    ]
    assert preview.retained_array_bytes == sum(s.value.nbytes for s in result.steps)
    assert result.cache["retention"] == "planned"
    assert [(s.cycle, s.graph_index, s.operation) for s in result.steps] == [
        (cycle, item[0], item[1]) for cycle in range(2) for item in steps
    ]
    expected = [
        [0, 1, 1, 2, -1, -1, -1],
        [np.inf, 0, 1, 2],
        [0, 0, 0, 3, 4, 5, 6],
        [-1, -1, -1, 0, -1, -1, -1],
        [-1, 0, 1, 2],
        [-1, -1, -1, -1, 0, 1, -1],
    ]
    for step, values in zip(result.steps, expected * 2):
        _verify_placement(step, placement)
        np.testing.assert_array_equal(step.value, values)
    follow = eg.gpu.run(left, "bfs", source=7, **placement).steps[0]
    _verify_placement(follow, placement)
    assert (follow.cycle, follow.graph_index) == (0, 0)
    assert follow.value == {7: 0, "a": 1, 99: 1, 18: 2}
    assert result.last("bfs", graph_index=0) is result.last("bfs")
    np.testing.assert_array_equal(result.last("bfs", graph_index=1), expected[3])
    np.testing.assert_array_equal(result.last("bfs", graph_index=2), expected[4])
    np.testing.assert_array_equal(result.last("bfs"), expected[5])
    with pytest.raises(KeyError):
        result.last("scc", graph_index=0)


def test_malformed_multigraph_plan_fails_before_any_execution(monkeypatch):
    from easygraph.gpu import _cooperative

    monkeypatch.setattr(
        _cooperative.Configuration,
        "probe",
        lambda self: pytest.fail("partial execution"),
    )
    g = _sample()
    for malformed in [
        (-1, "bfs"),
        (True, "pr"),
        (3, "bfs"),
        (2.0, "wcc"),
        "bfs",
        (0, None),
        (0, "bfs", dict(source=42)),
        (1, "pr", dict(missing=True)),
    ]:
        with pytest.raises((ValueError, TypeError)):
            eg.gpu.run((g, g), [(0, "pr"), malformed], source=7)


def test_known_next_use_respects_cycles_and_protects_shared_memory():
    from types import SimpleNamespace

    from easygraph.gpu._retained_views import DeviceViews

    a, b, c = object(), object(), object()
    keys = {x: object() for x in (a, b, c)}
    jobs = [
        (i, g, op, None, kw)
        for i, (g, op, kw) in enumerate(
            [
                (a, "bfs", {}),
                (b, "pr", {}),
                (c, "wcc", {}),
                (a, "bfs", {}),
                (b, "sssp", {"weight": "weight"}),
            ]
        )
    ]
    cache = DeviceViews(20)
    cache.policy = "planned"

    def ident(g, name="forward.i32"):
        return keys[g], None, 0, name

    def touch(g, name="forward.i32", address=None):
        address = address if address is not None else keys[g]
        cache.get(
            *ident(g, name),
            lambda: SimpleNamespace(
                data=SimpleNamespace(mem=SimpleNamespace(ptr=address, size=10))
            ),
        )

    with cache.plan(jobs, 2) as hints:
        for g, k in keys.items():
            cache.bind(k, g)
        hints.position = 2
        assert hints.distance(ident(a)) == 1
        assert hints.distance(ident(b, ("rank.index", 1))) == 4
        assert hints.distance(ident(b, ("forward.weights", "u1"))) == 2
        assert hints.distance(ident(c, "wcc.tail")) == 5
        with cache.request("warm"):
            touch(a)
            touch(b)
            touch(b, ("rank.index", 0))
        assert cache.bytes == 20 and len(cache.entries) == 3
        # An active holder pins all its aliases. A later, unrelated
        # eviction must never leave an in-flight consumer without storage.
        hints.position = 1  # C is due before A. B is still in use.
        with cache.request("held"):
            touch(b)
            with cache.request("other"):
                touch(c)
                assert cache.bytes == 30
            assert ident(a) not in cache.entries and ident(b) in cache.entries
        hints.position = 7
        assert hints.distance(ident(b, ("rank.index", 1))) is None
        assert hints.distance(ident(b, ("forward.weights", "u1"))) == 2
        assert hints.distance(ident(c, "wcc.tail")) is None
        with cache.request("reuse"):
            touch(a)
        assert ident(a) in cache.entries and ident(c) not in cache.entries
        assert cache.bytes == 20
    # No future graph, request arguments or predictions leak to the next run.
    with cache.plan(jobs, 1) as hints:
        assert not hints.keys


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("weight", [None, "weight"])
def test_ordered_ego_rows_match_individual_results(placement, directed, weight):
    g = _sample(directed)
    fields = ("hierarchy", "efficiency", "constraint", "effective_size")
    expected = []
    for key in fields:
        result = getattr(eg, key)(g, weight=weight)
        expected.append([result[v] for v in g])
    for names in (fields, fields[1:3], fields[::3], fields[-1:]):

        def steps():
            return [
                ("ego_metrics", {"metrics": iter(names + names[:1]), "weight": weight})
            ]

        opts = dict(cycles=2, output="array", **placement)
        preview = eg.gpu.run(g, steps(), dry_run=True, **opts)
        run = eg.gpu.run(g, steps(), **opts)
        values = run.last("ego_metrics")
        assert values.shape == (len(names), len(g))
        assert preview.retained_array_bytes == values.nbytes * 2
        assert not np.shares_memory(run.steps[0].value, values)
        target = [expected[fields.index(k)] for k in names]
        for step in run.steps:
            _verify(step, target, placement)
    with pytest.raises(ValueError, match="metric names"):
        eg.gpu.run(g, [("ego_metrics", {"metrics": ()})], dry_run=True, output="array")


def test_brokers_keeps_label_ties_and_array_contract(placement):
    g = eg.Graph()
    labels = ["tail", 7, ("bridge", 2), "a", 2, 9, 22, "i", 101]
    g.add_nodes_from(labels)
    g.add_edges_from(zip(labels[:6], labels[1:7]))
    results = []
    for mode in ("array", "python"):
        result = eg.gpu.brokers(
            g, k=3, output=mode, profile=(mode == "array"), **placement
        )
        if mode == "array":
            rows = result["profile"]
            assert [r["operation"] for r in rows] == [
                "ego_metrics",
                "closeness",
                "bfs",
                "wcc",
            ]
            for row in rows:
                assert "value" not in row and row["elapsed_ms"] >= 0
                assert (row["backend"] == "cooperative") == bool(placement)
                assert row["devices"] == placement.get("devices", ())
        else:
            assert "profile" not in result
        assert [node for node, _ in result["ranked"]] == ["a", ("bridge", 2), 7]
        assert result["source"] == "a"
        results.append(result)
    dense, ordinary = results
    for name in ("effective_size", "constraint"):
        np.testing.assert_allclose(
            dense[name], [ordinary[name][v] for v in labels], equal_nan=True
        )
    np.testing.assert_array_equal(dense["distances"], [3, 2, 1, 0, 1, 2, 3, -1, -1])
    np.testing.assert_array_equal(dense["components"], [0] * 7 + [7, 8])
    assert ordinary["ranked"] == dense["ranked"]
    assert set(ordinary["distances"]) == set(labels[:7])


@pytest.mark.parametrize("directed", [False, True])
def test_skewed_ego_intersections_across_devices(placement, directed):
    g = (eg.DiGraph if directed else eg.Graph)()
    g.add_nodes_from(range(259))
    g.add_edges_from((0, i, dict(flow=i % 13 + 0.5)) for i in range(1, 255))
    g.add_edges_from((i, (i + 1) % 254, dict(flow=0.75)) for i in range(1, 254))
    g.add_edges_from((i, 0, dict(flow=2.0)) for i in range(2, 254, 2))
    names = ("efficiency", "hierarchy", "effective_size", "constraint")
    for w in (None, "flow"):
        expected = []
        for key in names:
            scores = getattr(eg, key)(g, weight=w)
            expected.append([scores[v] for v in g])
        options = dict(weight=w, metrics=names)
        with eg.gpu.use(**placement):
            response = eg.gpu.run(g, [("ego_metrics", options)], output="array")
            _verify(response.steps[0], expected, placement)
            subset = eg.gpu.ego_metrics(g, nodes=[0, 3, 7, 258], **options)
            for i, key in enumerate(names):
                np.testing.assert_allclose(
                    list(subset[key].values()),
                    np.array(expected[i])[[0, 3, 7, 258]],
                    atol=1e-12,
                    equal_nan=True,
                )


def _pair(directed, data_type=np.uint8):
    from scipy.sparse import csr_matrix

    original = eg.DiGraph() if directed else eg.Graph()
    original.add_nodes_from(range(8))
    original.add_weighted_edges_from(
        [
            (0, 1, 1),
            (1, 0, 2),
            (1, 2, 5),
            (0, 2, 4),
            (2, 3, 3),
            (3, 0, 1),
            (3, 4, 7),
            (5, 6, 6),
        ]
    )
    rows, cols, costs = zip(
        *[(u, v, d["weight"]) for u in original for v, d in original[u].items()]
    )
    matrix = csr_matrix(
        (np.asarray(costs, dtype=data_type), (rows, cols)), shape=(8, 8)
    )
    graph = eg.gpu.from_csr(matrix, directed=directed)
    matrix.data[:] = 0
    return original, graph


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("data_type", [np.uint8, np.float32])
def test_compact_workflow_all_applicable_operators(placement, directed, data_type):
    from easygraph._gpu_context import call_without_gpu

    g, c = _pair(directed, data_type)
    seq = [
        "pagerank",
        "kcore",
        "wcc",
        "bfs",
        "dijkstra",
        ("sssp", dict(sources=[0, 5, 0])),
        ("bellman_ford", dict(sources=[3, 1])),
        "scc" if directed else "mst",
        ("closeness", dict(sources=[5, 1, 4, 3, 7, 1])),
        (
            "bc",
            dict(sources=[0, 3, 5], weight="weight", endpoints=True, normalized=False),
        ),
        ("closeness", dict(weight="weight")),
        "lcc",
        ("lcc", dict(weight="weight")),
        "ego_metrics",
        ("ego_metrics", dict(weight="weight")),
        "effective_size",
        "constraint",
        "efficiency",
        "hierarchy",
    ]
    expected = call_without_gpu(lambda: eg.gpu.run(g, seq, source=0, output="array"))
    plan = c.run(seq, source=0, dry_run=True, **placement)
    result = c.run(seq, source=0, **placement)
    assert len(result.steps) == len(plan.steps) == len(seq)
    if placement:
        cp = pytest.importorskip("cupy")
        direct = c.run(seq, source=0, output="cupy", **placement)
        assert len(direct.steps) == len(seq)
        for device_step, host_step in zip(direct.steps, result.steps):
            _verify_placement(device_step, placement)
            assert device_step.output_path == "device", device_step.operation
            value = device_step.value
            assert (
                isinstance(value, cp.ndarray) and value.dtype == host_step.value.dtype
            )
            assert (
                value.flags.c_contiguous and value.device.id == placement["devices"][0]
            )
            np.testing.assert_allclose(
                value.get(),
                host_step.value,
                rtol=1.0e-10,
                atol=1.0e-12,
                err_msg=device_step.operation,
            )
    for ref, step in zip(expected.steps, result.steps):
        if step.operation == "mst":
            assert sorted(map(tuple, np.sort(step.value, axis=1))) == sorted(
                map(tuple, np.sort(ref.value, axis=1))
            )
            _verify_placement(step, placement)
        else:
            _verify(step, ref.value, placement, ref.value.dtype)
    assert c.number_of_edges() == g.number_of_edges()
    assert eg.gpu.graph_profile(c).arcs == sum(len(g[v]) for v in g)
    if not directed:
        report = eg.gpu.brokers(c, k=4, **placement)
        reference = eg.gpu.brokers(g, k=4, **placement)
        assert report["distances"] == reference["distances"]
        np.testing.assert_allclose(report["ranked"], reference["ranked"])


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_directed_clustering_keeps_incoming_weights_after_edits(dtype):
    from easygraph._gpu_context import call_without_gpu

    # On a directed 3-cycle each vertex has one incoming and one outgoing arc.
    # C = (w01 * w12 * w20) ** (1/3) / (2 * max_weight).
    graph = eg.gpu.from_csr(
        [0, 1, 2, 3, 3], [1, 2, 0], np.array([1, 8, 1], dtype=dtype)
    )

    def scores(*jobs):
        return call_without_gpu(lambda: graph.run(list(jobs))).steps

    (unit,) = scores("lcc")
    np.testing.assert_allclose(unit.value, [0.5, 0.5, 0.5, 0])
    assert not hasattr(graph, "_reverse_costs")
    for incoming, coefficient in [(1, 0.125), (8, 0.25), (0, 0), (1, 0.125)]:
        if incoming != graph._weight[-1]:
            graph.update_weights([(2, 0, incoming)])
        weighted, unit = scores(("lcc", {"weight": "weight"}), "lcc")
        np.testing.assert_allclose(weighted.value, [coefficient] * 3 + [0])
        np.testing.assert_allclose(unit.value, [0.5, 0.5, 0.5, 0])


def test_compact_symmetry_loop_and_zero_weight_admission(monkeypatch):
    import easygraph.gpu._prepared_graph as state

    for pure_python in (False, True):
        if pure_python:
            monkeypatch.setattr(state, "_native", lambda: None)
        with pytest.raises(ValueError, match="symmetric"):
            eg.gpu.from_csr([0, 1, 1], [1], [0.0], directed=False)
        with pytest.raises(ValueError, match="matching"):
            eg.gpu.from_csr([0, 1, 2], [1, 0], [0.0, 1.0], directed=False)
        with pytest.raises(TypeError, match="boolean"):
            eg.gpu.from_csr([0], [], directed=1)
        compact = eg.gpu.from_csr(
            [0, 0, 2, 3], [1, 2, 1], [2.0, 0.0, -0.0], directed=False
        )
        profile = eg.gpu.graph_profile(compact)
        assert (
            profile.arcs,
            profile.edges,
            profile.max_degree,
            profile.mean_degree,
        ) == (3, 2, 3, 4 / 3)
        assert compact.run(["mst"]).last("mst").tolist() == [[1, 2]]
        with pytest.raises(ValueError, match="directed"):
            compact.run(["scc"])


@pytest.mark.parametrize("algorithm", ["prim", "kruskal", "boruvka"])
def test_compact_undirected_repeated_updates_and_independent_tree(placement, algorithm):
    _, graph = _pair(False)
    sequence = [
        ("mst", dict(algorithm=algorithm)),
        ("ego_metrics", dict(weight="weight")),
        ("closeness", dict(weight="weight")),
        "sssp",
    ]
    with eg.gpu.use(**placement):
        old = graph.run(sequence, source=0, output="python")
        old_forest = old.last("mst")
        assert len(old_forest) == len(graph)
        graph.update_weights([(0, 1, 5), (1, 0, 1)] * 48)
        new = graph.run(sequence, source=1, output="python")
        for step in old.steps + new.steps:
            _verify_placement(step, placement)
        assert old_forest[0][1]["weight"] == 2
        assert new.last("mst")[0][1]["weight"] == 1
        assert new.last("sssp")[1][0] == 1
        assert new.last("closeness") != old.last("closeness")
        assert (
            old.last("ego_metrics")["constraint"][1]
            != new.last("ego_metrics")["constraint"][1]
        )
        with pytest.raises(ValueError, match="Unknown edge"):
            graph.update_weights([(1, 0, 300.5), (2, 7, 1)])
        assert graph.run(["dijkstra"], source=0).last("dijkstra")[1] == 1
        graph.update_weights([(1, 0, 0.5)])
        assert graph.run(["dijkstra"], source=0).last("dijkstra")[1] == 0.5
        assert graph.run(["dijkstra"], source=1).last("dijkstra")[0] == 0.5


def test_weighted_brandes_counts_paths_of_different_hop_lengths(placement):
    # 0->4, 0->2->4 and 0->1->3->4 all have cost 3.
    # Scores must be propagated after *every* predecessor has contributed.
    graph = eg.gpu.from_csr(
        [0, 3, 4, 5, 6, 7, 7, 7],
        [1, 2, 4, 3, 4, 4, 5],
        np.array([1, 1, 3, 1, 2, 1, 1], dtype=np.uint8),
    )
    jobs = [
        ("bc", dict(sources=[0, 0, 6], weight="weight", normalized=False)),
        ("closeness", dict(sources=[0, 0, 6], weight="weight")),
    ]
    with eg.gpu.use(per_device_limit=1 << 20, **placement):
        out = graph.run(jobs)
        _verify(out.steps[0], [0, 10 / 3, 4 / 3, 4 / 3, 2, 0, 0], placement)
        _verify(out.steps[1], [25 / 66, 25 / 66, 0], placement)
        graph.update_weights([(0, 4, 2.5)])
        changed = graph.run(jobs)
        _verify(changed.steps[0], [0, 2, 0, 0, 2, 0, 0], placement)
        _verify(changed.steps[1], [25 / 60, 25 / 60, 0], placement)


def test_deep_dependency_layers_return_finite_betweenness(placement):
    from scipy.sparse import csr_matrix

    levels = 1050
    n = 2 * levels + 2
    src = np.repeat(np.arange(n - 2), 2)
    dst = np.ravel(np.column_stack((2 * (src[::2] // 2) + 2, 2 * (src[::2] // 2) + 3)))
    g = eg.gpu.from_csr(
        csr_matrix((np.full(len(src), 2, dtype=np.uint8), (src, dst)), shape=(n, n))
    )
    target = np.r_[0, 0, np.repeat(np.arange(levels - 1, -1, -1), 2)]
    for w in (None, "weight"):
        out = g.run(
            [("bc", dict(weight=w, sources=[0], normalized=False))], **placement
        )
        np.testing.assert_allclose(out.last("bc"), target, atol=1.0e-10, rtol=1.0e-11)


@pytest.mark.gpu
def test_long_component_updates_next_plan_and_resets_on_topology_change():
    devices = _devices(1)
    # The bounded probe starts in a small dense component. It cannot
    # discover the long path in another component until that path is used.
    groups = 256
    start = groups * 8
    g = eg.DiGraph()
    g.add_nodes_from(range(start + 42))
    g.add_edges_from(
        (u, (u // 8) * 8 + v) for u in range(start) for v in range(8) if u % 8 != v
    )
    g.add_edges_from((i, i + 1) for i in range(start, start + 41))
    starts = [start] + list(range(31))
    assert eg.gpu.graph_profile(g).diameter_lower_bound < 32
    job = [("closeness", {"sources": starts})]
    with eg.gpu.use(devices=devices):
        out = eg.gpu.run(g, job, output="array")
        _verify(
            out.steps[0],
            [82 / (42 * (len(g) - 1))] + [7 / (len(g) - 1)] * 31,
            {"devices": devices},
        )
        assert eg.gpu.graph_profile(g).diameter_lower_bound == 41
        g.remove_edge(start + 20, start + 21)
        assert eg.gpu.graph_profile(g).diameter_lower_bound < 32
        changed = eg.gpu.run(g, job, output="array")
        _verify_placement(changed.steps[0], {"devices": devices})
        assert changed.last("closeness")[0] == pytest.approx(40 / (21 * (len(g) - 1)))
        assert eg.gpu.graph_profile(g).diameter_lower_bound == 20


@pytest.mark.parametrize("directed", [False, True])
def test_core_incidence_counts_and_sparse_paths(placement, directed):
    from scipy.sparse import csr_matrix

    n = 3101
    # Reciprocal triangle, followed by a long one-way tail. A separate
    # loop counts twice and the last vertex is isolated.
    edge = [(i, j) for i in range(3) for j in range(3) if i != j]
    edge += [(i, i + 1) for i in range(2, n - 3)]
    edge += [(n - 2, n - 2)]
    a, b = zip(*edge)
    csr = csr_matrix((np.ones(len(edge)), (a, b)), shape=(n, n))
    if not directed:
        csr = csr.maximum(csr.T)
    expected = np.ones(n, dtype=np.int64)
    expected[:3] = 4 if directed else 2
    expected[-2:] = (2, 0)
    order = np.random.default_rng(415).permutation(n)
    csr = csr[order, :][:, order]
    csr.sort_indices()
    graph = eg.gpu.from_csr(csr.indptr, csr.indices, directed=directed)
    result = graph.run(["kcore", "wcc", "kcore"], **placement)
    for step in result.steps[::2]:
        assert step.value.dtype == np.int64
        _verify_placement(step, placement)
        np.testing.assert_array_equal(step.value, expected[order])
    np.testing.assert_array_equal(
        graph.run("kcore", output="python", **placement).last("kcore"), expected[order]
    )
