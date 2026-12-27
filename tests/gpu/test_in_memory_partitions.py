"""Native memory admission must be identical to persisted snapshots. CPU only."""

import json

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu._native import verify_manifest


cpp = pytest.importorskip("cpp_easygraph")
pytestmark = pytest.mark.skipif(
    not hasattr(cpp, "cpp_egmgpu_prepare_csr"), reason="native CSR builder required"
)


@pytest.mark.parametrize("devices", [(0,), (2, 0), (4, 2, 5)])
@pytest.mark.parametrize("projection", ["stored", "topology", "weak"])
@pytest.mark.parametrize("n", [5, 17])
def test_disk_and_memory_identical(tmp_path, devices, projection, n):
    rng = np.random.default_rng(304)
    matrix = rng.integers(0, 7, (n, n), dtype=np.uint8)
    matrix[matrix < 5] = 0
    matrix[-2:] = 0  # Empty rows and a possibly empty last partition.
    u, v = np.nonzero(matrix)
    ptr = np.r_[0, np.bincount(u, minlength=n).cumsum()]
    g = eg.gpu.from_csr(ptr, v, matrix[u, v])
    options = {"graph_id": "X", "devices": devices, "projection": projection}
    x = g.prepare(**options)
    f = g.write_partitions(tmp_path / "disk", **options)
    m = json.loads(f.read_text())
    assert x.document["graph"] == m["graph"]
    assert x.document["view"] == m["view"]
    assert x.devices == devices and x.graph_id == "X"
    assert eg.gpu.retention_budgets({"X": x}) == eg.gpu.retention_budgets({"X": f})
    mcert, fcert = {}, {}
    certify = projection == "stored"
    verify_manifest(f, m, numeric_certificate=fcert if certify else None)
    verify_manifest(x, x.document, numeric_certificate=mcert if certify else None)
    for key in ("finite_distance_upper_bound", "max_weight", "weights_count"):
        assert mcert.get(key) == fcert.get(key)
    change = x.document
    change["graph"]["vertex_count"] += 1
    with pytest.raises(ValueError):
        verify_manifest(x, change)
    assert x.document["graph"]["vertex_count"] == n


def test_old_version_does_not_alias_a_weight_update(monkeypatch):
    monkeypatch.delenv("EGGPU_HOST_SNAPSHOT_STORAGE", raising=False)
    g = eg.DiGraph()
    g.add_weighted_edges_from([("x", "y", 2), ("x", "a", 3), ("a", "y", 1)])
    p = eg.gpu.prepare(g, graph_id="v0", weight="weight", devices=(1, 0))
    t = p.topology(graph_id="top")
    weak = eg.gpu.prepare(g, projection="weak", devices=(1, 0))
    assert weak._native.adjacency_count == 6
    assert not weak._native.directed and not weak._native.weighted
    g.add_edge("x", "y", weight=17)
    assert p.nodes == ("x", "y", "a")
    assert p.as_dict([1, 2, 3]) == {"x": 1, "y": 2, "a": 3}
    assert p.index("a") == 2
    update = p.updates([("x", "y", 7)])
    assert update == [(0, 0, 7.0)]
    assert not t._native.weighted
    receipt = cpp.cpp_egmgpu_commit_weights_memory(p._native, "v1", update)
    new = receipt["graph"]
    assert p._native.partition(0).weights_float64 == [2.0, 3.0]
    assert new.partition(0).weights_float64 == [7.0, 3.0]
    assert new.topology_signature == p._native.topology_signature
    assert new.weight_signature != p._native.weight_signature
    assert receipt["copied_array_payload_bytes"] == 16
    assert receipt["shared_unchanged_weight_payload_bytes"] == 8
    for rank in (0, 1):
        for key in ("offsets", "indices", "owners", "local_to_global"):
            a, b, c = [
                x.partition(rank).host_storage[key]["allocation_id"]
                for x in (p._native, t._native, new)
            ]
            assert a == b == c
    same = cpp.cpp_egmgpu_commit_weights_memory(p._native, "same", [(0, 0, 2.0)])
    assert same["changed_positions"] == same["copied_array_payload_bytes"] == 0
    with pytest.raises(KeyError):
        p.updates([("y", "a", 1)])
    with pytest.raises(ValueError):
        t.updates([("x", "y", 3)])
    with pytest.raises(ValueError):
        p.updates([("x", "a", 1), ("x", "a", 3)])


def test_undirected_and_loops_both_positions():
    g = eg.Graph()
    g.add_weighted_edges_from([(20, 2, 1), (2, 2, 5)])
    p = eg.gpu.prepare(g, weight="weight", devices=(0, 1))
    assert p.updates([(2, 20, 8)]) == [(1, 0, 8.0), (0, 0, 8.0)]
    assert p.updates([(2, 2, 3)]) == [(1, 1, 3.0)]
    with pytest.raises(ValueError):
        p.updates([(2, 20, 6), (20, 2, 7)])


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("projection", ["stored", "topology", "weak"])
def test_one_shot_topology_matches_edge_snapshot(kind, projection, monkeypatch):
    from easygraph.gpu._prepared_graph import PreparedGraph

    if not hasattr(cpp, "_graph_topology_csr"):
        pytest.skip("optional topology builder")
    g = kind()
    g.add_nodes_from(["isolated", 50, "a", -3, 4])
    g.add_weighted_edges_from(
        [(50, 4, 7), (50, -3, 3), (50, 50, 5), (-3, 50, 2), ("a", 4, 9), (4, 4, 6)]
    )
    opts = dict(
        devices=(2, 0), graph_id="graph", projection=projection, partition="work"
    )
    order = g.edges
    with monkeypatch.context() as patch:
        patch.delattr(cpp, "_graph_topology_csr")
        expected = eg.gpu.prepare(g, **opts)
    with monkeypatch.context() as patch:
        patch.setattr(
            PreparedGraph, "_snapshot_edges", lambda *a: pytest.fail("edge snapshot")
        )
        actual = eg.gpu.prepare(g, **opts)
    assert actual.nodes == expected.nodes == tuple(g)
    assert actual.document == expected.document and actual._summary == expected._summary
    assert g.edges == order and list(g[50]) == [4, -3, 50]
    g.remove_edge(50, 4)
    assert eg.gpu.prepare(g, **opts).document != actual.document
    assert actual.document == expected.document
    g[50][50]["weight"] = 11
    weighted = eg.gpu.prepare(g, weight="weight")
    assert 11 in weighted.partition_array(0, "weights")


def test_topology_respects_explicit_edges_and_custom_labels():
    g = eg.Graph()
    g.add_edge(1, 2)
    g.cache["edges"] = [(1, 1, {})]
    assert eg.gpu.prepare(g).partition_array(0, "indices").tolist() == [0]
    g = eg.DiGraph()
    g.add_edge(("node", 1), "a")
    assert eg.gpu.prepare(g).partition_array(0, "indices").tolist() == [1]


def test_topology_bounds_and_permuted_dense_labels():
    build = getattr(cpp, "_graph_topology_csr", None)
    if build is None:
        pytest.skip("optional topology builder")
    # A missing reverse slot must never spill into the next row.
    assert build({0: {1: {}}, 1: {}}, {0: 0, 1: 1}, False) is None
    assert build({1: {}, 0: {}}, {0: 0, 1: 1}, False) is None
    labels = np.arange(2051, dtype=np.int64)[::-1]
    g = eg.Graph()
    g.add_nodes_from(labels)
    g.add_edges_from([(0, 1), (0, 2050), (1, 1)])
    ptr, col = build(g.adj, {v: i for i, v in enumerate(g)}, False)
    assert ptr.dtype == col.dtype == np.int32
    assert ptr[0] == 0 and (ptr[1:-2] == 1).all() and ptr[-2:].tolist() == [3, 5]
    assert col.tolist() == [2050, 2049, 2050, 0, 2049]


@pytest.mark.parametrize("weight", [None, "cost"])
def test_custom_edges_cannot_freeze_mixed_generations(weight):
    class MutatingGraph(eg.DiGraph):
        @property
        def edges(self):
            values = super().edges
            self.add_node("late")
            return values

    g = MutatingGraph()
    g.add_edge(0, 1, cost=2)
    with pytest.raises(RuntimeError, match="changed"):
        eg.gpu.prepare(g, weight=weight)


def test_topology_rejects_mutation_during_conversion(monkeypatch):
    build = getattr(cpp, "_graph_topology_csr", None)
    if build is None:
        pytest.skip("optional topology builder")
    g = eg.Graph()
    g.add_edge(0, 1)

    def edit(*args):
        result = build(*args)
        g.remove_edge(0, 1)
        return result

    monkeypatch.setattr(cpp, "_graph_topology_csr", edit)
    with pytest.raises(RuntimeError, match="changed"):
        eg.gpu.prepare(g)


@pytest.mark.parametrize("v", [0.25, 256.0, 1e8])
def test_compact_sssp_never_truncates_fp64(v):
    x = eg.gpu.from_csr([0, 1, 1], [1], [v]).prepare()
    assert x._native.certified_max_u8 == -1
    with pytest.raises(ValueError, match="exact integer"):
        verify_manifest(x, x.document, numeric_certificate={})
    verify_manifest(x, x.document)


def test_bad_memory_arrays():
    for row, col in [
        ([0, 1], [1]),
        ([0, 2, 1], [0]),
        ([0, 0, 1], [-1]),
        ([0, 2, 2], [1, 1]),
        ([0, 2, 2], [1, 0]),
        ([-1, 1, 1], [1]),
    ]:
        with pytest.raises(ValueError):
            cpp.cpp_egmgpu_prepare_csr(
                np.array(row, "i8"), np.array(col, "i4"), None, [0], "bad", True
            )
    for w in (np.nan, np.inf, -1.0):
        with pytest.raises(ValueError):
            cpp.cpp_egmgpu_prepare_csr(
                np.array([0, 1], "i4"),
                np.array([0], "i4"),
                np.array([w], "f8"),
                [0],
                "bad_weight",
                True,
            )


@pytest.mark.parametrize("n", [31, 32, 33, 63, 64, 65, 193])
def test_halo_masks_keep_global_rank_across_word_boundaries(n):
    # Interior words include both fully set and sparse masks. Across the
    # uneven cuts some partitions have no halo, others include both ends.
    rng = np.random.default_rng(3000 + n)
    present = rng.random((n, n)) < 0.08
    present[0, :] = present[-1, :] = True
    present[n // 2, :] = False
    cuts = [0, 1, 5, 8, n // 2, n // 2 + 1, n - 10, n - 4, n]
    row = np.r_[0, np.cumsum(present.sum(axis=1))].astype("i8")
    col = np.nonzero(present)[1].astype("i4")
    w = rng.integers(0, 256, col.size, dtype=np.uint8)
    prepared = cpp.cpp_egmgpu_prepare_csr(
        row, col, w, (4, 5, 2, 7, 1, 6, 3, 0), "p", True, cuts=cuts
    )
    for i, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        p = prepared.partition(i)
        seg = col[row[lo] : row[hi]]
        owned = list(range(lo, hi))
        ids = owned + sorted(set(seg.tolist()) - set(owned))
        back = {u: j for j, u in enumerate(ids)}
        assert p.local_to_global == ids
        assert p.indices == [back[v] for v in seg]
        assert p.owners == list(np.searchsorted(cuts, ids, side="right") - 1)
        assert p.weights_float64 == w[row[lo] : row[hi]].tolist()


def test_partition_workers_join_before_error_and_keep_full_weight_domain(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", "2")
    n = 1024
    row = np.arange(n + 1, dtype="i4") * n
    col = np.tile(np.arange(n, dtype="i4"), n)
    w = np.full(col.size, 2.0)

    def prepare():
        return cpp.cpp_egmgpu_prepare_csr(row, col, w, (0, 1, 2, 3), "p", True)

    # A later partition's integer maximum must not revive the certificate.
    w[0], w[-1] = 0.5, 255
    assert prepare().certified_max_u8 == -1
    for array, index, value in ((w, -1, np.nan), (col, -1, -1), (row, 400, -1)):
        old = array[index]
        array[index] = value
        with pytest.raises(ValueError):
            prepare()
        array[index] = old
    w[0] = 42
    prepared = prepare()
    assert prepared.certified_max_u8 == 255
    profile = prepared.import_profile
    assert 1 <= profile["partition_workers"] <= 2
    seconds = profile["partitions_wall_seconds"]
    assert seconds > 0
    assert profile["native_disjoint_seconds"]["memory_csr_partitions"] == seconds
    assert seconds + profile["memory_digest_seconds"] <= profile["native_total_seconds"]


def test_multi_partition_digests_are_exact_under_thread_caps(monkeypatch):
    """Hash changed immutable arrays, independent of worker scheduling."""
    import hashlib

    n = 1 << 15
    degree = 18
    r = np.arange(0, n * degree + 1, degree, dtype=np.int32)
    # Consecutive groups own equal edge counts and include remote endpoints.
    c = np.broadcast_to(np.arange(degree, dtype=np.int32), (n, degree)).flatten()
    weights = (1 + np.arange(n * degree) % 127).astype("f8")
    p = eg.gpu.from_csr(r, c, weights).prepare(graph_id="host", devices=(3, 2, 0, 1))
    edits = [(k, 0, 0.25 * (k + 1)) for k in range(4)]
    single = None
    for cap in (1, 2, 4):
        monkeypatch.setenv("OMP_NUM_THREADS", str(cap))
        monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", str(cap))
        receipt = cpp.cpp_egmgpu_commit_weights_memory(p._native, "changed", edits)
        assert receipt["changed_positions"] == 4
        assert receipt["weight_bytes_hashed"] == weights.nbytes
        assert 1 <= receipt["weight_hash_workers"] <= cap
        assert 1 <= receipt["weight_copy_workers"] <= cap
        assert receipt["copied_array_payload_bytes"] == weights.nbytes
        start = 0
        for rank, part in enumerate(receipt["partitions"]):
            stop = start + part["weight_count"]
            expected = weights[start:stop].copy()
            expected[0] = edits[rank][2]
            assert part["weight_sha256"] == hashlib.sha256(expected).hexdigest()
            start = stop
        assert start == len(weights)
        if single is None:
            single = receipt["view_signature"]
        assert receipt["view_signature"] == single


def test_sparse_weight_column_matches_dense_snapshots_and_complete_digests(monkeypatch):
    """A delta is a private representation of an ordinary full f64 snapshot."""
    import hashlib

    n, degree = 1 << 16, 8
    ptr = np.arange(0, n * degree + 1, degree, dtype=np.int32)
    col = np.tile(np.arange(degree, dtype=np.int32), n)
    raw = np.arange(n * degree, dtype=np.float64) % 127
    root = (
        eg.gpu.from_csr(ptr, col, raw).prepare(graph_id="start", devices=(0,))._native
    )
    initial = raw.copy()
    rng = np.random.default_rng(2451)
    parent = root
    previous = raw.copy()
    origin = root.partition(0).host_storage["weights_float64"]["allocation_id"]
    monkeypatch.setenv("EGGPU_HOST_SNAPSHOT_STORAGE", "shared")
    for step in range(9):
        rows = rng.choice(len(raw) - 8, size=301, replace=False) + 4
        edits = [(0, int(i), float(i % 137 + step) + 0.25) for i in rows]
        edits += [(0, 0, -0.0 if step % 2 == 0 else 0.0), (0, 1, 0.25 * step)]
        edits += [(0, len(raw) - 1, 3.5), (0, len(raw) - 2, 4.5)]
        if step == 8:
            edits = [(0, i, 0.125) for i in range(len(raw) // 64 + 1)]
        ids = [e[1] for e in edits]
        raw[ids] = [e[2] for e in edits]
        name = f"v{step}"
        receipts = []
        for flag in ("0", "1"):
            monkeypatch.setenv("EGGPU_HOST_SPARSE_WEIGHTS", flag)
            receipt = cpp.cpp_egmgpu_commit_weights_memory(parent, name, edits)
            receipts.append(receipt)
            assert receipt["weight_bytes_hashed"] == raw.nbytes
            assert (
                receipt["partitions"][0]["weight_sha256"]
                == hashlib.sha256(raw).hexdigest()
            )
            sparse = flag == "1" and step < 8
            assert receipt["copied_array_payload_bytes"] == (
                0 if sparse else raw.nbytes
            )
            assert receipt["weight_overlay_changed_partitions"] == int(sparse)
            assert receipt["weight_overlay_base_bytes"] == (raw.nbytes if sparse else 0)
            if sparse:
                storage = receipt["graph"].partition(0).host_storage["weights_float64"]
                assert storage["base_allocation_id"] == origin
                assert storage["allocation_id"] != origin
                assert receipt["weight_overlay_bytes"] == 12 * np.count_nonzero(
                    raw.view("u8") != initial.view("u8")
                )
        assert receipts[0]["view_signature"] == receipts[1]["view_signature"]
        assert (
            parent.partition(0).weights_sha256 == hashlib.sha256(previous).hexdigest()
        )
        parent = receipts[1]["graph"]
        if step in (3, 8):
            # The Python export must own the logical, fully assembled values.
            values = np.asarray(parent.partition(0).weights_float64, dtype=np.float64)
            np.testing.assert_array_equal(values.view("u8"), raw.view("u8"))
        previous = raw.copy()
    assert root.partition(0).weights_sha256 == hashlib.sha256(initial).hexdigest()
    monkeypatch.setenv("EGGPU_HOST_SPARSE_WEIGHTS", "bad")
    with pytest.raises(ValueError, match="EGGPU_HOST_SPARSE_WEIGHTS"):
        cpp.cpp_egmgpu_commit_weights_memory(root, "bad", [(0, 2, 0.125)])


def test_verified_manifest_owns_checked_arrays_and_uses_one_descriptor(tmp_path):
    """Metadata replacement cannot redirect a load to a different input."""
    import hashlib

    from easygraph.gpu._native import _admit_input

    g = eg.gpu.from_csr([0, 2, 2, 3], [1, 2, 1], [1.0, 3.0, 4.0])
    f = g.write_partitions(tmp_path / "graph", devices=(0, 1))
    raw = f.read_bytes()
    doc = json.loads(raw)
    f.write_text("{}")
    cert = {}
    expected = hashlib.sha256(raw).hexdigest()
    digest, native = _admit_input(cpp, f, doc, raw, numeric_certificate=cert)
    assert digest == expected
    assert cert["max_weight"] == native.certified_max_u8 == 4
    assert cert["weights_count"] == 3
    assert cert["finite_distance_upper_bound"] == 8
    assert native.partition(0).weights_float64 == [1.0, 3.0]
    profile = native.import_profile
    size = sum(
        file["byte_size"]
        for part in doc["partitions"]
        for file in part["files"].values()
    )
    assert profile["bytes_read"] == profile["bytes_hashed"] == size
    with pytest.raises(ValueError, match="metadata differ"):
        _admit_input(cpp, f, {}, raw)
    f.write_bytes(raw)

    for part in doc["partitions"]:
        for item in part["files"].values():
            path = f.parent / item["path"]
            stored = path.read_bytes()
            if not stored:
                continue
            damaged = bytearray(stored)
            damaged[-1] ^= 1
            path.write_bytes(damaged)
            with pytest.raises(ValueError, match="payload identity"):
                _admit_input(cpp, f, doc, raw)
            assert native.partition(0).weights_float64 == [1.0, 3.0]
            path.write_bytes(stored)
    check, new = _admit_input(cpp, f, doc, raw)
    assert check == expected and new.view_signature == native.view_signature


def test_verified_admission_is_independent_of_partition_threads(tmp_path, monkeypatch):
    from easygraph.gpu._native import _admit_input

    n, degree = 65536, 8
    r = np.arange(0, n * degree + 1, degree, dtype="i4")
    c = np.tile(np.arange(degree, dtype="i4"), n)
    weights = (np.arange(n * degree) % 201).astype("f8")
    weights[-1] = 255.0
    filename = eg.gpu.from_csr(r, c, weights).write_partitions(
        tmp_path / "ranked", devices=(3, 0)
    )
    raw = filename.read_bytes()
    data = json.loads(raw)
    keys = []
    monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", "2")
    for width in (1, 2):
        monkeypatch.setenv("OMP_NUM_THREADS", str(width))
        cert = {}
        digest, native = _admit_input(
            cpp, filename, data, raw, numeric_certificate=cert
        )
        p = native.import_profile
        assert p["partition_workers"] == width
        assert p["bytes_read"] == p["bytes_hashed"] > weights.nbytes
        assert p["partitions_wall_seconds"] > 0.0
        assert ("partitions_parallel" in p["native_disjoint_seconds"]) == (width == 2)
        assert cert["max_weight"] == 255 and cert["weights_count"] == n * degree
        keys.append((digest, native.view_signature, cert))
    assert keys[0] == keys[1]


@pytest.mark.parametrize("weight", [0.25, 256.0])
def test_verified_admission_preserves_general_fp64_only(tmp_path, weight):
    from easygraph.gpu._native import _admit_input

    f = eg.gpu.from_csr([0, 1, 1], [1], [weight]).write_partitions(
        tmp_path / "wide", devices=(1, 0)
    )
    raw = f.read_bytes()
    doc = json.loads(raw)
    _digest, native = _admit_input(cpp, f, doc, raw)
    assert native.certified_max_u8 < 0
    assert native.partition(0).weights_float64 == [weight]
    with pytest.raises(ValueError, match="exact integer"):
        _admit_input(cpp, f, doc, raw, numeric_certificate={})


@pytest.mark.parametrize("directed", [False, True])
def test_bulk_numeric_updates_preserve_order_loop_count_and_validation(directed):
    n = 513
    rows = np.arange(n, dtype=np.int32)
    legs = [rows, (rows + 1) % n]
    if not directed:
        legs.append((rows - 1) % n)
    col = np.sort(np.stack(legs, axis=1), axis=1).reshape(-1)
    ptr = np.arange(n + 1, dtype=np.int32) * len(legs)
    g = eg.gpu.from_csr(ptr, col, np.ones(len(col), dtype=np.uint8), directed=directed)
    p = g.prepare(devices=(2, 0))
    order = np.random.default_rng(17).permutation(n).tolist()
    updates = [(i, (i + 1) % n, i + 0.5) for i in order]
    updates.extend([[0, 0, 0], [n - 1, n - 1, 3]])
    expected = p.updates(iter(updates))
    assert p._native._numeric_updates(updates) == expected
    for count in [127, 128, len(updates)]:
        assert p.updates(tuple(updates[:count])) == p.updates(iter(updates[:count]))
    assert len(expected) == n * (1 if directed else 2) + 2
    commit = cpp.cpp_egmgpu_commit_weights_memory
    initial = p._native.weight_signature
    fast = commit(p._native, "next", p.updates(updates))
    reference = commit(p._native, "next", map(list, expected))
    assert fast["changed_positions"] == len(expected)
    assert fast["graph"].weight_signature == reference["graph"].weight_signature
    for rank in (0, 1):
        assert (
            fast["graph"].partition(rank).weights_float64
            == reference["graph"].partition(rank).weights_float64
        )
    assert p._native.weight_signature == initial

    def outcome(batch):
        try:
            return p.updates(batch)
        except (TypeError, ValueError, KeyError, OverflowError) as e:
            return type(e), str(e)

    for last in [
        (0, 1, 2),
        (1, 0, 2),
        (0, 42, 3),
        (True, 2, 1),
        (1, True, 1),
        (0, 0, False),
        (0, 0, np.bool_(False)),
        (0, 0, np.inf),
        (0, 0, float("nan")),
        (-1, 0, 1),
        (1 << 80, 0, 2),
        (0, 1 << 80, 2),
        (0, 0, 1 << 1200),
        (0, 0, -1),
        (0, 0),
        (1, 1, 1, 1),
        (np.int64(0), np.int64(0), np.float32(2.5)),
    ]:
        candidate = updates[:n] + [last]
        assert outcome(candidate) == outcome(iter(candidate))
    # Encountering a custom iterable after numeric tuples must not consume
    # it twice or switch to positional interpretation for an ordinary graph.
    final = iter((0, 0, 3.5))
    assert p.updates(updates[:n] + [final]) == p.updates(
        iter(updates[:n] + [(0, 0, 3.5)])
    )
    for position in (0, 1):
        bad = list(expected[0])
        bad[position] = True
        with pytest.raises(ValueError, match="non-boolean"):
            commit(p._native, "reject", [tuple(bad)])
    with pytest.raises((ValueError, IndexError, RuntimeError)):
        commit(p._native, "reject", [(0, -1, 2.0)])
    assert p._native.weight_signature == initial


def test_numeric_update_workers_keep_cross_partition_order_and_propagate_errors(
    monkeypatch,
):
    n = 4096
    degree = 33
    columns = np.tile(np.arange(degree, dtype=np.int32), n)
    prepared = eg.gpu.from_csr(
        np.arange(n + 1, dtype=np.int32) * degree,
        columns,
        np.ones(n * degree, dtype="u1"),
    ).prepare(devices=(4, 2))
    # Each slice contains both partitions. The final slice is partial.
    edges = [(i, j, 2.0) for j in range(degree) for i in range(n)]
    expected = prepared.updates(iter(edges))
    original = prepared._native.weight_signature
    for threads in ("1", "2", "4"):
        monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", threads)
        monkeypatch.setenv("OMP_NUM_THREADS", threads)
        assert prepared.updates(edges) == expected
        for index in (0, 32768, len(edges) - 1):
            previous = edges[index]
            edges[index] = (previous[0], degree + 2, 2.0)
            with pytest.raises(KeyError, match="existing edge"):
                prepared.updates(edges)
            edges[index] = previous
    edges[-1] = edges[0]
    with pytest.raises(ValueError, match="Repeated edge"):
        prepared.updates(edges)
    assert prepared._native.weight_signature == original


@pytest.mark.parametrize("weighted", [True, False])
def test_parallel_preparation_hashes_full_columns_once_and_topology_reuses(
    monkeypatch, weighted
):
    import hashlib

    n = 32768
    degree = 34
    row = np.arange(n + 1, dtype=np.int32) * degree
    col = np.tile(np.arange(degree, dtype=np.int32), n)
    weights = 1 + np.arange(col.size, dtype=np.uint8) % 15 if weighted else None
    g = eg.gpu.from_csr(row, col, weights)
    initial = None
    for cap in ("1", "2", "4"):
        monkeypatch.setenv("OMP_NUM_THREADS", cap)
        monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", cap)
        p = g.prepare(devices=(2, 0), graph_id="frozen")
        docs = p.document
        summary = p._native.import_profile
        if initial is None:
            initial = docs
        assert docs == initial
        total = sum(
            x["byte_size"]
            for part in docs["partitions"]
            for x in part["files"].values()
        )
        assert total >= 4 << 20 and summary["memory_digest_bytes"] == total
        assert 1 <= summary["memory_digest_workers"] <= int(cap)
        assert summary["memory_digest_seconds"] >= 0
        assert (
            summary["native_disjoint_seconds"]["memory_array_sha256"]
            == summary["memory_digest_seconds"]
        )
        if weighted:
            for rank, part in enumerate(docs["partitions"]):
                column = weights[
                    rank * col.size // 2 : (rank + 1) * col.size // 2
                ].astype("<f8")
                assert (
                    part["files"]["weights"]["sha256"]
                    == hashlib.sha256(column).hexdigest()
                )
        derived = p.topology(graph_id="topology")
        meta = derived._native.import_profile
        assert (
            meta["memory_digest_workers"],
            meta["memory_digest_bytes"],
            meta["memory_digest_seconds"],
        ) == (0, 0, 0)
        # The manifest's topology signature also binds the view weight key.
        # Compare to a fresh unweighted view and inspect each shared column.
        fresh = g.prepare(devices=(2, 0), graph_id="topology", projection="topology")
        assert derived.document == fresh.document
        for source, view in zip(docs["partitions"], derived.document["partitions"]):
            assert {k: v for k, v in source["files"].items() if k != "weights"} == view[
                "files"
            ]


@pytest.mark.parametrize("length", [1023, 1024, 1025, 2049])
def test_byte_weight_tail_and_certificate_survive_empty_range(length):
    # All arcs belong to one range, including a self-loop. The final byte
    # alone sets the upper bound. Empty partitions must not reset that bound.
    row = np.full(length + 1, length, dtype=np.int32)
    row[0] = 0
    col = np.arange(length, dtype=np.int32)
    data = np.full(length, 16, dtype=np.uint8)
    data[-1] = 255

    def prepare(weights):
        return cpp.cpp_egmgpu_prepare_csr(row, col, weights, (3, 0), "input", True)

    p = prepare(data)
    floats = data.astype(np.float64)
    f = prepare(floats)
    assert p.certified_max_u8 == f.certified_max_u8 == 255
    assert p.weight_signature == f.weight_signature
    data[:] = 0
    assert p.partition(0).weights_float64 == floats.tolist()
    assert p.partition(1).weights_float64 == []
    for value in (0.125, 256.0, np.finfo("f8").max):
        floats[-1] = value
        assert prepare(floats).certified_max_u8 == -1
    for value in (float("inf"), np.nan, -0.1):
        floats[-1] = value
        with pytest.raises(ValueError, match="finite and nonnegative"):
            prepare(floats)


@pytest.mark.parametrize("dtype", ["u1", "f4", "f8"])
def test_stored_preparation_isolates_concurrent_weight_updates(monkeypatch, dtype):
    from concurrent.futures import ThreadPoolExecutor

    g = eg.gpu.from_csr([0, 1, 2, 2], [1, 2], np.array([2, 3], dtype=dtype))
    prepare = cpp.cpp_egmgpu_prepare_csr

    def write_during_copy(row, col, values, *args, **kwargs):
        with ThreadPoolExecutor(1) as executor:
            executor.submit(g.update_weights, [(0, 1, 5), (1, 2, 7)]).result(timeout=10)
        assert values.tolist() == [2, 3]
        return prepare(row, col, values, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(cpp, "cpp_egmgpu_prepare_csr", write_during_copy)
        with pytest.raises(RuntimeError, match="changed during prepare"):
            g.prepare()
    assert g.prepare().partition_array(0, "weights").tolist() == [5, 7]


def test_preparation_keeps_full_private_columns_across_worker_limits():
    import hashlib
    import os

    from unittest.mock import patch

    from easygraph.gpu._memory import PreparedInput

    # The first partition reaches the packed threshold. Include a partial
    # final row, an empty row and a second, much shorter weight column.
    degree = 32
    n = (1 << 15) + 3
    row = np.arange(n + 1, dtype="i8") * degree
    row[-2:] = [row[-3], row[-3] + 3]
    col = np.tile(np.arange(degree, dtype="i4"), n)[: row[-1]]
    data = np.arange(col.size, dtype="u1")
    data[-1] = 255
    wide = data.astype("f8")
    wide[0], wide[-1] = -0.0, 0.25
    for weights in (data, wide):
        for devices, cuts in (((3,), []), ((3, 0), [0, n - 3, n])):
            reference = None
            for plan, omp in ((4, 1), (2, 4), (4, 3), (4, 4)):
                with patch.dict(
                    os.environ,
                    EGGPU_HOST_PLAN_THREADS=str(plan),
                    OMP_NUM_THREADS=str(omp),
                ):
                    g = cpp.cpp_egmgpu_prepare_csr(
                        row, col, weights, devices, "input", True, cuts
                    )
                # PreparedInput also checks all three signatures against the signer.
                doc = PreparedInput(g, range(n), None).document
                if reference is None:
                    reference = doc
                assert doc == reference
                assert g.certified_max_u8 == (255 if weights is data else -1)
                total = 0
                for d, part in enumerate(doc["partitions"]):
                    for key, spec in part["files"].items():
                        actual = g.partition(d)._column(key, slice(None))
                        assert spec["sha256"] == hashlib.sha256(actual).hexdigest()
                        total += actual.nbytes
                profile = g.import_profile
                assert profile["memory_digest_bytes"] == total
                for key in ("partition_workers", "memory_digest_workers"):
                    assert 1 <= profile[key] <= min(plan, omp)
                elapsed = (
                    profile["partitions_wall_seconds"]
                    + profile["memory_digest_seconds"]
                )
                assert elapsed <= profile["native_total_seconds"]
            if len(devices) == 1:
                assert g.partition(0).indices_sha256 == hashlib.sha256(col).hexdigest()
                expected = weights.astype("<f8")
                assert (
                    g.partition(0).weights_sha256
                    == hashlib.sha256(expected).hexdigest()
                )


def test_preparation_rejects_bad_tails_before_sealing_and_allows_retry():
    import os

    from unittest.mock import patch

    from easygraph.gpu import _memory

    n = 1024
    row = np.arange(n + 1, dtype="i4") * n
    col = np.tile(np.arange(n, dtype="i4"), n)
    weights = np.ones(col.size, dtype="f8")
    weights[0] = 0.5

    def prepare():
        return cpp.cpp_egmgpu_prepare_csr(row, col, weights, [2], "same", True)

    with patch.dict(os.environ, EGGPU_HOST_PLAN_THREADS="2", OMP_NUM_THREADS="2"):
        base = prepare()
        with patch.object(
            _memory, "_make_document", wraps=_memory._make_document
        ) as seal:
            for a, index, invalid in (
                (col, -1, n),
                (col, -1, n - 2),
                (col, -1, n - 3),
                (col, -1, -1),
                (row, -2, -1),
                (weights, -1, np.nan),
                (weights, -1, -1.0),
            ):
                previous = a[index]
                a[index] = invalid
                with np.testing.assert_raises(ValueError):
                    prepare()
                a[index] = previous
            seal.assert_not_called()
        assert prepare().view_signature == base.view_signature
        row[:] = 0
        col[:] = 0
        weights[:] = 0
        assert base.partition(0)._column("indices", slice(-1, None))[0] == n - 1
        assert base.partition(0)._column("weights", slice(0, 1))[0] == 0.5
