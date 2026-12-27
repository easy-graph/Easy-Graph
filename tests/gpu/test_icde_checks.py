"""Independent CPU checks for the device-output experiment drivers."""

import importlib.util

from pathlib import Path

import numpy as np
import pytest


ROOT = next(
    p
    for p in Path(__file__).resolve().parents
    if (p / "scripts/gpu/icde_checks.py").is_file()
)
spec = importlib.util.spec_from_file_location(
    "icde_checks", ROOT / "scripts/gpu/icde_checks.py"
)
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)

# Rows 0, 3 and 6 are empty. Vertex 1 reaches vertices 1, 2 and 3.
ROW = np.array([0, 0, 2, 3, 3, 4, 5, 5], dtype="i4")
COL = np.array([2, 3, 3, 5, 4], dtype="i4")
WEIGHTS = np.array([1, 7, 2, 1, 2], dtype="u1")


def test_edge_windows_split_rows_and_skip_empty_rows():
    for size in (1, 2, 3, 4, 19):
        windows = list(checks._chunks(ROW, size))
        owners = np.concatenate([u for _, u in windows])
        assert owners.tolist() == [1, 1, 2, 4, 5]
        assert all(len(owner) <= size for _, owner in windows)
        assert np.concatenate([COL[s] for s, _ in windows]).tolist() == COL.tolist()


def test_path_checks_reject_overestimates_missing_witnesses_and_false_reachability():
    x = np.array([np.inf, 0, 1, 3, np.inf, np.inf, np.inf])
    assert checks.validate("sssp", x, ROW, COL, WEIGHTS, 1) == 3
    for index, value in [
        (3, 4),
        (3, np.inf),
        (3, 2),
        (3, 1.1),
        (6, 4),
        (4, 1e100),
        (0, np.nan),
        (1, 1),
        (5, -1),
    ]:
        bad = x.copy()
        bad[index] = value
        with pytest.raises(ValueError):
            checks.validate("sssp", bad, ROW, COL, WEIGHTS, 1)
    bad = x.copy()
    bad[4:6] = 2**60
    with pytest.raises(ValueError):
        checks.validate("sssp", bad, ROW, COL, WEIGHTS, 1)
    # Edge 4 -> 5 is unreachable, so changing its cost leaves all distances valid.
    bad_weight = WEIGHTS.copy()
    bad_weight[3] = 0
    with pytest.raises(ValueError, match="w16"):
        checks.validate("sssp", x, ROW, COL, bad_weight, 1)
    x[3] = 1
    assert checks.validate("bfs", x, ROW, COL, WEIGHTS, 1) == 3


def test_wcc_never_rounds_labels_or_accepts_disconnected_merges(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(ROOT / "scripts/gpu"))
    x = np.array([0.0, 1.0, 1.0, 1.0, 4.0, 4.0, 6.0])
    assert checks.validate("wcc", x, ROW, COL, WEIGHTS, 1) == 4
    for label in (1, 4.2, np.nan, 6):
        x[4] = label
        with pytest.raises(ValueError):
            checks.validate("wcc", x, ROW, COL, WEIGHTS, 1)
    # Split the pair into singletons, then merge the intact pair with {1, 2, 3}.
    for labels in ((4, 5), (1, 1)):
        x[4:6] = labels
        with pytest.raises(ValueError, match="minimum vertex"):
            checks.validate("wcc", x, ROW, COL, WEIGHTS, 1)


@pytest.mark.parametrize("weighted", [False, True])
def test_rank_checks_use_new_edge_weights_and_the_original_orientation(weighted):
    # Solve the stationary system directly in dense arithmetic.
    n = len(ROW) - 1
    t = np.zeros((n, n))
    t[np.repeat(np.arange(n), np.diff(ROW)), COL] = WEIGHTS if weighted else 1.0
    t[t.sum(axis=1) == 0] = 1.0
    t /= t.sum(axis=1)[:, None]
    x = np.linalg.solve(np.eye(n) - 0.85 * t.T, np.full(n, 0.15 / n))
    op = "weighted_pr" if weighted else "pr"
    assert checks.validate(op, x, ROW, COL, WEIGHTS, 1) < 1e-12
    for bad in (x * 0.99, x[::-1], -x):
        with pytest.raises(ValueError):
            checks.validate(op, bad, ROW, COL, WEIGHTS, 1)
    with pytest.raises(ValueError):
        checks.validate("pr" if weighted else "weighted_pr", x, ROW, COL, WEIGHTS, 1)


def test_reference_answers_match_normalized_public_and_native_results():
    import hashlib

    def signature(x, dtype):
        return hashlib.sha256(np.array(x, dtype=dtype)).hexdigest()

    rank = np.array([0.4, 0.4, 0.2], dtype="<f8")
    manifest = {"vertices": 3, "graph": "small"}
    payload = {
        "source": 0,
        "manifest": manifest,
        "answers": {
            "pr": {"damping": 0.85, "sha": signature(rank, "<f8"), "check": 1e-10},
            "wcc": {"sha": signature([0, 0, 2], "<i4"), "check": 2},
            "bfs": {"sha": signature([0, 1, np.inf], "<f8"), "check": 2},
            "sssp": {"sha": signature([0, 7, np.inf], "<f8"), "check": 2},
        },
    }
    ref = checks.ReferenceAnswers(payload, manifest, 0, rank)
    assert ref.compare("sssp", [[0, 7, np.inf]])["check"] == 2
    assert ref.compare("bfs", [0, 1, -1]) == ref.compare("bfs", [0, 1, np.inf])
    assert ref.compare("pr", rank, 0)["cpu_l1"] == 0
    assert ref.compare("wcc", [0.0, 0.0, 2.0])["check"] == 2
    for op, x in (
        ("wcc", [0, 0.5, 2]),
        ("wcc", [0, 0, 2**32 + 2]),
        ("bfs", [0, 2, -1]),
        ("sssp", [[0, 7, -1]]),
        ("pr", rank[::-1]),
        ("pr", [np.nan, 0.4, 0.2]),
    ):
        with pytest.raises(ValueError):
            ref.compare(op, x, 1e-7)
    with pytest.raises(ValueError, match="source"):
        checks.ReferenceAnswers(payload, manifest, 1, rank)
    with pytest.raises(ValueError, match="vector"):
        checks.ReferenceAnswers(payload, manifest, 0, rank[::-1].copy())


def test_benchmark_wait_honors_width_visibility_and_unknown_samples(monkeypatch):
    from types import SimpleNamespace

    module = importlib.util.spec_from_file_location(
        "benchmark_idle", ROOT / "scripts/gpu/benchmark_idle.py"
    )
    guard = importlib.util.module_from_spec(module)
    module.loader.exec_module(guard)
    elapsed = []
    clock = SimpleNamespace(monotonic=lambda: sum(elapsed), sleep=elapsed.append)
    monkeypatch.setattr(guard, "time", clock)

    def sample(*states):
        return SimpleNamespace(
            devices=[
                SimpleNamespace(id=i, supported=(state != "unsupported"), idle=state)
                for i, state in enumerate(states)
            ]
        )

    other = sample(None, True, True)
    assert guard.ready(lambda: other, 2, 0) is other
    with pytest.raises(TimeoutError, match="unknown load"):
        guard.ready(lambda: other, 2, 0, prefix=True)
    with pytest.raises(ValueError, match="compatible"):
        guard.ready(lambda: sample(True, "unsupported"), 2, 2)
    assert not elapsed
    refresh = iter([sample(True, False), other, sample(True, True)])
    current = guard.ready(lambda: next(refresh), 2, 2, prefix=True)
    assert len(elapsed) == 2 and all(card.idle for card in current.devices)
    elapsed.clear()
    with pytest.raises(TimeoutError, match="Busy IDs"):
        guard.ready(lambda: sample(True, False), 2, 0.5)
    assert sum(elapsed) == pytest.approx(0.5)


@pytest.fixture
def state_driver(monkeypatch):
    pytest.importorskip("resource")
    folder = ROOT / "scripts/gpu"
    monkeypatch.syspath_prepend(str(folder))
    driver = importlib.util.spec_from_file_location(
        "state_driver", folder / "benchmark_state.py"
    )
    bench = importlib.util.module_from_spec(driver)
    driver.loader.exec_module(bench)
    return bench


def test_full_weight_traffic_accounts_for_encoded_bases(state_driver):
    def verify(sent, packed=0, pairs=0, values=0, saved=0):
        return state_driver._full_weight_bytes(
            dict(
                weight_full_h2d_bytes=sent,
                transfer_packed_h2d_bytes=packed,
                transfer_pair_bytes=pairs,
                transfer_paired_values=values,
                transfer_saved_h2d_bytes=saved,
            )
        )

    assert verify(0) == 0
    assert verify(24) == 24
    assert verify(191_606_827, 191_606_827, saved=1_341_247_789) == 1_532_854_616
    # A raw double, two byte weights, and three weights packed in two bytes.
    assert verify(12, 4, 2, 3, 36) == 48
    for invalid in [(1, 1), (8, 9), (6, 2), (2, 2, 1, 3, 30), (0, 0, 0, 0, 8)]:
        with pytest.raises(AssertionError):
            verify(*invalid)


@pytest.mark.parametrize("directed", [False, True])
def test_disjoint_version_batches_match_graph_orientation(
    monkeypatch, state_driver, directed
):
    """Each undirected edge changes both stored costs but consumes one draw."""
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_prepare_csr"):
        pytest.skip("requires native host preparation")
    bench = state_driver
    # Include self-loops, empty rows and a reciprocal pair split across GPUs.
    row = np.array([0, 0, 3, 4, 4, 6, 6, 8], dtype="i4")
    col = np.array([1, 2, 6, 1, 4, 6, 1, 4], dtype="i4")
    weights = np.array([1, 2, 3, 2, 16, 4, 3, 4], dtype="u1")
    monkeypatch.setattr(
        bench,
        "dataset",
        lambda root, name: ((row, col, weights), 1, {"directed": directed}),
    )
    monkeypatch.setattr(bench, "_chunks", lambda offsets: checks._chunks(offsets, 2))
    g = bench.Input("sample", (0, 1), None)
    assert g.main._native.directed == directed
    assert g.snapshots["sampleu"]._native.directed == directed
    assert g.edge_count == (8 if directed else 5)
    labels = np.array([0, 1, 1, 3, 1, 5, 1], dtype=np.float64)
    labels.flags.writeable = False
    expected = (4, bench.dig(labels), bench.dig(labels.astype("<i4")))
    assert g.check("wcc", labels, weights, 0) == expected
    assert g.check("wcc", labels, weights, 2) == expected
    wrong = labels.copy()
    wrong[3] = 1
    wrong.flags.writeable = False
    with pytest.raises(ValueError, match="minimum vertex"):
        g.check("wcc", wrong, weights, 1)
    seen = set()
    for pos, current, edits in g.edits(g.edge_count, 1 / g.edge_count):
        assert len(edits) == 1
        u, v, new = edits[0]
        assert directed or u <= v
        assert (
            len(pos) == len(g.main.updates(edits)) == (1 if directed or u == v else 2)
        )
        arcs = {(row.searchsorted(i, side="right") - 1, col[i]) for i in pos}
        assert arcs == ({(u, v)} if directed else {(u, v), (v, u)})
        assert not seen.intersection(pos)
        assert np.all(current == new) and np.all(current == weights[pos] % 16 + 1)
        seen.update(pos)
    assert seen == set(range(len(col)))
    assert all(len(p) == len(values) == len(es) == 0 for p, values, es in g.edits(2, 0))
    with pytest.raises(ValueError, match="disjoint"):
        list(g.edits(3, 0.9))


def test_chunked_scipy_reference_preserves_every_weak_component(monkeypatch):
    scipy = pytest.importorskip("scipy.sparse")
    monkeypatch.syspath_prepend(str(ROOT / "scripts/gpu"))
    spec = importlib.util.spec_from_file_location(
        "independent_reference", ROOT / "scripts/gpu/reference_answers.py"
    )
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        a = np.triu(rng.random((117, 117)) < 0.014, k=1)
        a[0, 6:43] = True
        a[:70, 70:] = False
        a[-4:, :] = a[:, -4:] = False
        a[-2, -2] = True
        graph = scipy.csr_matrix(a, dtype=np.uint8)
        graph.data[::4] = 0
        before = (graph.data.copy(), graph.indptr.copy(), graph.indices.copy())
        expected = reference.components(graph)
        for size in (1, 6, 37, 109, graph.nnz - 1, graph.nnz):
            assert reference.components(graph, chunk_arcs=size) == expected
        for saved, original in zip(before, (graph.data, graph.indptr, graph.indices)):
            np.testing.assert_array_equal(saved, original)
    with pytest.raises(ValueError):
        reference.components(graph, chunk_arcs=0)
