"""Vertex lookups preserve original identifiers, step order and array layouts."""

import numpy as np
import pytest

import easygraph as eg


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture
def stops(tmp_path):
    f = tmp_path / "stops.csv"
    f.write_text(
        "source,target,weight\n001,1,2\n1,001,0\n1,港,1.5\n001,港,9\nX,Y,4\n",
        encoding="utf8",
    )
    return f


def read_stops(stops, packed):
    graph, ids = eg.gpu.from_edgelist(stops, relabel="text")
    if packed:
        path = stops.with_suffix(".npz")
        graph.save_npz(path, ids=ids)
        graph, ids = eg.gpu.from_npz(path, return_ids=True)
    assert ids == ("001", "1", "X", "Y", "港")
    return graph, ids


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_values_match_raw_arrays_and_components(stops, packed, stream):
    graph, names = read_stops(stops, packed)
    columns = [names.index(v) for v in ("港", "001", "Y", "1", "港")]
    sequence = ["pr", "bfs", "sssp", "wcc", "scc", "kcore"]
    seen = []
    options = dict(on_step=seen.append, keep="none") if stream else {}
    run = graph.run(sequence, source=names.index("001"), cycles=2, **options)
    steps = seen if stream else run.steps
    assert [(s.cycle, s.operation) for s in steps] == [
        (i, op) for i in range(2) for op in sequence
    ]
    assert len(run.steps) == 12
    assert all((s.value is None) == stream for s in run.steps)
    pr, bfs, sssp, wcc, scc, core = [s.value for s in steps[:6]]
    assert names[pr.argmax()] == "港"
    assert core.shape == pr.shape == bfs.shape == (5,) and sssp.shape == (1, 5)
    np.testing.assert_array_equal(bfs[columns], [1, 0, -1, 1, 1])
    np.testing.assert_array_equal(sssp[0, columns], [3.5, 0, np.inf, 2, 3.5])
    np.testing.assert_array_equal(wcc, [0, 0, 2, 2, 0])
    np.testing.assert_array_equal(scc, [0, 0, 2, 3, 4])
    np.testing.assert_array_equal(core, [2, 2, 1, 1, 2])
    for first, second in zip(steps[:6], steps[6:]):
        assert first.value.dtype == second.value.dtype
        np.testing.assert_array_equal(first.value, second.value)


def test_sorted_numeric_labels_and_trailing_isolate(tmp_path):
    f = tmp_path / "wide.csv"
    start = -(2**63)
    f.write_text(f"{start},1,0\n9,10,1\n")
    graph, labels = eg.gpu.from_edgelist(f, relabel=True)
    np.testing.assert_array_equal(labels, [start, 1, 9, 10])
    run = graph.run(["sssp", "wcc"], source=0)
    np.testing.assert_array_equal(run.last("sssp"), [[0, 0, np.inf, np.inf]])
    np.testing.assert_array_equal(labels[run.last("wcc")], [start, start, 9, 9])
    f.write_text("0,2\n2,3\n")
    g = eg.gpu.from_edgelist(f, num_nodes=5)
    run = g.run(["bfs", "wcc"], source=0)
    np.testing.assert_array_equal(run.last("bfs"), [0, -1, 1, 2, -1])
    np.testing.assert_array_equal(run.last("wcc"), [0, 1, 0, 0, 4])


def test_each_input_resolves_the_same_spelling_in_its_own_order(stops, tmp_path):
    first, names = read_stops(stops, True)
    f = tmp_path / "b"
    f.write_text("-11,1,7\n-11,22,5\n-20,-11,3\n")
    second, labels = eg.gpu.from_edgelist(f, relabel=True)
    assert list(labels) == [-20, -11, 1, 22]
    a, b = names.index("001"), list(labels).index(-11)
    x, y = names.index("1"), list(labels).index(1)
    run = eg.gpu.run(
        (first, second),
        "w2",
        graph_sources=(a, b),
        output="array",
        updates=[[(a, x, 0.25)]],
        cycles=1,
    )
    assert [(s.graph_index, s.operation) for s in run.steps] == [
        (0, "bfs"),
        (0, "sssp"),
        (1, "bfs"),
        (0, "sssp"),
    ]
    before, changed, other, repeat = run.steps
    assert before.value[x] == other.value[y] == 1
    assert changed.value[0, x] == repeat.value[0, x] == 0.25


def test_text_weight_changes_reach_each_callback(tmp_path):
    path = tmp_path / "edges.csv"
    path.write_text("001,a,9\n001,甲,2\n甲,a,1\n", encoding="utf8")
    graph, ids = eg.gpu.from_edgelist(path, relabel="text")
    start = ids.index("001")
    seen = []
    graph.run(
        "q3",
        source=start,
        updates=[[], [(start, ids.index("a"), 1)]],
        keep="none",
        on_step=seen.append,
    )
    assert [s.cycle for s in seen] == [0] * 4 + [1] * 4
    assert [s.value.max() for s in seen if s.operation == "sssp"] == [3, 2]
    np.testing.assert_array_equal(seen[0].value, [0, 1, 1])
    np.testing.assert_array_equal(seen[2].value, [0, 0, 0])
    assert seen[3].value.max() > 0


def test_compact_target_filter_stops_before_execution(stops, monkeypatch):
    from easygraph.gpu import _cooperative

    graph, names = read_stops(stops, False)
    monkeypatch.setattr(
        _cooperative, "dispatch", lambda *a, **kw: pytest.fail("unexpected execution")
    )
    with pytest.raises(ValueError, match="Compact inputs require full paths"):
        graph.run([("sssp", {"target": names.index("港")})], source=names.index("001"))
    assert list(stops.parent.iterdir()) == [stops]
