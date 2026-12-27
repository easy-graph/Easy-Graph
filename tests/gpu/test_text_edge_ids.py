"""Preserve original text IDs through the same compact graph and workflow."""
import gzip
import io

import numpy as np
import pytest

import easygraph as eg


@pytest.fixture
def named_table(tmp_path, monkeypatch):
    from easygraph.gpu import _cooperative

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(_cooperative, "cuda_devices_hidden", lambda: True)
    path = tmp_path / "named.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8-sig") as stream:
        stream.write(
            'source,target,weight\n001,1,2\n1,"上海,站",1.5\n001,"上海,站",7\n'
            '# comment\n"站#2",站甲,1\n'
        )
    return path


def test_named_source_and_representatives_survive_plan_and_run(named_table):
    graph, ids = eg.gpu.from_edgelist(named_table, relabel="text")
    assert ids == ("001", "1", "上海,站", "站#2", "站甲")
    assert len(graph) == 5
    source = ids.index("001")
    plan = graph.run("w1", source=source, dry_run=True, output="array")
    expected = [s.operation for s in plan.steps]
    assert expected == ["pr", "wcc", "bfs", "sssp"]
    result = graph.run("w1", source=source, output="array")
    assert [s.operation for s in result.steps] == expected * 2
    assert ids[np.argmax(result.last("pr"))] == "上海,站"
    np.testing.assert_array_equal(result.last("wcc"), [0, 0, 0, 3, 3])
    np.testing.assert_array_equal(result.last("bfs"), [0, 1, 1, -1, -1])
    np.testing.assert_array_equal(result.last("sssp"), [[0, 2, 3.5, np.inf, np.inf]])
    for i in range(4):
        np.testing.assert_array_equal(result.steps[i].value, result.steps[i + 4].value)


def test_preserve_embedded_punctuation_and_distinct_ids():
    original = (
        "\ufeff# note\n\nsource|target|weight\n"
        '"#a"|a|2\na|A|3\nA|" a "|4\n" a "|"x""y"|7\n'
    )
    for stream in (io.StringIO(original), io.BytesIO(original.encode())):
        graph, names = eg.gpu.from_edgelist(stream, relabel="text", delimiter="|")
        assert not stream.closed
        assert names == (" a ", "#a", "A", "a", 'x"y')
        assert graph.number_of_edges() == 4
    graph, ids = eg.gpu.from_edgelist(
        io.StringIO("source target\n0003 a\na 3\n"), relabel="text"
    )
    assert ids == ("0003", "3", "a")
    assert graph.number_of_edges() == 2


def test_python_rows_duplicate_order_and_labels(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    data = [("z", "a", 8), ("a", "z", 0), ("z", "z", 7)]
    for rows in (iter(data), np.array(data), np.asarray(data, dtype=object)):
        graph, ids = eg.gpu.from_edgelist(
            rows, relabel="text", directed=False, duplicates="last"
        )
        assert ids == ("a", "z") and graph.number_of_edges() == 2
        step = graph.run("sssp", source=ids.index("z"), output="array")
        assert step.last("sssp").tolist() == [[0, 0]]
    with pytest.raises(ValueError):
        eg.gpu.from_edgelist(data, relabel="text", directed=False)
    empty, ids = eg.gpu.from_edgelist([], relabel="text")
    assert not len(empty) and not ids


def test_named_array_writes_across_multiple_blocks(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    # Keep more than 2 MiB of UTF-8 labels, with different lengths.
    labels = tuple(f"{i:02d}" + "起点" * (8192 + i) for i in range(48))
    graph = eg.gpu.from_edgelist(zip(labels, labels[1:]), relabel="text")[0]
    path = tmp_path / "chain.npz"
    graph.save_npz(path, ids=labels)
    restored, ids = eg.gpu.from_npz(path, return_ids=True)
    assert ids == labels
    run = restored.run("bfs", source=0, output="array")
    np.testing.assert_array_equal(run.last("bfs"), np.arange(len(labels)))


@pytest.mark.parametrize(
    "rows",
    [
        [("x", 1)],
        [("", "x")],
        [("x", "  ")],
        [("x", "a\x00")],
        [("x", "a\n")],
        [("x", "a", -1), ("x", "a", 1)],
        [("a", "b", np.nan)],
        [("a", "b", np.inf)],
        [("a", "b", True)],
        [("a", "b", 2**53)],
        [("a", "b", 1), ("b", "a")],
        np.empty((0, 4)),
        np.ma.array([["x", "y"]], mask=[[1, 0]]),
    ],
)
def test_bad_named_inputs_are_rejected(rows):
    with pytest.raises(ValueError):
        eg.gpu.from_edgelist(rows, relabel="text", duplicates="last")


def test_invalid_options_and_missing_source_fail_before_execution(
    named_table, tmp_path, monkeypatch
):
    from easygraph.gpu import _cooperative

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected device probe or execution")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_cooperative, "mygpu", unexpected)
    monkeypatch.setattr(_cooperative, "dispatch", unexpected)
    with pytest.raises(ValueError, match="Cannot infer labels"):
        eg.gpu.from_edgelist(named_table, relabel="text", num_nodes=5)
    graph, ids = eg.gpu.from_edgelist(named_table, relabel="text")
    with pytest.raises(TypeError, match="unexpected keyword argument.*source"):
        graph.run([("pr", {"source": ids.index("1")})])

    # Compact inputs use positions. Exercise label lookup on a named graph.
    named = eg.DiGraph()
    named.add_nodes_from(ids)
    named.add_edge("001", "1")
    assert "001" in named and "1" in named and "01" not in named
    with pytest.raises(ValueError, match="Source node '01' for bfs is not in graph 0"):
        eg.gpu.run(named, "bfs", source="01")
    assert list(tmp_path.iterdir()) == [named_table]


def test_reused_row_has_value_semantics():
    def records():
        row = ["same", "", 0]
        for i in range(10):
            row[1:] = [str(i), i + 1]
            yield row

    graph, ids = eg.gpu.from_edgelist(records(), relabel="text")
    assert ids == (*map(str, range(10)), "same")
    assert graph.number_of_edges() == 10


def test_block_boundaries_mixed_weights_and_native_parity(monkeypatch):
    from easygraph.gpu import _prepared_graph
    from easygraph.gpu import _text_labels

    native = _prepared_graph._native()
    fast = getattr(native, "_graph_text_columns", None)
    calls = []
    if fast is not None:

        def observe(*args):
            answer = fast(*args)
            calls.append(answer is not None)
            return answer

        monkeypatch.setattr(native, "_graph_text_columns", observe)
    raw = (
        "source,target,weight\n"
        + 'é,"a,b",255\n' * 8192
        + "e\u0301,é,3e-1\n" * 8191
        + '"a,b",é,1.5\n'
        + "e\u0301,x, +02\n"
        + "x,𠮷,4\n"
    )

    def parse():
        return _text_labels.columns(
            _text_labels.records(io.StringIO(raw), None), table=True
        )

    actual = parse()
    if fast is not None:
        assert calls == [True, True, False]
    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    slow = parse()
    assert actual[4] == slow[4] == ("a,b", "e\u0301", "x", "é", "𠮷")
    assert actual[3] == slow[3] == 255
    for i in range(3):
        np.testing.assert_array_equal(actual[i], slow[i])
    assert actual[2][8191] == 255 and actual[2][8192] == 0.3
    assert actual[2][-3:].tolist() == [1.5, 2, 4]
    monkeypatch.undo()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    graph, ids = eg.gpu.from_edgelist(
        io.StringIO(raw), relabel="text", directed=False, duplicates="last"
    )
    assert ids == actual[4] and graph.number_of_edges() == 4
    step = graph.run("sssp", source=ids.index("é"), output="array")
    np.testing.assert_allclose(step.last("sssp"), [[1.5, 0.3, 2.3, 0, 6.3]])


@pytest.mark.parametrize(
    "last",
    [
        "a,b,1e999",
        "a,b,-1",
        "a,b,nan",
        "a,b,9007199254740992",
        "a,b,3.4.2",
        "a,b",
        "a,\u3000,1",
        "a,\0,1",
        '"a\nb",c,2',
    ],
)
def test_error_in_later_block_is_not_hidden(last):
    source = io.StringIO("a,b,2\n" * (8192 + 1111) + last + "\n")
    with pytest.raises(ValueError):
        eg.gpu.from_edgelist(source, relabel="text", duplicates="last")
