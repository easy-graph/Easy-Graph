"""Fast private text blocks and Python's strict edge-table reader must agree."""

import csv
import gzip
import io

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _edgelist
from easygraph.gpu import _prepared_graph
from easygraph.gpu import _text_labels


def table(text, path, sep=None):
    original = io.StringIO(text, newline=None)
    expected = _text_labels.columns(_text_labels.records(original, sep), table=True)
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8-sig", newline="") as stream:
        stream.write(text)
    with opener(path, "rt", encoding="utf-8-sig", newline=None) as stream:
        actual = _text_labels.file_columns(stream, sep)
    assert actual[3:] == expected[3:]
    for x, y in zip(actual[:3], expected[:3]):
        if y is None:
            assert x is None
        else:
            assert x.dtype == y.dtype
            np.testing.assert_array_equal(x, y)
    return expected


@pytest.mark.parametrize(
    "labels",
    [
        ["001", "1", "a#b", " x ", " a,b "],
        ['x"y', '"', '"""', '"甲,乙"#', '站"1', "站1"],
        ["é", "ç", "a,b", "ñ"],
        ["站甲", "站乙", "0", "e\u0301", "é", " 桥,1"],
        ["𠮷", "😀", "A", "a", " x ", "#0"],
    ],
)
@pytest.mark.parametrize("sep", [",", ";", "\t"])
def test_large_quoted_file_crossing_small_read_blocks(
    labels, sep, tmp_path, monkeypatch
):
    out = io.StringIO()
    out.write("\n   # preamble\r\n")
    writer = csv.writer(out, delimiter=sep, quoting=csv.QUOTE_ALL)
    writer.writerow(["source", "TARGET", "weight"])
    for i in range(900):
        if not i % 41:
            out.write("   \n\u3000# comment\n")
        writer.writerow(
            [labels[i // 3 % len(labels)], labels[i % len(labels)], (i % 13) + 1]
        )
    out.write("#" * 16384 + "\n")
    text = out.getvalue().rstrip("\n")
    monkeypatch.setattr(_edgelist, "_TEXT_BLOCK", 313)
    calls = []
    native = _prepared_graph._native()
    fast = getattr(native, "_graph_text_block", None)
    if fast:

        def observe(*args):
            result = fast(*args)
            calls.append(result is not None)
            return result

        monkeypatch.setattr(native, "_graph_text_block", observe)
    result = table(text, tmp_path / "links", sep)
    if fast:
        assert len(calls) > 5 and all(calls)
    assert result[-1] == tuple(sorted(labels))


def test_cost_spellings_long_rows_and_name_mapping_in_gzip(tmp_path, monkeypatch):
    monkeypatch.setattr(_edgelist, "_TEXT_BLOCK", 6711)
    text = "".join(f'"u,{i}",dst,{i%255}\n' for i in range(11000))
    text += '"u,0",dst,1.75\n"u,7",dst,9e1'
    f = tmp_path / "links.csv.gz"
    _, _, _, _, ids = table(text, f)
    g, names = eg.gpu.from_edgelist(f, relabel="text", duplicates="last")
    assert names == ids and g.number_of_edges() == 11000
    with gzip.open(f, "rt", encoding="utf-8-sig", newline=None) as stream:
        x, y, w, _, _ = _text_labels.file_columns(stream, None, labels=ids)
    changes = g.weight_updates(x, y, w)
    assert len(changes) == 11002
    assert changes[-2:].tolist() == [
        (ids.index("u,0"), ids.index("dst"), 1.75),
        (ids.index("u,7"), ids.index("dst"), 90),
    ]
    assert g._weight[g._position(ids.index("u,7"), ids.index("dst"))] == 90
    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    other, labels = eg.gpu.from_edgelist(f, relabel="text", duplicates="last")
    assert labels == ids
    for x, y in zip(
        (g._row, g._col, g._weight), (other._row, other._col, other._weight)
    ):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize(
    "tail",
    [
        '"a""b",é,1.75',
        "station,é, +12",
        '" a ",é,4.0',
        "b,é,1e-10",
        "b,é,0020",
        "b,é,256",
        "b,é,0",
        "b,é,1_001",
    ],
)
def test_reader_restarts_without_duplicating_valid_prefix(tmp_path, monkeypatch, tail):
    monkeypatch.setattr(_edgelist, "_TEXT_BLOCK", 4096)
    text = "a,b,3\n" * 4097 + tail
    x, _, _, _, _ = table(text, tmp_path / "a.csv")
    assert len(x) == 4098


@pytest.mark.parametrize(
    "tail",
    [
        '"a\nx",b,1',
        '"a"z,b,1',
        "b,x,inf",
        "b,x,1e999",
        "b,x,-1",
        "b,\u3000,1",
        "a,b",
        "a,b,1,2",
        '"",b,1',
        "a,b,9007199254740993",
        "a,b,not_a_cost",
        "b,xx\x00zz,4",
    ],
)
def test_bad_suffixes_are_reported_just_as_in_the_original_reader(
    tmp_path, monkeypatch, tail
):
    monkeypatch.setattr(_edgelist, "_TEXT_BLOCK", 4096)
    text = "a,b,1\n" * 4096 + tail
    f = tmp_path / "problem"
    f.write_text(text, encoding="utf8")
    messages = []
    for obj in (f, io.StringIO(text)):
        with pytest.raises(ValueError) as caught:
            eg.gpu.from_edgelist(obj, relabel="text", duplicates="last")
        messages.append(str(caught.value))
    assert messages[0] == messages[1]


def test_file_reader_respects_csv_field_size_limit_and_no_header(tmp_path):
    before = csv.field_size_limit()
    f = tmp_path / "edges"
    f.write_text("a,b\n" * 5000 + "abcdefghijkl,b\n")
    try:
        csv.field_size_limit(8)
        with pytest.raises(ValueError):
            eg.gpu.from_edgelist(f, relabel="text", duplicates="last")
    finally:
        csv.field_size_limit(before)
    g, labels = eg.gpu.from_edgelist(f, relabel="text", duplicates="last")
    assert g.number_of_edges() == 2 and labels == ("a", "abcdefghijkl", "b")
