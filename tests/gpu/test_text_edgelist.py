"""Text edge lists share labels without freezing a caller's weight list."""

import io

from types import SimpleNamespace
from unittest.mock import ANY
from unittest.mock import Mock

import pytest

import easygraph as eg


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("data", [[("weight", float)], (("weight", float),), False])
def test_text_labels_across_batches(kind, data):
    # Exercise the Python prefix, two native blocks and a missing-weight row.
    lines = (
        "source hub 1\n" * 1024
        + "hub target 2\n" * 16384
        + "last hub 3.5 # comment\nhub hub 4\nsource hub\nsource hub 5\n"
    )
    g = eg.read_edgelist(io.BytesIO(lines.encode()), data=data, create_using=kind)
    assert list(g) == ["source", "hub", "target", "last"]
    assert g.number_of_edges() == 4
    assert g["source"]["hub"] == ({"weight": 5.0} if data else {})
    labels = {x: x for x in g}
    reverse = g.pred if g.is_directed() else g.adj
    for u, row in g.adj.items():
        for v, attrs in row.items():
            assert v is labels[v]
            assert reverse[v][u] is attrs
    assert all(u is labels[u] for row in reverse.values() for u in row)
    before = g.degree()["hub"]
    g["hub"]["hub"]["weight"] = 6.0
    assert g.degree()["hub"] == before + (4 if data else 10)


@pytest.mark.parametrize("count", [1, 1024, 1031, 17410])
def test_weight_list_changes_between_yields(count):
    name = "".join(["wei", "ght"])
    data = [(name, float)]
    seen = []

    def lines():
        for _ in range(count):
            yield b"first second 1.25\n"
        data[0] = ("tag", lambda s: seen.append(s) or s)
        yield b"second third 007\n"
        assert seen == ["007"]
        data.append(("group", int))
        yield b"first second red 7\n"

    g = eg.read_edgelist(lines(), data=data)
    assert next(iter(g["first"]["second"])) is name
    assert g["first"]["second"] == {"weight": 1.25, "tag": "red", "group": 7}
    assert g["second"]["third"] == {"tag": "007"}
    assert seen == ["007", "red"]


def test_weight_list_fallback_does_not_restart_input():
    class Lines:
        started = False
        rows = iter(["first second 2"] * 1050 + ["last second", "last first 3"])

        def __iter__(self):
            assert not self.started
            self.started = True
            return self

        def __next__(self):
            return next(self.rows)

    g = eg.parse_edgelist(Lines(), data=[("weight", float)])
    assert g["last"]["second"] == {}
    assert g["last"]["first"] == {"weight": 3.0}


@pytest.mark.parametrize(
    "bad, error", [("2 3 oops", TypeError), ("2 3 4 5", IndexError)]
)
def test_weight_list_failure_leaves_iterator_at_next_line(bad, error):
    lines = iter(["1 2 3"] * 1200 + [bad, "3 4 5"])
    with pytest.raises(error) as exc:
        eg.parse_edgelist(lines, nodetype=int, data=[("weight", float)])
    assert next(lines) == "3 4 5"
    if error is TypeError:
        assert isinstance(exc.value.__cause__, ValueError)
        assert "Failed to convert weight data oops" in str(exc.value)


def test_weight_list_preserves_supplied_graph_and_node_hook():
    g = eg.DiGraph()
    g.add_edge("old", "old")
    seen = []

    def cast(label):
        seen.append((label, len(g)))
        return label

    def lines():
        yield "source hub 1"
        assert g["source"]["hub"] == {"weight": 1.0}
        yield "hub last 2"

    assert (
        eg.parse_edgelist(
            lines(), create_using=g, nodetype=cast, data=[("weight", float)]
        )
        is g
    )
    assert seen == [("source", 0), ("hub", 0), ("hub", 2), ("last", 2)]


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("data", [[("weight", float)], (("weight", float),)])
def test_factory_failure_precedes_next_record(monkeypatch, kind, data):
    def reject():
        raise RuntimeError("rejected edge")

    monkeypatch.setattr(kind, "edge_attr_dict_factory", staticmethod(reject))
    lines = iter(["a b 1", "b c invalid"])
    with pytest.raises(RuntimeError, match="rejected edge"):
        eg.parse_edgelist(lines, create_using=kind, data=data)
    assert next(lines) == "b c invalid"


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("data", [[("weight", float)], (("weight", float),)])
def test_weight_runs_preserve_order_and_missing_values(monkeypatch, kind, data):
    def single_edge(*args, **kwargs):
        pytest.fail("Plain two- and three-column runs should both be batched")

    monkeypatch.setattr(kind, "add_edge", single_edge)
    lines = ["a b -0.0"] + ["c b"] * 18500 + ["a b", "c b 1.0000000000000002", "c b"]
    g = eg.parse_edgelist(lines, create_using=kind, data=data)
    assert list(g) == ["a", "b", "c"]
    assert g["a"]["b"]["weight"].hex() == (-0.0).hex()
    assert g["c"]["b"]["weight"] == 1.0000000000000002


def test_label_reuse_at_capacity():
    lines = (f"hub leaf{i}" for i in range(65537))
    g = eg.parse_edgelist(lines, data=[("weight", float)])
    hub = next(iter(g))
    assert len(g) == 65538
    assert all(next(iter(g[v])) is hub for v in g[hub])


@pytest.mark.parametrize("data", [False, True, (("weight", float),)])
def test_legacy_reader(monkeypatch, data):
    from easygraph.classes import _native_graphs

    read = Mock(return_value=([], None))
    monkeypatch.setattr(_native_graphs, "_cpp", SimpleNamespace(_graph_read_lines=read))
    eg.parse_edgelist(["#"] * 1025, nodetype=int, data=data)
    read.assert_called_once_with(
        ANY, "#", None, True, type(data) is tuple, data is False
    )
