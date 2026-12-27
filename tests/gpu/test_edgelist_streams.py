"""Public edge-list readers preserve input order and per-row callbacks."""

import pytest

import easygraph as eg


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("prefix", [0, 1025])
def test_factory_only_applies_while_generator_is_suspended(monkeypatch, kind, prefix):
    def rows():
        for _ in range(prefix):
            yield b"a b 1"
        with monkeypatch.context() as patch:
            factory = staticmethod(lambda: {"tag": "here"})
            patch.setattr(kind, "edge_attr_dict_factory", factory)
            yield b"b c 2"
        yield b"c d 3"

    g = eg.read_edgelist(rows(), create_using=kind, data=[("weight", float)])
    if prefix:
        assert g["a"]["b"] == {"weight": 1.0}
    assert g["b"]["c"] == {"tag": "here", "weight": 2.0}
    assert g["c"]["d"] == {"weight": 3.0}


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("data", [[("weight", float)], (("weight", float),), False])
def test_generator_factory_failure_leaves_next_row_unread(monkeypatch, kind, data):
    def reject():
        raise RuntimeError("rejected edge")

    def rows():
        with monkeypatch.context() as patch:
            patch.setattr(kind, "edge_attr_dict_factory", staticmethod(reject))
            yield "a b 1"
        yield "b c invalid"

    lines = rows()
    with pytest.raises(RuntimeError, match="rejected edge"):
        eg.parse_edgelist(lines, create_using=kind, data=data)
    assert next(lines) == "b c invalid"


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("weighted", [True, False])
def test_custom_line_rejects_missing_node(kind, weighted):
    class MissingNode(str):
        def strip(self):
            return self

        def split(self, sep=None):
            return [None, "b", "1"]

    lines = iter(["a b 1"] * 1025 + [MissingNode("? b 1"), "b c 2"])
    with pytest.raises(ValueError, match="None cannot be a node"):
        if weighted:
            eg.read_weighted_edgelist(lines, create_using=kind)
        else:
            eg.read_edgelist(lines, create_using=kind, data=False)
    assert next(lines) == "b c 2"


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("data", [[("weight", float)], (("weight", float),)])
def test_alternating_weights_preserve_order_and_duplicates(kind, data):
    lines = ["a b 1", "a c", "a d 2", "a b"] * 4600 + ["a b 3", "a d"]
    g = eg.parse_edgelist(iter(lines), create_using=kind, data=data)
    assert list(g) == ["a", "b", "c", "d"]
    assert list(g["a"].items()) == [
        ("b", {"weight": 3.0}),
        ("c", {}),
        ("d", {"weight": 2.0}),
    ]


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize(
    "hook",
    [
        "node_attr_dict_factory",
        "adjlist_inner_dict_factory",
        "edge_attr_dict_factory",
        "add_edge",
    ],
)
def test_generator_rejection_after_plain_prefix(monkeypatch, kind, hook):
    def reject(*args, **kwargs):
        raise ValueError("rejected during insertion")

    def rows():
        for _ in range(1025):
            yield "1 2 1"
        with monkeypatch.context() as patch:
            patch.setattr(kind, hook, staticmethod(reject))
            yield "2 3 4"
        yield "bad next line"

    lines = rows()
    with pytest.raises(ValueError, match="rejected during insertion"):
        eg.parse_edgelist(
            lines, create_using=kind, nodetype=int, data=[("weight", float)]
        )
    assert next(lines) == "bad next line"


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_generator_mixed_rows_and_custom_decoder(kind):
    data = [("weight", float)]
    seen = []

    def rows():
        for i in range(1025):
            yield f"{i} {i+1}"
        yield "4 4 -0.0"
        yield "4 4"
        data[0] = ("tag", lambda text: seen.append(text) or text)
        yield "4 4 007"
        assert seen == ["007"]
        yield "4 1026 end"

    g = eg.parse_edgelist(rows(), create_using=kind, nodetype=int, data=data)
    assert g[4][4]["weight"].hex() == (-0.0).hex()
    assert g[4][4]["tag"] == "007" and g[4][1026] == {"tag": "end"}
    assert g._node_index == {i: i for i in range(1027)}
    assert g._id == 1027
    assert (g.pred if g.is_directed() else g.adj)[4][4] is g[4][4]
    before = g.degree()[4]
    g[4][4]["weight"] = 5.0
    assert g.degree()[4] == before + 10
