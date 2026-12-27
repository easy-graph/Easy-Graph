import pytest

import easygraph as eg


@pytest.mark.parametrize("graph_type", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize(
    "batch", [False, True], ids=["remove_node", "remove_nodes_from"]
)
def test_remove_nan_selfloop(graph_type, batch):
    x, y = float("nan"), float("nan")
    G = graph_type()
    G.add_edges_from([(x, x), (x, y), (y, x), (y, y)])
    assert G.node_index == {x: 0, y: 1}

    if batch:
        G.remove_nodes_from([x])
    else:
        G.remove_node(x)

    assert G.node_index == {y: 0}
    assert G.adj == {y: {y: {}}}
    if G.is_directed():
        assert G.pred == G.adj
