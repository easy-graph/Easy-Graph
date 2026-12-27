"""Build the current C++ extension before running these conversion regressions."""
from collections import OrderedDict
from collections import UserDict
from collections import defaultdict
from functools import partial

import numpy as np
import pytest

import easygraph as eg

from easygraph.tests import require_cpp


@pytest.mark.parametrize("graph_type", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize(
    "factory", [dict, OrderedDict, partial(defaultdict, list), UserDict]
)
def test_mapping_factory_numeric_attributes_reach_cpp_paths(graph_type, factory):
    cpp = require_cpp()
    graph = graph_type()
    graph.edge_attr_dict_factory = factory
    graph.node_attr_dict_factory = UserDict
    sources = ["a", "b", "c"]
    for node in sources:
        graph.add_node(node, score=3, description="metadata")
    for u, v, w, t in [
        ("a", "b", 5, 1),
        ("a", "c", 1, 5),
        ("c", "b", 1, 1),
        ("b", "a", 4, 4),
    ]:
        graph.add_edge(u, v, weight=w, time=t, description="metadata", extra=[1, 2])
    for phase in ("initial", "update", "delete"):
        if phase == "update":
            graph["a"]["b"]["weight"] = 0.5
        elif phase == "delete":
            del graph["a"]["c"]["time"]
        converted = cpp.cpp_graph_from_easygraph(graph, directed=graph.is_directed())
        for u in sources:
            assert converted.nodes[u] == {"score": 3}
            for v, attrs in graph[u].items():
                expected = {
                    key: attrs[key] for key in ("weight", "time") if key in attrs
                }
                assert converted[u][v] == expected
        # With three vertices, a shortest path uses at most one intermediate.
        columns = [
            sources.index(node)
            for node in sorted(converted.node_index, key=converted.node_index.get)
        ]
        for attribute in ("weight", "time"):
            direct = np.array(
                [
                    [
                        0
                        if u == v
                        else graph[u][v].get(attribute, 1)
                        if v in graph[u]
                        else np.inf
                        for v in sources
                    ]
                    for u in sources
                ]
            )
            expected = np.min(direct[:, :, None] + direct[None, :, :], axis=1)
            actual = cpp.cpp_dijkstra_rows(converted, sources, attribute)
            np.testing.assert_array_equal(actual, expected[:, columns])


def test_invalid_mapping_items_fail_explicitly():
    cpp = require_cpp()

    class InvalidItems(UserDict):
        def items(self):
            return [("weight", 2, 3)]

    graph = eg.DiGraph()
    graph.add_edge("a", "b", weight=2)
    graph._adj["a"]["b"] = InvalidItems(weight=2)
    with pytest.raises(ValueError, match="key/value pairs"):
        cpp.cpp_graph_from_easygraph(graph, directed=True)
