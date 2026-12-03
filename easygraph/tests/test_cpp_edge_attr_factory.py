"""Build the current C++ extension before running these conversion regressions."""
from collections import OrderedDict, UserDict, defaultdict
from functools import partial

import cpp_easygraph as cpp
import easygraph as eg
import networkx as nx
import numpy as np
import pytest


@pytest.mark.parametrize('graph_type', [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize('factory', [dict, OrderedDict, partial(defaultdict, list), UserDict])
def test_mapping_factory_numeric_attributes_reach_cpp_paths(graph_type, factory):
    graph=graph_type();graph.edge_attr_dict_factory=factory
    graph.node_attr_dict_factory=UserDict
    for node in ('a','b','c'):graph.add_node(node,score=3,description='metadata')
    for u,v,w,t in [('a','b',5,1),('a','c',1,5),('c','b',1,1),('b','a',4,4)]:
        graph.add_edge(u,v,weight=w,time=t,description='metadata',extra=[1,2])
    for phase in ('initial','update','delete'):
        if phase=='update':graph['a']['b']['weight']=.5
        elif phase=='delete':del graph['a']['c']['time']
        oracle=nx.DiGraph() if graph.is_directed() else nx.Graph()
        oracle.add_nodes_from(graph.nodes)
        for u in graph.nodes:
            for v,attrs in graph[u].items():oracle.add_edge(u,v,**dict(attrs))
        for attribute in ('weight','time'):
            # The CPU linkgraph is constructed for this requested attribute.
            converted=cpp.cpp_graph_from_easygraph(graph,directed=graph.is_directed())
            for u in graph.nodes:
                assert converted.nodes[u]['score']==3
                assert 'description' not in converted.nodes[u]
                for v,attrs in graph[u].items():
                    for key in ('weight','time'):
                        if key in attrs:assert converted[u][v][key]==attrs[key]
                    assert 'description' not in converted[u][v]
                    assert 'extra' not in converted[u][v]
            sources=list(graph.nodes)
            actual=np.asarray(cpp.cpp_dijkstra_multisource(converted,sources,attribute))
            # Native dense columns follow node_index, not unordered_map-backed
            # public node-attribute dictionary iteration order.
            target_nodes=sorted(converted.node_index,key=converted.node_index.get)
            expected=np.array([[nx.single_source_dijkstra_path_length(oracle,s,weight=attribute)[n]
                                for n in target_nodes] for s in sources])
            np.testing.assert_array_equal(actual,expected)


def test_invalid_mapping_items_fail_explicitly():
    class InvalidItems(UserDict):
        def items(self):return [('weight',2,3)]
    graph=eg.DiGraph();graph.add_edge('a','b',weight=2)
    graph._adj['a']['b']=InvalidItems(weight=2)
    with pytest.raises(ValueError,match='key/value pairs'):
        cpp.cpp_graph_from_easygraph(graph,directed=True)
