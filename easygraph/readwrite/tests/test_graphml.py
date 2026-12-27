import io
import os
import tempfile

from pathlib import Path
from xml.etree.ElementTree import fromstring

import pytest

import easygraph as eg

from easygraph.readwrite.graphml import GraphMLWriter
from easygraph.utils import edges_equal
from easygraph.utils import nodes_equal


class BaseGraphML:
    @classmethod
    def setup_class(cls):
        cls.simple_directed_data = """<?xml version="1.0" encoding="UTF-8"?>
<!-- This file was written by the JAVA GraphML Library.-->
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <graph id="G" edgedefault="directed">
    <node id="n0"/>
    <node id="n1"/>
    <node id="n2"/>
    <node id="n3"/>
    <node id="n4"/>
    <node id="n5"/>
    <node id="n6"/>
    <node id="n7"/>
    <node id="n8"/>
    <node id="n9"/>
    <node id="n10"/>
    <edge id="foo" source="n0" target="n2"/>
    <edge source="n1" target="n2"/>
    <edge source="n2" target="n3"/>
    <edge source="n3" target="n5"/>
    <edge source="n3" target="n4"/>
    <edge source="n4" target="n6"/>
    <edge source="n6" target="n5"/>
    <edge source="n5" target="n7"/>
    <edge source="n6" target="n8"/>
    <edge source="n8" target="n7"/>
    <edge source="n8" target="n9"/>
  </graph>
</graphml>"""
        cls.simple_directed_graph = eg.DiGraph()
        cls.simple_directed_graph.add_node("n10")
        cls.simple_directed_graph.add_edge("n0", "n2", id="foo")
        cls.simple_directed_graph.add_edge("n0", "n2")
        cls.simple_directed_graph.add_edges_from(
            [
                ("n1", "n2"),
                ("n2", "n3"),
                ("n3", "n5"),
                ("n3", "n4"),
                ("n4", "n6"),
                ("n6", "n5"),
                ("n5", "n7"),
                ("n6", "n8"),
                ("n8", "n7"),
                ("n8", "n9"),
            ]
        )

        cls.attribute_data = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
      xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
      xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
        http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <key id="d0" for="node" attr.name="color" attr.type="string">
    <default>yellow</default>
  </key>
  <key id="d1" for="edge" attr.name="weight" attr.type="double"/>
  <graph id="G" edgedefault="directed">
    <node id="n0">
      <data key="d0">green</data>
    </node>
    <node id="n1"/>
    <node id="n2">
      <data key="d0">blue</data>
    </node>
    <node id="n3">
      <data key="d0">red</data>
    </node>
    <node id="n4"/>
    <node id="n5">
      <data key="d0">turquoise</data>
    </node>
    <edge id="e0" source="n0" target="n2">
      <data key="d1">1.0</data>
    </edge>
    <edge id="e1" source="n0" target="n1">
      <data key="d1">1.0</data>
    </edge>
    <edge id="e2" source="n1" target="n3">
      <data key="d1">2.0</data>
    </edge>
    <edge id="e3" source="n3" target="n2"/>
    <edge id="e4" source="n2" target="n4"/>
    <edge id="e5" source="n3" target="n5"/>
    <edge id="e6" source="n5" target="n4">
      <data key="d1">1.1</data>
    </edge>
  </graph>
</graphml>
"""
        cls.attribute_graph = eg.DiGraph(id="G")
        cls.attribute_graph.graph["node_default"] = {"color": "yellow"}
        cls.attribute_graph.add_node("n0", color="green")
        cls.attribute_graph.add_node("n2", color="blue")
        cls.attribute_graph.add_node("n3", color="red")
        cls.attribute_graph.add_node("n4")
        cls.attribute_graph.add_node("n5", color="turquoise")
        cls.attribute_graph.add_edge("n0", "n2", id="e0", weight=1.0)
        cls.attribute_graph.add_edge("n0", "n1", id="e1", weight=1.0)
        cls.attribute_graph.add_edge("n1", "n3", id="e2", weight=2.0)
        cls.attribute_graph.add_edge("n3", "n2", id="e3")
        cls.attribute_graph.add_edge("n2", "n4", id="e4")
        cls.attribute_graph.add_edge("n3", "n5", id="e5")
        cls.attribute_graph.add_edge("n5", "n4", id="e6", weight=1.1)

        cls.node_attribute_default_data = """<?xml version="1.0" encoding="UTF-8"?>
        <graphml xmlns="http://graphml.graphdrawing.org/xmlns"
              xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
              xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
                http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
          <key id="d0" for="node" attr.name="boolean_attribute" attr.type="boolean"><default>false</default></key>
          <key id="d1" for="node" attr.name="int_attribute" attr.type="int"><default>0</default></key>
          <key id="d2" for="node" attr.name="long_attribute" attr.type="long"><default>0</default></key>
          <key id="d3" for="node" attr.name="float_attribute" attr.type="float"><default>0.0</default></key>
          <key id="d4" for="node" attr.name="double_attribute" attr.type="double"><default>0.0</default></key>
          <key id="d5" for="node" attr.name="string_attribute" attr.type="string"><default>Foo</default></key>
          <graph id="G" edgedefault="directed">
            <node id="n0"/>
            <node id="n1"/>
            <edge id="e0" source="n0" target="n1"/>
          </graph>
        </graphml>
        """
        cls.node_attribute_default_graph = eg.DiGraph(id="G")
        cls.node_attribute_default_graph.graph["node_default"] = {
            "boolean_attribute": False,
            "int_attribute": 0,
            "long_attribute": 0,
            "float_attribute": 0.0,
            "double_attribute": 0.0,
            "string_attribute": "Foo",
        }
        cls.node_attribute_default_graph.add_node("n0")
        cls.node_attribute_default_graph.add_node("n1")
        cls.node_attribute_default_graph.add_edge("n0", "n1", id="e0")

        cls.attribute_named_key_ids_data = """<?xml version='1.0' encoding='utf-8'?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <key id="edge_prop" for="edge" attr.name="edge_prop" attr.type="string"/>
  <key id="prop2" for="node" attr.name="prop2" attr.type="string"/>
  <key id="prop1" for="node" attr.name="prop1" attr.type="string"/>
  <graph edgedefault="directed">
    <node id="0">
      <data key="prop1">val1</data>
      <data key="prop2">val2</data>
    </node>
    <node id="1">
      <data key="prop1">val_one</data>
      <data key="prop2">val2</data>
    </node>
    <edge source="0" target="1">
      <data key="edge_prop">edge_value</data>
    </edge>
  </graph>
</graphml>
"""
        cls.attribute_named_key_ids_graph = eg.DiGraph()
        cls.attribute_named_key_ids_graph.add_node("0", prop1="val1", prop2="val2")
        cls.attribute_named_key_ids_graph.add_node("1", prop1="val_one", prop2="val2")
        cls.attribute_named_key_ids_graph.add_edge("0", "1", edge_prop="edge_value")

        cls.attribute_numeric_type_data = """<?xml version='1.0' encoding='utf-8'?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <key attr.name="weight" attr.type="double" for="node" id="d1" />
  <key attr.name="weight" attr.type="double" for="edge" id="d0" />
  <graph edgedefault="directed">
    <node id="n0">
      <data key="d1">1</data>
    </node>
    <node id="n1">
      <data key="d1">2.0</data>
    </node>
    <edge source="n0" target="n1">
      <data key="d0">1</data>
    </edge>
    <edge source="n1" target="n0">
      <data key="d0">k</data>
    </edge>
    <edge source="n1" target="n1">
      <data key="d0">1.0</data>
    </edge>
  </graph>
</graphml>
"""
        cls.attribute_numeric_type_graph = eg.DiGraph()
        cls.attribute_numeric_type_graph.add_node("n0", weight=1)
        cls.attribute_numeric_type_graph.add_node("n1", weight=2.0)
        cls.attribute_numeric_type_graph.add_edge("n0", "n1", weight=1)
        cls.attribute_numeric_type_graph.add_edge("n1", "n1", weight=1.0)

        cls.simple_undirected_data = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <graph id="G">
    <node id="n0"/>
    <node id="n1"/>
    <node id="n2"/>
    <node id="n10"/>
    <edge id="foo" source="n0" target="n2"/>
    <edge source="n1" target="n2"/>
    <edge source="n2" target="n3"/>
  </graph>
</graphml>"""
        #    <edge source="n8" target="n10" directed="false"/>
        cls.simple_undirected_graph = eg.Graph()
        cls.simple_undirected_graph.add_node("n10")
        cls.simple_undirected_graph.add_edge("n0", "n2", id="foo")
        cls.simple_undirected_graph.add_edges_from([("n1", "n2"), ("n2", "n3")])

        cls.undirected_multigraph_data = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <graph id="G">
    <node id="n0"/>
    <node id="n1"/>
    <node id="n2"/>
    <node id="n10"/>
    <edge id="e0" source="n0" target="n2"/>
    <edge id="e1" source="n1" target="n2"/>
    <edge id="e2" source="n2" target="n1"/>
  </graph>
</graphml>"""
        cls.undirected_multigraph = eg.MultiGraph()
        cls.undirected_multigraph.add_node("n10")
        cls.undirected_multigraph.add_edge("n0", "n2", id="e0")
        cls.undirected_multigraph.add_edge("n1", "n2", id="e1")
        cls.undirected_multigraph.add_edge("n2", "n1", id="e2")

        cls.undirected_multigraph_no_multiedge_data = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <graph id="G">
    <node id="n0"/>
    <node id="n1"/>
    <node id="n2"/>
    <node id="n10"/>
    <edge id="e0" source="n0" target="n2"/>
    <edge id="e1" source="n1" target="n2"/>
    <edge id="e2" source="n2" target="n3"/>
  </graph>
</graphml>"""
        cls.undirected_multigraph_no_multiedge = eg.MultiGraph()
        cls.undirected_multigraph_no_multiedge.add_node("n10")
        cls.undirected_multigraph_no_multiedge.add_edge("n0", "n2", id="e0")
        cls.undirected_multigraph_no_multiedge.add_edge("n1", "n2", id="e1")
        cls.undirected_multigraph_no_multiedge.add_edge("n2", "n3", id="e2")

        cls.multigraph_only_ids_for_multiedges_data = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <graph id="G">
    <node id="n0"/>
    <node id="n1"/>
    <node id="n2"/>
    <node id="n10"/>
    <edge source="n0" target="n2"/>
    <edge id="e1" source="n1" target="n2"/>
    <edge id="e2" source="n2" target="n1"/>
  </graph>
</graphml>"""


class TestReadGraphML(BaseGraphML):
    def test_read_simple_directed_graphml(self):
        G = self.simple_directed_graph
        H = eg.read_graphml(io.BytesIO(self.simple_directed_data.encode()))
        assert sorted(G.nodes) == sorted(H.nodes)
        assert sorted(G.edges) == sorted(H.edges)
        assert H.graph["id"] == "G"

        PG = eg.parse_graphml(self.simple_directed_data)
        assert sorted(G.nodes) == sorted(PG.nodes)
        assert sorted(G.edges) == sorted(PG.edges)
        assert PG.graph == H.graph

    def test_read_simple_undirected_graphml(self):
        G = self.simple_undirected_graph
        H = eg.read_graphml(io.BytesIO(self.simple_undirected_data.encode()))
        assert nodes_equal(G.nodes, H.nodes)
        assert edges_equal(G.edges, H.edges)

        PG = eg.parse_graphml(self.simple_undirected_data)
        assert nodes_equal(G.nodes, PG.nodes)
        assert edges_equal(G.edges, PG.edges)

    @pytest.mark.parametrize("mixed", [False, True])
    def test_read_undirected_multigraph_graphml(self, mixed):
        if mixed:
            xml = self.multigraph_only_ids_for_multiedges_data
        else:
            xml = self.undirected_multigraph_data
        expected = [
            ("n0", "n2", 0 if mixed else "e0", {}),
            ("n1", "n2", "e1", {}),
            ("n1", "n2", "e2", {}),
        ]
        for G in (eg.read_graphml(io.BytesIO(xml.encode())), eg.parse_graphml(xml)):
            assert type(G) is eg.MultiGraph
            assert G.nodes == self.undirected_multigraph.nodes
            assert G.number_of_edges() == 3
            assert [(*sorted((u, v)), k, d) for u, v, k, d in G.edges] == expected

    def test_read_undirected_multigraph_no_multiedge_graphml(self):
        xml = self.undirected_multigraph_no_multiedge_data
        for G in (eg.read_graphml(io.BytesIO(xml.encode())), eg.parse_graphml(xml)):
            assert type(G) is eg.Graph
            assert G.nodes == self.undirected_multigraph_no_multiedge.nodes
            assert G.number_of_edges() == 3
            assert [(*sorted((u, v)), d) for u, v, d in G.edges] == [
                ("n0", "n2", {"id": "e0"}),
                ("n1", "n2", {"id": "e1"}),
                ("n2", "n3", {"id": "e2"}),
            ]

    def test_read_attribute_graphml(self):
        G = self.attribute_graph
        xml = self.attribute_data
        for H in (eg.read_graphml(io.BytesIO(xml.encode())), eg.parse_graphml(xml)):
            assert H.nodes == G.nodes
            assert sorted(H.edges) == sorted(G.edges)
            assert H.graph == dict(G.graph, edge_default={})

    @pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
    def test_node_default_attribute_graphml(self, writer):
        G = self.node_attribute_default_graph
        H = eg.read_graphml(io.BytesIO(self.node_attribute_default_data.encode()))
        assert G.graph["node_default"] == H.graph["node_default"]
        H.graph["edge_default"] = {"weight": 2, "label": ""}
        fh = io.BytesIO()
        writer(H, fh)
        fh.seek(0)
        result = eg.read_graphml(fh)
        assert result.graph == H.graph
        assert result.graph["node_default"]["boolean_attribute"] is False
        assert type(result.graph["node_default"]["double_attribute"]) is float
        assert type(result.graph["edge_default"]["weight"]) is int
        assert result.nodes == H.nodes
        assert result.edges == H.edges

    @pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
    def test_defaults_keep_their_own_types(self, writer):
        G = eg.Graph(node_default={"code": "NA"}, edge_default={"code": 0})
        G.add_node("a", code=1)
        G.add_edge("a", "b", code=1)
        G.add_edge("b", "c", code=2.5)
        fh = io.BytesIO()
        writer(G, fh, infer_numeric_types=True, named_key_ids=True)
        fh.seek(0)
        H = eg.read_graphml(fh)
        assert H.graph == G.graph
        assert type(H.graph["edge_default"]["code"]) is int
        assert H.nodes == G.nodes
        assert H.edges == G.edges
        assert type(H["a"]["b"]["code"]) is float

    @pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
    @pytest.mark.parametrize("infer", [False, True])
    def test_numpy_defaults_with_python_overrides(self, writer, infer):
        np = pytest.importorskip("numpy")
        G = eg.Graph(node_default={"flag": np.bool_(False), "code": np.str_("NA")})
        G.add_node("a", flag=True, code="ok")
        if infer:
            G.add_node("b", flag=np.bool_(True))
        fh = io.BytesIO()
        writer(G, fh, infer_numeric_types=infer)
        fh.seek(0)
        H = eg.read_graphml(fh)
        assert H.nodes == G.nodes
        assert H.nodes["a"]["flag"] is True
        defaults = H.graph["node_default"]
        assert defaults["flag"] is False
        assert defaults["code"] == "NA" and type(defaults["code"]) is str

    @pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
    def test_infer_numeric_types_keeps_booleans(self, writer):
        np = pytest.importorskip("numpy")
        G = eg.Graph()
        G.add_node("a", count=np.bool_(True), weight=np.bool_(False))
        G.add_node("b", count=0, weight=2.5)
        fh = io.BytesIO()
        writer(G, fh, infer_numeric_types=True)
        fh.seek(0)
        H = eg.read_graphml(fh)
        assert H.nodes["a"]["count"] is True
        assert H.nodes["a"]["weight"] is False
        assert type(H.nodes["b"]["count"]) is int
        assert H.nodes["b"] == {"count": 0, "weight": 2.5}

    @pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
    @pytest.mark.parametrize(
        "defaults, error",
        [
            ({"weight": []}, TypeError),
            ({1: 0, "1": 1}, eg.EasyGraphError),
            ({"bad\x01name": 1}, ValueError),
            ({"weight": "a\x01b"}, ValueError),
        ],
    )
    def test_invalid_default_preserves_destination(self, writer, defaults, error):
        if isinstance(defaults.get("weight"), str):
            np = pytest.importorskip("numpy")
            defaults = {"weight": np.str_(defaults["weight"])}
        G = eg.Graph()
        G.add_edge("a", "b", weight=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.graphml.gz"
            writer(G, path)
            original = path.read_bytes()
            G.graph["edge_default"] = defaults
            with pytest.raises(error):
                writer(G, path)
            assert path.read_bytes() == original
            assert eg.read_graphml(path).edges == G.edges

    @pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
    @pytest.mark.parametrize(
        "attrs, error",
        [({"code": "a\x01b"}, ValueError), ({1: 10, "1": 20}, eg.EasyGraphError)],
    )
    def test_invalid_data_preserves_destination(self, writer, attrs, error):
        graph = eg.Graph(node_default={"code": "ok"})
        graph.add_nodes_from([("a", attrs)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.graphml.gz"
            path.write_bytes(b"original")
            with pytest.raises(error):
                writer(graph, path, infer_numeric_types=True)
            assert path.read_bytes() == b"original"

    @pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
    def test_defaults_match_serialized_attribute_names(self, writer):
        graph = eg.Graph(node_default={1.0: 7, "1": 9})
        graph.add_nodes_from([("a", {1: 2})])
        buf = io.BytesIO()
        writer(graph, buf, infer_numeric_types=True)
        buf.seek(0)
        assert eg.read_graphml(buf).graph["node_default"] == {"1.0": 7, "1": 9}

    def test_writer_ignores_failed_graph(self):
        first = eg.Graph()
        first.add_node("a", code=1)
        writer = eg.GraphMLWriter(first)
        bad = eg.Graph(node_default={"code": 0})
        bad.add_node("b", code=2, invalid=[])
        with pytest.raises((TypeError, eg.EasyGraphError)):
            writer.add_graph_element(bad)
        writer.add_graph_element(first)
        graphs = list(eg.GraphMLReader()(string=str(writer)))
        assert len(graphs) == 2
        assert all(not g.graph["node_default"] for g in graphs)

    @pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
    def test_node_attributes_named_like_parameters(self, writer):
        G = eg.Graph()
        G.add_nodes_from(
            [
                ("a", {"node_attr": "", "score": 7}),
                ("b", {"self": "", "node_for_adding": "b"}),
            ]
        )
        fh = io.BytesIO()
        writer(G, fh)
        fh.seek(0)
        assert eg.read_graphml(fh).nodes == G.nodes

    @pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
    def test_empty_strings_override_defaults(self, writer):
        G = eg.Graph(node_default={"code": "x"}, edge_default={"code": False})
        G.add_node("a", code="")
        G.add_edge("a", "b", code="")
        G.add_edge("b", "c")
        fh = io.BytesIO()
        writer(G, fh)
        fh.seek(0)
        H = eg.read_graphml(fh)
        assert H.nodes == G.nodes
        assert H.edges == G.edges
        assert H.graph["node_default"] == {"code": "x"}
        assert H.graph["edge_default"]["code"] is False

    def test_directed_edge_in_undirected(self):
        s = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <graph id="G">
    <node id="n0"/>
    <node id="n1"/>
    <node id="n2"/>
    <edge source="n0" target="n1"/>
    <edge source="n1" target="n2" directed='true'/>
  </graph>
</graphml>"""
        fh = io.BytesIO(s.encode("UTF-8"))
        pytest.raises(eg.EasyGraphError, eg.read_graphml, fh)
        pytest.raises(eg.EasyGraphError, eg.parse_graphml, s)

    def test_undirected_edge_in_directed(self):
        s = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <graph id="G" edgedefault='directed'>
    <node id="n0"/>
    <node id="n1"/>
    <node id="n2"/>
    <edge source="n0" target="n1"/>
    <edge source="n1" target="n2" directed='false'/>
  </graph>
</graphml>"""
        fh = io.BytesIO(s.encode("UTF-8"))
        pytest.raises(eg.EasyGraphError, eg.read_graphml, fh)
        pytest.raises(eg.EasyGraphError, eg.parse_graphml, s)

    def test_key_raise(self):
        s = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <key id="d0" for="node" attr.name="color" attr.type="string">
    <default>yellow</default>
  </key>
  <key id="d1" for="edge" attr.name="weight" attr.type="double"/>
  <graph id="G" edgedefault="directed">
    <node id="n0">
      <data key="d0">green</data>
    </node>
    <node id="n1"/>
    <node id="n2">
      <data key="d0">blue</data>
    </node>
    <edge id="e0" source="n0" target="n2">
      <data key="d2">1.0</data>
    </edge>
  </graph>
</graphml>
"""
        fh = io.BytesIO(s.encode("UTF-8"))
        pytest.raises(eg.EasyGraphError, eg.read_graphml, fh)
        pytest.raises(eg.EasyGraphError, eg.parse_graphml, s)

    def test_hyperedge_raise(self):
        s = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <key id="d0" for="node" attr.name="color" attr.type="string">
    <default>yellow</default>
  </key>
  <key id="d1" for="edge" attr.name="weight" attr.type="double"/>
  <graph id="G" edgedefault="directed">
    <node id="n0">
      <data key="d0">green</data>
    </node>
    <node id="n1"/>
    <node id="n2">
      <data key="d0">blue</data>
    </node>
    <hyperedge id="e0" source="n0" target="n2">
       <endpoint node="n0"/>
       <endpoint node="n1"/>
       <endpoint node="n2"/>
    </hyperedge>
  </graph>
</graphml>
"""
        fh = io.BytesIO(s.encode("UTF-8"))
        pytest.raises(eg.EasyGraphError, eg.read_graphml, fh)
        pytest.raises(eg.EasyGraphError, eg.parse_graphml, s)

    def test_multigraph_keys(self):
        # Test that reading multigraphs uses edge id attributes as keys
        s = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <graph id="G" edgedefault="directed">
    <node id="n0"/>
    <node id="n1"/>
    <edge id="e0" source="n0" target="n1"/>
    <edge id="e1" source="n0" target="n1"/>
  </graph>
</graphml>
"""
        fh = io.BytesIO(s.encode("UTF-8"))
        for G in (eg.read_graphml(fh), eg.parse_graphml(s)):
            assert type(G) is eg.MultiDiGraph
            assert G.number_of_edges() == 2
            assert G.edges == [("n0", "n1", "e0", {}), ("n0", "n1", "e1", {})]

    @pytest.mark.parametrize("direction", ["directed", "undirected"])
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("force", [False, True])
    def test_parallel_key_collisions(self, direction, reverse, force):
        u, v = ("b", "a") if direction == "undirected" else ("a", "b")
        edges = [
            '<edge source="a" target="b"><data key="w">2</data></edge>',
            f'<edge source="{u}" target="{v}" id="0"><data key="w">3</data></edge>',
            '<edge source="a" target="b" id="01"><data key="w">5</data></edge>',
            f'<edge source="{u}" target="{v}" id="1"><data key="w">7</data></edge>',
        ]
        expected = [(2, 2), (0, 3), ("01", 5), ("1", 7)]
        if reverse:
            edges.reverse()
            expected = [("1", 7), ("01", 5), (0, 3), (3, 2)]
        xml = f"""<graphml>
          <key id="w" for="edge" attr.name="weight" attr.type="int"/>
          <graph edgedefault="{direction}">
            <node id="a"/><node id="b"/><node id="iso"/>
            {''.join(edges)}
          </graph>
        </graphml>"""
        for G in (
            eg.read_graphml(io.BytesIO(xml.encode()), force_multigraph=force),
            eg.parse_graphml(xml, force_multigraph=force),
        ):
            assert type(G) is (
                eg.MultiDiGraph if direction == "directed" else eg.MultiGraph
            )
            assert list(G) == ["a", "b", "iso"]
            assert G.edges == [("a", "b", k, {"weight": w}) for k, w in expected]
            H = eg.parse_graphml("\n".join(eg.generate_graphml(G)))
            assert H.edges == G.edges

    def test_parallel_data_keys(self):
        xml = """<graphml>
          <key id="k" for="edge" attr.name="key" attr.type="int"/>
          <graph edgedefault="directed">
            <edge source="a" target="b"/>
            <edge source="a" target="b"><data key="k">0</data></edge>
            <edge source="b" target="a"/>
          </graph>
        </graphml>"""
        assert eg.parse_graphml(xml).edges == [
            ("a", "b", 1, {}),
            ("a", "b", 0, {"key": 0}),
            ("b", "a", 0, {}),
        ]
        edge = '<edge source="a" target="b" id="same"/>'
        with pytest.raises(eg.EasyGraphError, match="Duplicate edge key"):
            eg.parse_graphml(f"<graphml><graph>{edge}{edge}</graph></graphml>")

    def test_graph_ids_are_local(self):
        xml = """<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
          <graph id="multi"><edge source="a" target="b" id="0"/>
            <edge source="a" target="b" id="1"/></graph>
          <graph id="single"><edge source="a" target="b" id="01"/></graph>
          <graph id="plain"><edge source="a" target="b"/></graph>
        </graphml>"""
        reader = eg.GraphMLReader()
        multi, single, plain = reader(string=xml)
        ids = [G.graph["id"] for G in (multi, single, plain)]
        assert ids == ["multi", "single", "plain"]
        assert multi.edges == [("a", "b", 0, {}), ("a", "b", 1, {})]
        assert single.edges == [("a", "b", {"id": "01"})]
        assert plain.edges == [("a", "b", {})]

    def test_reader_callbacks_see_inserted_edges(self):
        class Reader(eg.GraphMLReader):
            count = 0

            def add_edge(self, G, edge, keys):
                super().add_edge(G, edge, keys)
                self.count += 1
                u, v = edge.get("source"), edge.get("target")
                assert G[u][v] is not None

        reader = Reader()
        xml = """<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
          <graph edgedefault="undirected">
            <node id="group" yfiles.foldertype="group">
              <graph edgedefault="undirected"><edge source="a" target="b"/></graph>
            </node>
            <edge source="b" target="a" id="0"/>
          </graph>
          <graph edgedefault="directed"><edge source="a" target="b" id="1"/></graph>
        </graphml>"""
        first = reader(string=xml)
        second = reader(string=xml)
        assert next(first).edges == [("a", "b", 1, {}), ("a", "b", 0, {})]
        assert reader.count == 2
        assert next(second).is_multigraph()
        assert next(first).edges == [("a", "b", {"id": "1"})]
        assert not next(second).is_multigraph()
        assert reader.count == 6

    def test_preserve_multi_edge_data(self):
        """
        Test that data and keys of edges are preserved on consequent
        write and reads
        """
        G = eg.MultiGraph()
        G.add_node(1)
        G.add_node(2)
        G.add_edges_from(
            [
                # edges with no data, no keys:
                (1, 2),
                # edges with only data:
                (1, 2, dict(key="data_key1")),
                (1, 2, dict(id="data_id2")),
                (1, 2, dict(key="data_key3", id="data_id3")),
                # edges with both data and keys:
                (1, 2, 103, dict(key="data_key4")),
                (1, 2, 104, dict(id="data_id5")),
                (1, 2, 105, dict(key="data_key6", id="data_id7")),
            ]
        )
        fh = io.BytesIO()
        eg.write_graphml(G, fh)
        fh.seek(0)
        H = eg.read_graphml(fh, node_type=int)
        assert edges_equal(G.edges, H.edges)
        assert G._adj == H._adj

        Gadj = {
            str(node): {
                str(nbr): {str(ekey): dd for ekey, dd in key_dict.items()}
                for nbr, key_dict in nbr_dict.items()
            }
            for node, nbr_dict in G._adj.items()
        }
        fh.seek(0)
        HH = eg.read_graphml(fh, node_type=str, edge_key_type=str)
        assert Gadj == HH._adj

        fh.seek(0)
        string_fh = fh.read()
        HH = eg.parse_graphml(string_fh, node_type=str, edge_key_type=str)
        assert Gadj == HH._adj

    def test_yfiles_extension(self):
        data = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xmlns:y="http://www.yworks.com/xml/graphml"
         xmlns:yed="http://www.yworks.com/xml/yed/3"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <!--Created by yFiles for Java 2.7-->
  <key for="graphml" id="d0" yfiles.type="resources"/>
  <key attr.name="url" attr.type="string" for="node" id="d1"/>
  <key attr.name="description" attr.type="string" for="node" id="d2"/>
  <key for="node" id="d3" yfiles.type="nodegraphics"/>
  <key attr.name="Description" attr.type="string" for="graph" id="d4">
    <default/>
  </key>
  <key attr.name="url" attr.type="string" for="edge" id="d5"/>
  <key attr.name="description" attr.type="string" for="edge" id="d6"/>
  <key for="edge" id="d7" yfiles.type="edgegraphics"/>
  <graph edgedefault="directed" id="G">
    <node id="n0">
      <data key="d3">
        <y:ShapeNode>
          <y:Geometry height="30.0" width="30.0" x="125.0" y="100.0"/>
          <y:Fill color="#FFCC00" transparent="false"/>
          <y:BorderStyle color="#000000" type="line" width="1.0"/>
          <y:NodeLabel alignment="center" autoSizePolicy="content"
           borderDistance="0.0" fontFamily="Dialog" fontSize="13"
           fontStyle="plain" hasBackgroundColor="false" hasLineColor="false"
           height="19.1328125" modelName="internal" modelPosition="c"
           textColor="#000000" visible="true" width="12.27099609375"
           x="8.864501953125" y="5.43359375">1</y:NodeLabel>
          <y:Shape type="rectangle"/>
        </y:ShapeNode>
      </data>
    </node>
    <node id="n1">
      <data key="d3">
        <y:ShapeNode>
          <y:Geometry height="30.0" width="30.0" x="183.0" y="205.0"/>
          <y:Fill color="#FFCC00" transparent="false"/>
          <y:BorderStyle color="#000000" type="line" width="1.0"/>
          <y:NodeLabel alignment="center" autoSizePolicy="content"
          borderDistance="0.0" fontFamily="Dialog" fontSize="13"
          fontStyle="plain" hasBackgroundColor="false" hasLineColor="false"
          height="19.1328125" modelName="internal" modelPosition="c"
          textColor="#000000" visible="true" width="12.27099609375"
          x="8.864501953125" y="5.43359375">2</y:NodeLabel>
          <y:Shape type="rectangle"/>
        </y:ShapeNode>
      </data>
    </node>
    <node id="n2">
      <data key="d6" xml:space="preserve"><![CDATA[description
line1
line2]]></data>
      <data key="d3">
        <y:GenericNode configuration="com.yworks.flowchart.terminator">
          <y:Geometry height="40.0" width="80.0" x="950.0" y="286.0"/>
          <y:Fill color="#E8EEF7" color2="#B7C9E3" transparent="false"/>
          <y:BorderStyle color="#000000" type="line" width="1.0"/>
          <y:NodeLabel alignment="center" autoSizePolicy="content"
          fontFamily="Dialog" fontSize="12" fontStyle="plain"
          hasBackgroundColor="false" hasLineColor="false" height="17.96875"
          horizontalTextPosition="center" iconTextGap="4" modelName="custom"
          textColor="#000000" verticalTextPosition="bottom" visible="true"
          width="67.984375" x="6.0078125" xml:space="preserve"
          y="11.015625">3<y:LabelModel>
          <y:SmartNodeLabelModel distance="4.0"/></y:LabelModel>
          <y:ModelParameter><y:SmartNodeLabelModelParameter labelRatioX="0.0"
          labelRatioY="0.0" nodeRatioX="0.0" nodeRatioY="0.0" offsetX="0.0"
          offsetY="0.0" upX="0.0" upY="-1.0"/></y:ModelParameter></y:NodeLabel>
        </y:GenericNode>
      </data>
    </node>
    <node id="n3"><data key="d3"/></node>
    <edge id="e0" source="n0" target="n1">
      <data key="d7">
        <y:PolyLineEdge>
          <y:Path sx="0.0" sy="0.0" tx="0.0" ty="0.0"/>
          <y:LineStyle color="#000000" type="line" width="1.0"/>
          <y:Arrows source="none" target="standard"/>
          <y:BendStyle smoothed="false"/>
        </y:PolyLineEdge>
      </data>
    </edge>
  </graph>
  <data key="d0">
    <y:Resources/>
  </data>
</graphml>
"""
        fh = io.BytesIO(data.encode("UTF-8"))
        G = eg.read_graphml(fh, force_multigraph=True)
        # assert list(G.edges) == [("n0", "n1")]
        assert G.has_edge("n0", "n1", key="e0")
        assert G.nodes["n0"]["label"] == "1"
        assert G.nodes["n1"]["label"] == "2"
        assert G.nodes["n2"]["label"] == "3"
        assert G.nodes["n0"]["shape_type"] == "rectangle"
        assert G.nodes["n1"]["shape_type"] == "rectangle"
        assert G.nodes["n2"]["shape_type"] == "com.yworks.flowchart.terminator"
        assert G.nodes["n2"]["description"] == "description\nline1\nline2"
        assert G.nodes["n3"] == {}
        fh.seek(0)
        G = eg.read_graphml(fh)
        # assert list(G.edges) == [("n0", "n1")]
        assert G["n0"]["n1"]["id"] == "e0"
        assert G.nodes["n0"]["label"] == "1"
        assert G.nodes["n1"]["label"] == "2"
        assert G.nodes["n2"]["label"] == "3"
        assert G.nodes["n0"]["shape_type"] == "rectangle"
        assert G.nodes["n1"]["shape_type"] == "rectangle"
        assert G.nodes["n2"]["shape_type"] == "com.yworks.flowchart.terminator"
        assert G.nodes["n2"]["description"] == "description\nline1\nline2"

        H = eg.parse_graphml(data, force_multigraph=True)
        # assert list(H.edges) == [("n0", "n1")]
        assert H.has_edge("n0", "n1", key="e0")
        assert H.nodes["n0"]["label"] == "1"
        assert H.nodes["n1"]["label"] == "2"
        assert H.nodes["n2"]["label"] == "3"

        H = eg.parse_graphml(data)
        # assert list(H.edges) == [("n0", "n1")]
        assert H["n0"]["n1"]["id"] == "e0"
        assert H.nodes["n0"]["label"] == "1"
        assert H.nodes["n1"]["label"] == "2"
        assert H.nodes["n2"]["label"] == "3"

    def test_bool(self):
        s = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <key id="d0" for="node" attr.name="test" attr.type="boolean">
    <default>false</default>
  </key>
  <graph id="G" edgedefault="directed">
    <node id="n0">
      <data key="d0">true</data>
    </node>
    <node id="n1"/>
    <node id="n2">
      <data key="d0">false</data>
    </node>
    <node id="n3">
      <data key="d0">FaLsE</data>
    </node>
    <node id="n4">
      <data key="d0">True</data>
    </node>
    <node id="n5">
      <data key="d0">0</data>
    </node>
    <node id="n6">
      <data key="d0">1</data>
    </node>
  </graph>
</graphml>
"""
        fh = io.BytesIO(s.encode("UTF-8"))
        G = eg.read_graphml(fh)
        H = eg.parse_graphml(s)
        for graph in [G, H]:
            assert graph.nodes["n0"]["test"]
            assert not graph.nodes["n2"]["test"]
            assert not graph.nodes["n3"]["test"]
            assert graph.nodes["n4"]["test"]
            assert not graph.nodes["n5"]["test"]
            assert graph.nodes["n6"]["test"]

    def test_graphml_header_line(self):
        good = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <key id="d0" for="node" attr.name="test" attr.type="boolean">
    <default>false</default>
  </key>
  <graph id="G">
    <node id="n0">
      <data key="d0">true</data>
    </node>
  </graph>
</graphml>
"""
        bad = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<graphml>
  <key id="d0" for="node" attr.name="test" attr.type="boolean">
    <default>false</default>
  </key>
  <graph id="G">
    <node id="n0">
      <data key="d0">true</data>
    </node>
  </graph>
</graphml>
"""
        ugly = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<graphml xmlns="https://ghghgh">
  <key id="d0" for="node" attr.name="test" attr.type="boolean">
    <default>false</default>
  </key>
  <graph id="G">
    <node id="n0">
      <data key="d0">true</data>
    </node>
  </graph>
</graphml>
"""
        for s in (good, bad):
            fh = io.BytesIO(s.encode("UTF-8"))
            G = eg.read_graphml(fh)
            H = eg.parse_graphml(s)
            for graph in [G, H]:
                assert graph.nodes["n0"]["test"]

        fh = io.BytesIO(ugly.encode("UTF-8"))
        pytest.raises(eg.EasyGraphError, eg.read_graphml, fh)
        pytest.raises(eg.EasyGraphError, eg.parse_graphml, ugly)

    def test_read_attributes_with_groups(self):
        data = """\
<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns" xmlns:java="http://www.yworks.com/xml/yfiles-common/1.0/java" xmlns:sys="http://www.yworks.com/xml/yfiles-common/markup/primitives/2.0" xmlns:x="http://www.yworks.com/xml/yfiles-common/markup/2.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:y="http://www.yworks.com/xml/graphml" xmlns:yed="http://www.yworks.com/xml/yed/3" xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns http://www.yworks.com/xml/schema/graphml/1.1/ygraphml.xsd">
  <!--Created by yEd 3.17-->
  <key attr.name="Description" attr.type="string" for="graph" id="d0"/>
  <key for="port" id="d1" yfiles.type="portgraphics"/>
  <key for="port" id="d2" yfiles.type="portgeometry"/>
  <key for="port" id="d3" yfiles.type="portuserdata"/>
  <key attr.name="CustomProperty" attr.type="string" for="node" id="d4">
    <default/>
  </key>
  <key attr.name="url" attr.type="string" for="node" id="d5"/>
  <key attr.name="description" attr.type="string" for="node" id="d6"/>
  <key for="node" id="d7" yfiles.type="nodegraphics"/>
  <key for="graphml" id="d8" yfiles.type="resources"/>
  <key attr.name="url" attr.type="string" for="edge" id="d9"/>
  <key attr.name="description" attr.type="string" for="edge" id="d10"/>
  <key for="edge" id="d11" yfiles.type="edgegraphics"/>
  <graph edgedefault="directed" id="G">
    <data key="d0"/>
    <node id="n0">
      <data key="d4"><![CDATA[CustomPropertyValue]]></data>
      <data key="d6"/>
      <data key="d7">
        <y:ShapeNode>
          <y:Geometry height="30.0" width="30.0" x="125.0" y="-255.4611111111111"/>
          <y:Fill color="#FFCC00" transparent="false"/>
          <y:BorderStyle color="#000000" raised="false" type="line" width="1.0"/>
          <y:NodeLabel alignment="center" autoSizePolicy="content" fontFamily="Dialog" fontSize="12" fontStyle="plain" hasBackgroundColor="false" hasLineColor="false" height="17.96875" horizontalTextPosition="center" iconTextGap="4" modelName="custom" textColor="#000000" verticalTextPosition="bottom" visible="true" width="11.634765625" x="9.1826171875" y="6.015625">2<y:LabelModel>
              <y:SmartNodeLabelModel distance="4.0"/>
            </y:LabelModel>
            <y:ModelParameter>
              <y:SmartNodeLabelModelParameter labelRatioX="0.0" labelRatioY="0.0" nodeRatioX="0.0" nodeRatioY="0.0" offsetX="0.0" offsetY="0.0" upX="0.0" upY="-1.0"/>
            </y:ModelParameter>
          </y:NodeLabel>
          <y:Shape type="rectangle"/>
        </y:ShapeNode>
      </data>
    </node>
    <node id="n1" yfiles.foldertype="group">
      <data key="d4"><![CDATA[CustomPropertyValue]]></data>
      <data key="d5"/>
      <data key="d6"/>
      <data key="d7">
        <y:ProxyAutoBoundsNode>
          <y:Realizers active="0">
            <y:GroupNode>
              <y:Geometry height="250.38333333333333" width="140.0" x="-30.0" y="-330.3833333333333"/>
              <y:Fill color="#F5F5F5" transparent="false"/>
              <y:BorderStyle color="#000000" type="dashed" width="1.0"/>
              <y:NodeLabel alignment="right" autoSizePolicy="node_width" backgroundColor="#EBEBEB" borderDistance="0.0" fontFamily="Dialog" fontSize="15" fontStyle="plain" hasLineColor="false" height="21.4609375" horizontalTextPosition="center" iconTextGap="4" modelName="internal" modelPosition="t" textColor="#000000" verticalTextPosition="bottom" visible="true" width="140.0" x="0.0" y="0.0">Group 3</y:NodeLabel>
              <y:Shape type="roundrectangle"/>
              <y:State closed="false" closedHeight="50.0" closedWidth="50.0" innerGraphDisplayEnabled="false"/>
              <y:Insets bottom="15" bottomF="15.0" left="15" leftF="15.0" right="15" rightF="15.0" top="15" topF="15.0"/>
              <y:BorderInsets bottom="1" bottomF="1.0" left="0" leftF="0.0" right="0" rightF="0.0" top="1" topF="1.0001736111111086"/>
            </y:GroupNode>
            <y:GroupNode>
              <y:Geometry height="50.0" width="50.0" x="0.0" y="60.0"/>
              <y:Fill color="#F5F5F5" transparent="false"/>
              <y:BorderStyle color="#000000" type="dashed" width="1.0"/>
              <y:NodeLabel alignment="right" autoSizePolicy="node_width" backgroundColor="#EBEBEB" borderDistance="0.0" fontFamily="Dialog" fontSize="15" fontStyle="plain" hasLineColor="false" height="21.4609375" horizontalTextPosition="center" iconTextGap="4" modelName="internal" modelPosition="t" textColor="#000000" verticalTextPosition="bottom" visible="true" width="65.201171875" x="-7.6005859375" y="0.0">Folder 3</y:NodeLabel>
              <y:Shape type="roundrectangle"/>
              <y:State closed="true" closedHeight="50.0" closedWidth="50.0" innerGraphDisplayEnabled="false"/>
              <y:Insets bottom="5" bottomF="5.0" left="5" leftF="5.0" right="5" rightF="5.0" top="5" topF="5.0"/>
              <y:BorderInsets bottom="0" bottomF="0.0" left="0" leftF="0.0" right="0" rightF="0.0" top="0" topF="0.0"/>
            </y:GroupNode>
          </y:Realizers>
        </y:ProxyAutoBoundsNode>
      </data>
      <graph edgedefault="directed" id="n1:">
        <node id="n1::n0" yfiles.foldertype="group">
          <data key="d4"><![CDATA[CustomPropertyValue]]></data>
          <data key="d5"/>
          <data key="d6"/>
          <data key="d7">
            <y:ProxyAutoBoundsNode>
              <y:Realizers active="0">
                <y:GroupNode>
                  <y:Geometry height="83.46111111111111" width="110.0" x="-15.0" y="-292.9222222222222"/>
                  <y:Fill color="#F5F5F5" transparent="false"/>
                  <y:BorderStyle color="#000000" type="dashed" width="1.0"/>
                  <y:NodeLabel alignment="right" autoSizePolicy="node_width" backgroundColor="#EBEBEB" borderDistance="0.0" fontFamily="Dialog" fontSize="15" fontStyle="plain" hasLineColor="false" height="21.4609375" horizontalTextPosition="center" iconTextGap="4" modelName="internal" modelPosition="t" textColor="#000000" verticalTextPosition="bottom" visible="true" width="110.0" x="0.0" y="0.0">Group 1</y:NodeLabel>
                  <y:Shape type="roundrectangle"/>
                  <y:State closed="false" closedHeight="50.0" closedWidth="50.0" innerGraphDisplayEnabled="false"/>
                  <y:Insets bottom="15" bottomF="15.0" left="15" leftF="15.0" right="15" rightF="15.0" top="15" topF="15.0"/>
                  <y:BorderInsets bottom="1" bottomF="1.0" left="0" leftF="0.0" right="0" rightF="0.0" top="1" topF="1.0001736111111086"/>
                </y:GroupNode>
                <y:GroupNode>
                  <y:Geometry height="50.0" width="50.0" x="0.0" y="60.0"/>
                  <y:Fill color="#F5F5F5" transparent="false"/>
                  <y:BorderStyle color="#000000" type="dashed" width="1.0"/>
                  <y:NodeLabel alignment="right" autoSizePolicy="node_width" backgroundColor="#EBEBEB" borderDistance="0.0" fontFamily="Dialog" fontSize="15" fontStyle="plain" hasLineColor="false" height="21.4609375" horizontalTextPosition="center" iconTextGap="4" modelName="internal" modelPosition="t" textColor="#000000" verticalTextPosition="bottom" visible="true" width="65.201171875" x="-7.6005859375" y="0.0">Folder 1</y:NodeLabel>
                  <y:Shape type="roundrectangle"/>
                  <y:State closed="true" closedHeight="50.0" closedWidth="50.0" innerGraphDisplayEnabled="false"/>
                  <y:Insets bottom="5" bottomF="5.0" left="5" leftF="5.0" right="5" rightF="5.0" top="5" topF="5.0"/>
                  <y:BorderInsets bottom="0" bottomF="0.0" left="0" leftF="0.0" right="0" rightF="0.0" top="0" topF="0.0"/>
                </y:GroupNode>
              </y:Realizers>
            </y:ProxyAutoBoundsNode>
          </data>
          <graph edgedefault="directed" id="n1::n0:">
            <node id="n1::n0::n0">
              <data key="d4"><![CDATA[CustomPropertyValue]]></data>
              <data key="d6"/>
              <data key="d7">
                <y:ShapeNode>
                  <y:Geometry height="30.0" width="30.0" x="50.0" y="-255.4611111111111"/>
                  <y:Fill color="#FFCC00" transparent="false"/>
                  <y:BorderStyle color="#000000" raised="false" type="line" width="1.0"/>
                  <y:NodeLabel alignment="center" autoSizePolicy="content" fontFamily="Dialog" fontSize="12" fontStyle="plain" hasBackgroundColor="false" hasLineColor="false" height="17.96875" horizontalTextPosition="center" iconTextGap="4" modelName="custom" textColor="#000000" verticalTextPosition="bottom" visible="true" width="11.634765625" x="9.1826171875" y="6.015625">1<y:LabelModel>
                      <y:SmartNodeLabelModel distance="4.0"/>
                    </y:LabelModel>
                    <y:ModelParameter>
                      <y:SmartNodeLabelModelParameter labelRatioX="0.0" labelRatioY="0.0" nodeRatioX="0.0" nodeRatioY="0.0" offsetX="0.0" offsetY="0.0" upX="0.0" upY="-1.0"/>
                    </y:ModelParameter>
                  </y:NodeLabel>
                  <y:Shape type="rectangle"/>
                </y:ShapeNode>
              </data>
            </node>
            <node id="n1::n0::n1">
              <data key="d4"><![CDATA[CustomPropertyValue]]></data>
              <data key="d6"/>
              <data key="d7">
                <y:ShapeNode>
                  <y:Geometry height="30.0" width="30.0" x="0.0" y="-255.4611111111111"/>
                  <y:Fill color="#FFCC00" transparent="false"/>
                  <y:BorderStyle color="#000000" raised="false" type="line" width="1.0"/>
                  <y:NodeLabel alignment="center" autoSizePolicy="content" fontFamily="Dialog" fontSize="12" fontStyle="plain" hasBackgroundColor="false" hasLineColor="false" height="17.96875" horizontalTextPosition="center" iconTextGap="4" modelName="custom" textColor="#000000" verticalTextPosition="bottom" visible="true" width="11.634765625" x="9.1826171875" y="6.015625">3<y:LabelModel>
                      <y:SmartNodeLabelModel distance="4.0"/>
                    </y:LabelModel>
                    <y:ModelParameter>
                      <y:SmartNodeLabelModelParameter labelRatioX="0.0" labelRatioY="0.0" nodeRatioX="0.0" nodeRatioY="0.0" offsetX="0.0" offsetY="0.0" upX="0.0" upY="-1.0"/>
                    </y:ModelParameter>
                  </y:NodeLabel>
                  <y:Shape type="rectangle"/>
                </y:ShapeNode>
              </data>
            </node>
          </graph>
        </node>
        <node id="n1::n1" yfiles.foldertype="group">
          <data key="d4"><![CDATA[CustomPropertyValue]]></data>
          <data key="d5"/>
          <data key="d6"/>
          <data key="d7">
            <y:ProxyAutoBoundsNode>
              <y:Realizers active="0">
                <y:GroupNode>
                  <y:Geometry height="83.46111111111111" width="110.0" x="-15.0" y="-179.4611111111111"/>
                  <y:Fill color="#F5F5F5" transparent="false"/>
                  <y:BorderStyle color="#000000" type="dashed" width="1.0"/>
                  <y:NodeLabel alignment="right" autoSizePolicy="node_width" backgroundColor="#EBEBEB" borderDistance="0.0" fontFamily="Dialog" fontSize="15" fontStyle="plain" hasLineColor="false" height="21.4609375" horizontalTextPosition="center" iconTextGap="4" modelName="internal" modelPosition="t" textColor="#000000" verticalTextPosition="bottom" visible="true" width="110.0" x="0.0" y="0.0">Group 2</y:NodeLabel>
                  <y:Shape type="roundrectangle"/>
                  <y:State closed="false" closedHeight="50.0" closedWidth="50.0" innerGraphDisplayEnabled="false"/>
                  <y:Insets bottom="15" bottomF="15.0" left="15" leftF="15.0" right="15" rightF="15.0" top="15" topF="15.0"/>
                  <y:BorderInsets bottom="1" bottomF="1.0" left="0" leftF="0.0" right="0" rightF="0.0" top="1" topF="1.0001736111111086"/>
                </y:GroupNode>
                <y:GroupNode>
                  <y:Geometry height="50.0" width="50.0" x="0.0" y="60.0"/>
                  <y:Fill color="#F5F5F5" transparent="false"/>
                  <y:BorderStyle color="#000000" type="dashed" width="1.0"/>
                  <y:NodeLabel alignment="right" autoSizePolicy="node_width" backgroundColor="#EBEBEB" borderDistance="0.0" fontFamily="Dialog" fontSize="15" fontStyle="plain" hasLineColor="false" height="21.4609375" horizontalTextPosition="center" iconTextGap="4" modelName="internal" modelPosition="t" textColor="#000000" verticalTextPosition="bottom" visible="true" width="65.201171875" x="-7.6005859375" y="0.0">Folder 2</y:NodeLabel>
                  <y:Shape type="roundrectangle"/>
                  <y:State closed="true" closedHeight="50.0" closedWidth="50.0" innerGraphDisplayEnabled="false"/>
                  <y:Insets bottom="5" bottomF="5.0" left="5" leftF="5.0" right="5" rightF="5.0" top="5" topF="5.0"/>
                  <y:BorderInsets bottom="0" bottomF="0.0" left="0" leftF="0.0" right="0" rightF="0.0" top="0" topF="0.0"/>
                </y:GroupNode>
              </y:Realizers>
            </y:ProxyAutoBoundsNode>
          </data>
          <graph edgedefault="directed" id="n1::n1:">
            <node id="n1::n1::n0">
              <data key="d4"><![CDATA[CustomPropertyValue]]></data>
              <data key="d6"/>
              <data key="d7">
                <y:ShapeNode>
                  <y:Geometry height="30.0" width="30.0" x="0.0" y="-142.0"/>
                  <y:Fill color="#FFCC00" transparent="false"/>
                  <y:BorderStyle color="#000000" raised="false" type="line" width="1.0"/>
                  <y:NodeLabel alignment="center" autoSizePolicy="content" fontFamily="Dialog" fontSize="12" fontStyle="plain" hasBackgroundColor="false" hasLineColor="false" height="17.96875" horizontalTextPosition="center" iconTextGap="4" modelName="custom" textColor="#000000" verticalTextPosition="bottom" visible="true" width="11.634765625" x="9.1826171875" y="6.015625">5<y:LabelModel>
                      <y:SmartNodeLabelModel distance="4.0"/>
                    </y:LabelModel>
                    <y:ModelParameter>
                      <y:SmartNodeLabelModelParameter labelRatioX="0.0" labelRatioY="0.0" nodeRatioX="0.0" nodeRatioY="0.0" offsetX="0.0" offsetY="0.0" upX="0.0" upY="-1.0"/>
                    </y:ModelParameter>
                  </y:NodeLabel>
                  <y:Shape type="rectangle"/>
                </y:ShapeNode>
              </data>
            </node>
            <node id="n1::n1::n1">
              <data key="d4"><![CDATA[CustomPropertyValue]]></data>
              <data key="d6"/>
              <data key="d7">
                <y:ShapeNode>
                  <y:Geometry height="30.0" width="30.0" x="50.0" y="-142.0"/>
                  <y:Fill color="#FFCC00" transparent="false"/>
                  <y:BorderStyle color="#000000" raised="false" type="line" width="1.0"/>
                  <y:NodeLabel alignment="center" autoSizePolicy="content" fontFamily="Dialog" fontSize="12" fontStyle="plain" hasBackgroundColor="false" hasLineColor="false" height="17.96875" horizontalTextPosition="center" iconTextGap="4" modelName="custom" textColor="#000000" verticalTextPosition="bottom" visible="true" width="11.634765625" x="9.1826171875" y="6.015625">6<y:LabelModel>
                      <y:SmartNodeLabelModel distance="4.0"/>
                    </y:LabelModel>
                    <y:ModelParameter>
                      <y:SmartNodeLabelModelParameter labelRatioX="0.0" labelRatioY="0.0" nodeRatioX="0.0" nodeRatioY="0.0" offsetX="0.0" offsetY="0.0" upX="0.0" upY="-1.0"/>
                    </y:ModelParameter>
                  </y:NodeLabel>
                  <y:Shape type="rectangle"/>
                </y:ShapeNode>
              </data>
            </node>
          </graph>
        </node>
      </graph>
    </node>
    <node id="n2">
      <data key="d4"><![CDATA[CustomPropertyValue]]></data>
      <data key="d6"/>
      <data key="d7">
        <y:ShapeNode>
          <y:Geometry height="30.0" width="30.0" x="125.0" y="-142.0"/>
          <y:Fill color="#FFCC00" transparent="false"/>
          <y:BorderStyle color="#000000" raised="false" type="line" width="1.0"/>
          <y:NodeLabel alignment="center" autoSizePolicy="content" fontFamily="Dialog" fontSize="12" fontStyle="plain" hasBackgroundColor="false" hasLineColor="false" height="17.96875" horizontalTextPosition="center" iconTextGap="4" modelName="custom" textColor="#000000" verticalTextPosition="bottom" visible="true" width="11.634765625" x="9.1826171875" y="6.015625">9<y:LabelModel>
              <y:SmartNodeLabelModel distance="4.0"/>
            </y:LabelModel>
            <y:ModelParameter>
              <y:SmartNodeLabelModelParameter labelRatioX="0.0" labelRatioY="0.0" nodeRatioX="0.0" nodeRatioY="0.0" offsetX="0.0" offsetY="0.0" upX="0.0" upY="-1.0"/>
            </y:ModelParameter>
          </y:NodeLabel>
          <y:Shape type="rectangle"/>
        </y:ShapeNode>
      </data>
    </node>
    <edge id="n1::n1::e0" source="n1::n1::n0" target="n1::n1::n1">
      <data key="d10"/>
      <data key="d11">
        <y:PolyLineEdge>
          <y:Path sx="15.0" sy="-0.0" tx="-15.0" ty="-0.0"/>
          <y:LineStyle color="#000000" type="line" width="1.0"/>
          <y:Arrows source="none" target="standard"/>
          <y:BendStyle smoothed="false"/>
        </y:PolyLineEdge>
      </data>
    </edge>
    <edge id="n1::n0::e0" source="n1::n0::n1" target="n1::n0::n0">
      <data key="d10"/>
      <data key="d11">
        <y:PolyLineEdge>
          <y:Path sx="15.0" sy="-0.0" tx="-15.0" ty="-0.0"/>
          <y:LineStyle color="#000000" type="line" width="1.0"/>
          <y:Arrows source="none" target="standard"/>
          <y:BendStyle smoothed="false"/>
        </y:PolyLineEdge>
      </data>
    </edge>
    <edge id="e0" source="n1::n0::n0" target="n0">
      <data key="d10"/>
      <data key="d11">
        <y:PolyLineEdge>
          <y:Path sx="15.0" sy="-0.0" tx="-15.0" ty="-0.0"/>
          <y:LineStyle color="#000000" type="line" width="1.0"/>
          <y:Arrows source="none" target="standard"/>
          <y:BendStyle smoothed="false"/>
        </y:PolyLineEdge>
      </data>
    </edge>
    <edge id="e1" source="n1::n1::n1" target="n2">
      <data key="d10"/>
      <data key="d11">
        <y:PolyLineEdge>
          <y:Path sx="15.0" sy="-0.0" tx="-15.0" ty="-0.0"/>
          <y:LineStyle color="#000000" type="line" width="1.0"/>
          <y:Arrows source="none" target="standard"/>
          <y:BendStyle smoothed="false"/>
        </y:PolyLineEdge>
      </data>
    </edge>
  </graph>
  <data key="d8">
    <y:Resources/>
  </data>
</graphml>
"""
        # verify that nodes / attributes are correctly read when part of a group
        fh = io.BytesIO(data.encode("UTF-8"))
        G = eg.read_graphml(fh)
        data = [x for _, x in G.nodes.items()]
        assert len(data) == 9
        for node_data in data:
            assert node_data["CustomProperty"] != ""

    def test_long_attribute_type(self):
        # test that graphs with attr.type="long" (as produced by botch and
        # dose3) can be parsed
        s = """<?xml version='1.0' encoding='utf-8'?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
         http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">
  <key attr.name="cudfversion" attr.type="long" for="node" id="d6" />
  <graph edgedefault="directed">
    <node id="n1">
      <data key="d6">4284</data>
    </node>
  </graph>
</graphml>"""
        fh = io.BytesIO(s.encode("UTF-8"))
        G = eg.read_graphml(fh)
        expected = [("n1", {"cudfversion": 4284})]
        assert sorted(G.nodes.items()) == expected
        fh.seek(0)
        H = eg.parse_graphml(s)
        assert sorted(H.nodes.items()) == expected


@pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
def test_graphml_id_is_preserved(writer):
    G = eg.DiGraph(id="1", hi="there", node_default={"color": "red"}, edge_default={})
    G.add_node("a", color="blue")
    G.add_edge("a", "b", weight=0.5)
    G.add_node("iso")
    for _ in range(2):
        fh = io.BytesIO()
        writer(G, fh, prettyprint=False)
        xml = fromstring(fh.getvalue())
        assert xml.find("{*}graph").get("id") == "1"
        assert all(key.get("attr.name") != "id" for key in xml.findall("{*}key"))
        fh.seek(0)
        H = eg.read_graphml(fh)
        assert (
            H.graph
            == G.graph
            == {
                "id": "1",
                "hi": "there",
                "node_default": {"color": "red"},
                "edge_default": {},
            }
        )
        assert H.nodes == G.nodes == {"a": {"color": "blue"}, "b": {}, "iso": {}}
        assert H.edges == G.edges == [("a", "b", {"weight": 0.5})]
    assert eg.parse_graphml("\n".join(eg.generate_graphml(G))).graph == G.graph
    G.nodes["b"]["invalid"] = []
    with pytest.raises((eg.EasyGraphError, TypeError)):
        writer(G, io.BytesIO())
    assert G.graph["id"] == "1"
    assert G.nodes["b"]["invalid"] == []


@pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
def test_graph_id_and_typed_data_id(writer):
    xml = """<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
      <key for="graph" id="i" attr.name="id" attr.type="int"/>
      <graph id="G" edgedefault="directed"><data key="i">42</data></graph>
    </graphml>"""
    G = eg.parse_graphml(xml)
    assert G.graph["id"] == 42
    fh = io.BytesIO()
    writer(G.copy(), fh)
    root = fromstring(fh.getvalue())
    assert root.find("{*}graph").get("id") == "G"
    assert root.find("{*}key").get("attr.name") == "id"
    assert root.find("{*}graph/{*}data").text == "42"
    fh.seek(0)
    H = eg.read_graphml(fh)
    assert H.graph["graphml"]["id"] == "G"
    assert H.graph["id"] == 42


def test_graph_id_metadata_conflict():
    xml = """<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
      <key for="graph" id="i" attr.name="id" attr.type="int"/>
      <key for="graph" id="m" attr.name="graphml" attr.type="string"/>
      <graph id="G" edgedefault="directed">
        <data key="i">42</data><data key="m">user data</data>
      </graph>
    </graphml>"""
    with pytest.raises(eg.EasyGraphError, match="Cannot preserve GraphML graph id"):
        eg.parse_graphml(xml)


@pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
def test_graph_data_named_like_defaults(writer):
    xml = """<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
      <key for="node" id="n" attr.name="code" attr.type="string"><default>NA</default></key>
      <key for="edge" id="e" attr.name="weight" attr.type="int"><default>0</default></key>
      <key for="graph" id="gn" attr.name="node_default" attr.type="string"/>
      <key for="graph" id="ge" attr.name="edge_default" attr.type="string"/>
      <graph id="G" edgedefault="directed"><data key="gn"/><data key="ge"/></graph>
    </graphml>"""
    G = eg.parse_graphml(xml)
    assert G.graph["node_default"] == {"code": "NA"}
    assert G.graph["edge_default"] == {"weight": 0}
    assert G.graph["graphml"] == {"node_default": "", "edge_default": ""}
    fh = io.BytesIO()
    writer(G, fh)
    fh.seek(0)
    assert eg.read_graphml(fh).graph == G.graph


@pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
def test_parallel_id_and_typed_data_key(writer):
    xml = """<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
      <key id="k" for="edge" attr.name="key" attr.type="int"/>
      <graph edgedefault="undirected">
        <node id="a"/><node id="b"/>
        <edge source="a" target="b" id="0"/>
        <edge source="b" target="a"><data key="k">0</data></edge>
      </graph>
    </graphml>"""
    G = eg.parse_graphml(xml)
    expected = [("a", "b", "0", {}), ("a", "b", 0, {"key": 0})]
    assert G.edges == expected
    # A string key attribute on another pair must not change the integer key.
    G.add_edges_from([("b", "c", 0, {"key": "other"})])
    expected.append(("b", "c", 0, {"key": "other"}))
    for infer in (True, False):
        fh = io.BytesIO()
        writer(G, fh, infer_numeric_types=infer)
        edges = fromstring(fh.getvalue()).findall(".//{*}edge")
        assert [edge.get("id") for edge in edges] == ["0", None, "0"]
        fh.seek(0)
        G = eg.read_graphml(fh)
        assert G.edges == expected


@pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
def test_ambiguous_parallel_edge_ids_fail_before_write(writer):
    G = eg.MultiDiGraph()
    G.add_edge("a", "b", key=7, eid="first")
    G.add_edge("a", "b", key="7", eid="second")
    fh = io.BytesIO()
    with pytest.raises(eg.EasyGraphError, match="Duplicate GraphML edge id"):
        writer(G, fh)
    assert fh.getvalue() == b""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "edges.graphml.gz")
        writer(G, path, edge_id_from_attribute="eid")
        G["a"]["b"]["7"]["eid"] = "first"
        with pytest.raises(eg.EasyGraphError, match="Duplicate GraphML edge id"):
            writer(G, path, edge_id_from_attribute="eid")
        assert set(eg.read_graphml(path)["a"]["b"]) == {"first", "second"}


def test_GraphMLWriter_add_graphs():
    writer = GraphMLWriter()
    G = eg.DiGraph()
    G.add_edge("a", "b", weight=3)
    writer.add_graphs([G, G.copy()])
    graphs = fromstring(str(writer)).findall("{*}graph")
    assert [len(graph.findall(".//{*}data")) for graph in graphs] == [1, 1]


@pytest.mark.parametrize("use_lxml", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_shared_graphml_defaults(use_lxml, reverse):
    A = eg.Graph()
    A.add_node("a", code=1)
    B = eg.Graph(node_default={"code": 0})
    B.add_node("b", code=2.5)
    B.add_node("c")
    graphs = [B, A] if reverse else [A, B]
    if use_lxml:
        pytest.importorskip("lxml.etree")
        from easygraph.readwrite.graphml import GraphMLWriterLxml

        fh = io.BytesIO()
        writer = GraphMLWriterLxml(fh)
        writer.add_graphs(graphs)
        writer.dump()
        xml = fh.getvalue()
    else:
        writer = GraphMLWriter()
        writer.add_graphs(graphs)
        xml = str(writer)
    result = list(eg.GraphMLReader()(string=xml))
    assert [G.nodes for G in result] == [G.nodes for G in graphs]
    assert [G.graph["node_default"] for G in result] == [{"code": 0}] * 2
    assert len(fromstring(xml).findall("{*}key")) == 2


@pytest.mark.parametrize("other", [1, "0"])
def test_conflicting_graphml_defaults(other):
    writer = GraphMLWriter(eg.Graph(node_default={"code": 0}))
    rejected = eg.Graph(node_default={"extra": 1, "code": other})
    rejected.add_node("b", extra=2)
    with pytest.raises(eg.EasyGraphError, match="code"):
        writer.add_graph_element(rejected)
    (accepted,) = eg.GraphMLReader()(string=str(writer))
    assert accepted.graph["node_default"] == {"code": 0}


def test_lxml_generator_snapshots():
    pytest.importorskip("lxml.etree")
    from easygraph.readwrite.graphml import GraphMLWriterLxml

    def graphs():
        G = eg.Graph()
        G.add_node("a", code=1)
        yield G
        G.graph["node_default"] = {"code": 0}
        G.add_edge("a", "b", weight=2.5)
        yield G

    fh = io.BytesIO()
    writer = GraphMLWriterLxml(fh)
    writer.add_graphs(graphs())
    writer.dump()
    xml = fh.getvalue()
    tags = [child.tag.split("}")[-1] for child in fromstring(xml)]
    assert tags == ["key", "key", "graph", "graph"]
    first, second = eg.GraphMLReader()(string=xml)
    assert [list(first), list(second)] == [["a"], ["a", "b"]]
    assert first.edges == []
    assert second.edges == [("a", "b", {"weight": 2.5})]
    assert first.graph["node_default"] == second.graph["node_default"] == {"code": 0}


@pytest.mark.parametrize("empty", [False, True])
def test_lxml_cannot_add_keys_or_defaults_after_graph(empty):
    pytest.importorskip("lxml.etree")
    from easygraph.readwrite.graphml import GraphMLWriterLxml

    G = eg.Graph()
    if not empty:
        G.add_node("a", code=1)
    fh = io.BytesIO()
    writer = GraphMLWriterLxml(fh, G)
    with pytest.raises(eg.EasyGraphError, match="add_graphs"):
        writer.add_graph_element(eg.Graph(node_default={"code": 0}))
    other = eg.Graph()
    other.add_node("b", code=1.5)
    with pytest.raises(eg.EasyGraphError, match="add_graphs"):
        writer.add_graph_element(other)
    writer.add_graph_element(G)
    writer.dump()
    tags = [child.tag.split("}")[-1] for child in fromstring(fh.getvalue())]
    assert tags == ([] if empty else ["key"]) + ["graph", "graph"]


def test_lxml_rejected_batch_preserves_destination_and_allows_retry():
    pytest.importorskip("lxml.etree")
    from easygraph.readwrite.graphml import GraphMLWriterLxml

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "graph.graphml"
        eg.write_graphml(eg.Graph(id="original"), path)
        original = path.read_bytes()
        writer = GraphMLWriterLxml(str(path))
        with pytest.raises(eg.EasyGraphError, match="code"):
            writer.add_graphs(eg.Graph(node_default={"code": v}) for v in (1, 2))
        assert path.read_bytes() == original
        writer.add_graph_element(eg.Graph())
        writer.dump()
        assert eg.read_graphml(path).graph["node_default"] == {}


@pytest.mark.parametrize("writer", [eg.write_graphml_xml, eg.write_graphml_lxml])
def test_named_key_ids_across_scopes_and_types(writer):
    G = eg.Graph(x="graph")
    G.add_node("a", x=1, x_1="reserved")
    G.add_node("b", x="blue")
    G.add_edge("a", "b", x="active")
    fh = io.BytesIO()
    writer(G, fh, named_key_ids=True)
    keys = fromstring(fh.getvalue()).findall("{*}key")
    assert len({k.get("id") for k in keys}) == len(keys) == 5
    assert [k.get("attr.name") for k in keys].count("x") == 4
    fh.seek(0)
    H = eg.read_graphml(fh)
    assert H.graph["x"] == "graph"
    assert H.nodes == G.nodes
    assert H.edges == G.edges


class TestWriteGraphML(BaseGraphML):
    writer = staticmethod(eg.write_graphml_lxml)

    @classmethod
    def setup_class(cls):
        BaseGraphML.setup_class()
        _ = pytest.importorskip("lxml.etree")

    def test_write_interface(self):
        try:
            assert eg.write_graphml == eg.write_graphml_lxml
        except ImportError:
            assert eg.write_graphml == eg.write_graphml_xml

    def test_write_read_simple_directed_graphml(self):
        G = self.simple_directed_graph.copy()
        G.graph["hi"] = "there"
        fh = io.BytesIO()
        self.writer(G, fh)
        fh.seek(0)
        H = eg.read_graphml(fh)
        assert G.nodes == H.nodes
        assert sorted(G.edges) == sorted(H.edges)
        assert H.graph["hi"] == "there"

    def test_write_read_simple_no_prettyprint(self):
        G = self.simple_directed_graph.copy()
        G.graph["hi"] = "there"
        G.graph["id"] = "1"
        fh = io.BytesIO()
        self.writer(G, fh, prettyprint=False)
        fh.seek(0)
        H = eg.read_graphml(fh)
        assert G.nodes == H.nodes
        assert sorted(G.edges) == sorted(H.edges)
        assert H.graph == dict(G.graph, node_default={}, edge_default={})

    def test_write_read_attribute_named_key_ids_graphml(self):
        from xml.etree.ElementTree import parse

        G = self.attribute_named_key_ids_graph
        fh = io.BytesIO()
        self.writer(G, fh, named_key_ids=True)
        fh.seek(0)
        H = eg.read_graphml(fh)
        fh.seek(0)

        assert nodes_equal(G.nodes, H.nodes)
        assert edges_equal(G.edges, H.edges)

        xml = parse(fh)
        # Children are the key elements, and the graph element
        children = list(xml.getroot())
        assert len(children) == 4

        keys = [child.items() for child in children[:3]]

        assert len(keys) == 3
        assert ("id", "edge_prop") in keys[0]
        assert ("attr.name", "edge_prop") in keys[0]
        assert ("id", "prop2") in keys[1]
        assert ("attr.name", "prop2") in keys[1]
        assert ("id", "prop1") in keys[2]
        assert ("attr.name", "prop1") in keys[2]

        # Confirm the read graph nodes/edge are identical when compared to
        # default writing behavior.
        default_behavior_fh = io.BytesIO()
        eg.write_graphml(G, default_behavior_fh)
        default_behavior_fh.seek(0)
        H = eg.read_graphml(default_behavior_fh)

        named_key_ids_behavior_fh = io.BytesIO()
        eg.write_graphml(G, named_key_ids_behavior_fh, named_key_ids=True)
        named_key_ids_behavior_fh.seek(0)
        J = eg.read_graphml(named_key_ids_behavior_fh)

        assert list(H.nodes.items()) == list(J.nodes.items())
        assert H.edges == J.edges

    def test_write_read_attribute_numeric_type_graphml(self):
        from xml.etree.ElementTree import parse

        G = self.attribute_numeric_type_graph
        fh = io.BytesIO()
        self.writer(G, fh, infer_numeric_types=True)
        fh.seek(0)
        H = eg.read_graphml(fh)
        fh.seek(0)

        assert nodes_equal(G.nodes, H.nodes)
        assert edges_equal(G.edges, H.edges)

        xml = parse(fh)
        # Children are the key elements, and the graph element
        children = list(xml.getroot())
        assert len(children) == 3

        keys = [child.items() for child in children[:2]]

        assert len(keys) == 2
        assert ("attr.type", "double") in keys[0]
        assert ("attr.type", "double") in keys[1]

    def test_more_multigraph_keys(self):
        """Writing keys as edge id attributes means keys become strings.
        The original keys are stored as data, so read them back in
        if `str(key) == edge_id`
        This allows the adjacency to remain the same.
        """
        G = eg.MultiGraph()
        G.add_edges_from([("a", "b", 2), ("a", "b", 3)])
        fd, fname = tempfile.mkstemp()
        self.writer(G, fname)
        H = eg.read_graphml(fname)
        assert H.is_multigraph()
        assert edges_equal(G.edges, H.edges)
        assert G._adj == H._adj
        os.close(fd)
        os.unlink(fname)

    def test_default_attribute(self):
        G = eg.Graph(name="Fred")
        G.add_node(1, label=1, color="green")
        eg.add_path(G, [0, 1, 2, 3])
        G.add_edge(1, 2, weight=3)
        G.graph["node_default"] = {"color": "yellow"}
        G.graph["edge_default"] = {"weight": 7}
        fh = io.BytesIO()
        self.writer(G, fh)
        fh.seek(0)
        H = eg.read_graphml(fh, node_type=int)
        assert nodes_equal(G.nodes, H.nodes)
        assert edges_equal(G.edges, H.edges)
        assert G.graph == H.graph

    def test_mixed_type_attributes(self):
        G = eg.MultiGraph()
        G.add_node("n0", special=False)
        G.add_node("n1", special=0)
        G.add_edge("n0", "n1", special=False)
        G.add_edge("n0", "n1", special=0)
        fh = io.BytesIO()
        self.writer(G, fh)
        fh.seek(0)
        H = eg.read_graphml(fh)
        assert not H.nodes["n0"]["special"]
        assert H.nodes["n1"]["special"] == 0

    def test_str_number_mixed_type_attributes(self):
        G = eg.MultiGraph()
        G.add_node("n0", special="hello")
        G.add_node("n1", special=0)
        G.add_edge("n0", "n1", special="hello")
        G.add_edge("n0", "n1", special=0)
        fh = io.BytesIO()
        self.writer(G, fh)
        fh.seek(0)
        H = eg.read_graphml(fh)
        assert H.nodes["n0"]["special"] == "hello"
        assert H.nodes["n1"]["special"] == 0

    def test_mixed_int_type_number_attributes(self):
        np = pytest.importorskip("numpy")
        G = eg.MultiGraph()
        G.add_node("n0", special=np.int64(0))
        G.add_node("n1", special=1)
        G.add_edge("n0", "n1", special=np.int64(2))
        G.add_edge("n0", "n1", special=3)
        fh = io.BytesIO()
        self.writer(G, fh)
        fh.seek(0)
        H = eg.read_graphml(fh)
        assert H.nodes["n0"]["special"] == 0
        assert H.nodes["n1"]["special"] == 1

    def test_numpy_float(self):
        np = pytest.importorskip("numpy")
        np_float = getattr(np, "float_", np.float64)
        wt = np_float(3.4)
        G = eg.Graph([(1, 2, {"weight": wt})])
        fd, fname = tempfile.mkstemp()
        self.writer(G, fname)
        H = eg.read_graphml(fname, node_type=int)
        assert G._adj == H._adj
        os.close(fd)
        os.unlink(fname)

    def test_multigraph_to_graph(self):
        # test converting multigraph to graph if no parallel edges found
        G = eg.MultiGraph()
        G.add_edges_from([("a", "b", 2), ("b", "c", 3)])  # no multiedges
        fd, fname = tempfile.mkstemp()
        self.writer(G, fname)
        H = eg.read_graphml(fname)
        assert not H.is_multigraph()
        H = eg.read_graphml(fname, force_multigraph=True)
        assert H.is_multigraph()
        os.close(fd)
        os.unlink(fname)

        # add a multiedge
        G.add_edge("a", "b", "e-id")
        fd, fname = tempfile.mkstemp()
        self.writer(G, fname)
        H = eg.read_graphml(fname)
        assert H.is_multigraph()
        H = eg.read_graphml(fname, force_multigraph=True)
        assert H.is_multigraph()
        os.close(fd)
        os.unlink(fname)

    def test_write_generate_edge_id_from_attribute(self):
        from xml.etree.ElementTree import parse

        G = eg.Graph()
        G.add_edges_from([("a", "b"), ("b", "c"), ("a", "c")])
        edge_attributes = {e[:2]: str(e[:2]) for e in G.edges}
        eg.set_edge_attributes(G, edge_attributes, "eid")
        fd, fname = tempfile.mkstemp()
        # set edge_id_from_attribute e.g. "eid" for write_graphml()
        self.writer(G, fname, edge_id_from_attribute="eid")
        # set edge_id_from_attribute e.g. "eid" for generate_graphml()
        generator = eg.generate_graphml(G, edge_id_from_attribute="eid")

        H = eg.read_graphml(fname)
        assert nodes_equal(G.nodes, H.nodes)

        # EasyGraph adds explicit edge "id" from file as attribute
        eg.set_edge_attributes(G, edge_attributes, "id")
        assert edges_equal(G.edges, H.edges)

        tree = parse(fname)
        children = list(tree.getroot())
        assert len(children) == 2
        edge_ids = [
            edge.attrib["id"]
            for edge in tree.getroot().findall(
                ".//{http://graphml.graphdrawing.org/xmlns}edge"
            )
        ]
        # verify edge id value is equal to specified attribute value
        assert sorted(edge_ids) == sorted(edge_attributes.values())

        # check graphml generated from generate_graphml()
        data = "".join(generator)
        J = eg.parse_graphml(data)
        assert sorted(G.nodes) == sorted(J.nodes)
        assert sorted(G.edges) == sorted(J.edges)
        # EasyGraph adds explicit edge "id" from file as attribute
        eg.set_edge_attributes(G, edge_attributes, "id")
        assert edges_equal(G.edges, J.edges)

        os.close(fd)
        os.unlink(fname)

    def test_multigraph_write_generate_edge_id_from_attribute(self):
        from xml.etree.ElementTree import parse

        G = eg.MultiGraph()
        G.add_edges_from([("a", "b"), ("b", "c"), ("a", "c"), ("a", "b")])
        edge_attributes = {e[:3]: str(e[:3]) for e in G.edges}
        eg.set_edge_attributes(G, edge_attributes, "eid")
        fd, fname = tempfile.mkstemp()
        # set edge_id_from_attribute e.g. "eid" for write_graphml()
        self.writer(G, fname, edge_id_from_attribute="eid")
        # set edge_id_from_attribute e.g. "eid" for generate_graphml()
        generator = eg.generate_graphml(G, edge_id_from_attribute="eid")

        H = eg.read_graphml(fname)
        assert H.is_multigraph()
        H = eg.read_graphml(fname, force_multigraph=True)
        assert H.is_multigraph()

        assert nodes_equal(G.nodes, H.nodes)
        # assert edges_equal(G.edges, H.edges)x
        x = [data.get("eid") for u, v, _, data in H.edges]
        assert sorted(data.get("eid") for u, v, _, data in H.edges) == sorted(
            edge_attributes.values()
        )
        # EasyGraph uses edge_ids as keys in multigraphs if no key
        assert sorted(key for u, v, key, _ in H.edges) == sorted(
            edge_attributes.values()
        )

        tree = parse(fname)
        children = list(tree.getroot())
        assert len(children) == 2
        edge_ids = [
            edge.attrib["id"]
            for edge in tree.getroot().findall(
                ".//{http://graphml.graphdrawing.org/xmlns}edge"
            )
        ]
        # verify edge id value is equal to specified attribute value
        assert sorted(edge_ids) == sorted(edge_attributes.values())

        # check graphml generated from generate_graphml()
        graphml_data = "".join(generator)
        J = eg.parse_graphml(graphml_data)
        assert J.is_multigraph()

        assert nodes_equal(G.nodes, J.nodes)
        # assert edges_equal(G.edges, J.edges)
        assert sorted(data.get("eid") for u, v, _, data in J.edges) == sorted(
            edge_attributes.values()
        )
        # EasyGraph uses edge_ids as keys in multigraphs if no key
        assert sorted(key for u, v, key, _ in J.edges) == sorted(
            edge_attributes.values()
        )

        os.close(fd)
        os.unlink(fname)

    def test_numpy_float64(self):
        np = pytest.importorskip("numpy")
        wt = np.float64(3.4)
        G = eg.Graph([(1, 2, {"weight": wt})])
        fd, fname = tempfile.mkstemp()
        self.writer(G, fname)
        H = eg.read_graphml(fname, node_type=int)
        assert G.edges == H.edges
        wtG = G[1][2]["weight"]
        wtH = H[1][2]["weight"]
        assert wtG == pytest.approx(wtH, abs=1e-6)
        assert type(wtG) == np.float64
        assert type(wtH) == float
        os.close(fd)
        os.unlink(fname)

    def test_numpy_float32(self):
        np = pytest.importorskip("numpy")
        wt = np.float32(3.4)
        G = eg.Graph([(1, 2, {"weight": wt})])
        fd, fname = tempfile.mkstemp()
        self.writer(G, fname)
        H = eg.read_graphml(fname, node_type=int)
        # assert G.edges == H.edges
        wtG = G[1][2]["weight"]
        wtH = H[1][2]["weight"]
        assert wtG == pytest.approx(wtH, abs=1e-6)
        assert type(wtG) == np.float32
        assert type(wtH) == float
        os.close(fd)
        os.unlink(fname)

    def test_numpy_float64_inference(self):
        np = pytest.importorskip("numpy")
        G = self.attribute_numeric_type_graph
        fd, fname = tempfile.mkstemp()
        self.writer(G, fname, infer_numeric_types=True)
        H = eg.read_graphml(fname)
        assert G._adj == H._adj
        os.close(fd)
        os.unlink(fname)

    def test_unicode_attributes(self):
        G = eg.Graph()
        name1 = chr(2344) + chr(123) + chr(6543)
        name2 = chr(5543) + chr(1543) + chr(324)
        node_type = str
        G.add_edge(name1, "Radiohead", foo=name2)
        fd, fname = tempfile.mkstemp()
        self.writer(G, fname)
        H = eg.read_graphml(fname, node_type=node_type)
        assert G._adj == H._adj
        os.close(fd)
        os.unlink(fname)

    def test_unicode_escape(self):
        # test for handling json escaped stings in python 2 Issue #1880
        import json

        a = dict(a='{"a": "123"}')  # an object with many chars to escape
        sa = json.dumps(a)
        G = eg.Graph()
        G.graph["test"] = sa
        fh = io.BytesIO()
        self.writer(G, fh)
        fh.seek(0)
        H = eg.read_graphml(fh)
        assert G.graph["test"] == H.graph["test"]
