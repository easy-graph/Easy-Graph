import io
import sys
import time

from xml.etree.ElementTree import fromstring

import pytest

import easygraph as eg


def _roundtrip(G):
    buf = io.BytesIO()
    eg.write_gexf(G, buf)
    buf.seek(0)
    return eg.read_gexf(buf)


@pytest.mark.parametrize("mutual_first", [False, True])
def test_mutual_parallel_edges(mutual_first):
    edges = [
        '<edge id="x" source="b" target="a" weight="1"/>',
        '<edge id="y" source="a" target="b" type="mutual" weight="2"/>',
    ]
    if mutual_first:
        edges.reverse()
    xml = f"""<gexf xmlns="http://www.gexf.net/1.2draft">
      <graph defaultedgetype="directed">
        <nodes><node id="a"/><node id="b"/></nodes>
        <edges>{''.join(edges)}</edges>
      </graph>
    </gexf>"""
    G = eg.read_gexf(io.StringIO(xml))
    assert type(G) is eg.MultiDiGraph
    assert sorted((u, v, d["id"], d["weight"]) for u, v, _, d in G.edges) == [
        ("a", "b", "y", 2.0),
        ("b", "a", "x", 1.0),
        ("b", "a", "y", 2.0),
    ]


def test_mutual_edge_with_later_explicit_key():
    xml = """<gexf xmlns="http://www.gexf.net/1.2draft">
      <graph defaultedgetype="directed">
        <attributes class="edge">
          <attribute id="k" title="easygraph_key" type="integer"/>
        </attributes>
        <nodes><node id="a"/><node id="b"/></nodes>
        <edges>
          <edge id="m" source="a" target="b" type="mutual"/>
          <edge source="b" target="a" weight="1"/>
          <edge id="x" source="b" target="a" weight="2">
            <attvalues><attvalue for="k" value="0"/></attvalues>
          </edge>
        </edges>
      </graph>
    </gexf>"""
    G = eg.read_gexf(io.StringIO(xml))
    assert type(G) is eg.MultiDiGraph
    assert G.edges == [
        ("a", "b", "m", {"id": "m"}),
        ("b", "a", 1, {"weight": 1.0}),
        ("b", "a", 0, {"id": "x", "weight": 2.0}),
        ("b", "a", "m", {"id": "m"}),
    ]


def test_mutual_edges_reserve_later_key_in_both_directions():
    xml = """<gexf xmlns="http://www.gexf.net/1.2draft">
      <graph defaultedgetype="directed">
        <attributes class="edge">
          <attribute id="k" title="easygraph_key" type="integer"/>
        </attributes>
        <nodes><node id="a"/><node id="b"/></nodes>
        <edges>
          <edge source="a" target="b" type="mutual" weight="1"/>
          <edge id="x" source="a" target="b" type="mutual" weight="2">
            <attvalues><attvalue for="k" value="0"/></attvalues>
          </edge>
        </edges>
      </graph>
    </gexf>"""
    G = eg.read_gexf(io.StringIO(xml))
    assert type(G) is eg.MultiDiGraph
    for u, v in [("a", "b"), ("b", "a")]:
        assert list(G[u][v].items()) == [
            (1, {"weight": 1.0}),
            (0, {"id": "x", "weight": 2.0}),
        ]


@pytest.mark.parametrize("keyed_first", [False, True])
@pytest.mark.parametrize("key,auto_key", [(0, 1), (1, 0)])
def test_opposite_mutual_edges_share_keys(keyed_first, key, auto_key):
    edges = [
        '<edge source="a" target="b" type="mutual" weight="1"/>',
        '<edge id="other" source="a" target="c"/>',
        f"""<edge id="x" source="b" target="a" type="mutual" weight="2">
          <attvalues><attvalue for="k" value="{key}"/></attvalues>
        </edge>""",
    ]
    if keyed_first:
        edges.reverse()
    xml = f"""<gexf xmlns="http://www.gexf.net/1.2draft">
      <graph defaultedgetype="directed">
        <attributes class="edge">
          <attribute id="k" title="easygraph_key" type="integer"/>
        </attributes>
        <nodes><node id="a"/><node id="b"/><node id="c"/></nodes>
        <edges>{''.join(edges)}</edges>
      </graph>
    </gexf>"""
    G = eg.read_gexf(io.StringIO(xml))
    assert type(G) is eg.MultiDiGraph
    assert list(G["a"]) == (["c", "b"] if keyed_first else ["b", "c"])
    expected = [(auto_key, {"weight": 1.0}), (key, {"id": "x", "weight": 2.0})]
    assert list(G["a"]["b"].items()) == expected
    assert list(G["b"]["a"].items()) == expected[::-1]


@pytest.mark.parametrize("second_id", ["", ' id="x"'])
def test_unkeyed_mutual_edges_remain_reciprocal(second_id):
    xml = f"""<gexf xmlns="http://www.gexf.net/1.2draft">
      <graph defaultedgetype="directed">
        <nodes><node id="a"/><node id="b"/></nodes>
        <edges>
          <edge source="a" target="b" type="mutual" weight="1"/>
          <edge source="b" target="a" type="mutual" weight="2"{second_id}/>
        </edges>
      </graph>
    </gexf>"""
    G = eg.read_gexf(io.StringIO(xml))
    assert G["a"]["b"] == G["b"]["a"]
    assert G.to_undirected(reciprocal=True).number_of_edges() == 2


def test_mutual_edge_avoids_an_ordinary_reverse_key():
    xml = """<gexf xmlns="http://www.gexf.net/1.2draft">
      <graph defaultedgetype="directed">
        <attributes class="edge">
          <attribute id="k" title="easygraph_key" type="integer"/>
        </attributes>
        <nodes><node id="a"/><node id="b"/></nodes>
        <edges>
          <edge source="a" target="b" type="mutual" weight="1"/>
          <edge source="b" target="a" weight="9">
            <attvalues><attvalue for="k" value="0"/></attvalues>
          </edge>
        </edges>
      </graph>
    </gexf>"""
    G = eg.read_gexf(io.StringIO(xml))
    assert G["b"]["a"][0]["weight"] == 9
    assert G.to_undirected(reciprocal=True)["a"]["b"] == {1: {"weight": 1.0}}


@pytest.mark.parametrize("mutual_first", [False, True])
@pytest.mark.parametrize("key", [0, "shared"])
def test_mutual_edge_key_collision(mutual_first, key):
    edges = [
        ("b", "a", key, {"id": "x", "weight": 1}),
        ("a", "b", key, {"id": "y", "weight": 2, "type": "mutual"}),
    ]
    if mutual_first:
        edges.reverse()
    G = eg.MultiDiGraph()
    G.add_edges_from(edges)
    G.add_edge("a", "b", key=1, id="z", type="mutual")
    G.add_edge("a", "a", id="loop", type="mutual")

    H = _roundtrip(G)
    assert type(H) is eg.MultiDiGraph
    assert H["a"]["b"] == {key: {"id": "y", "weight": 2}, 1: {"id": "z"}}
    assert H["b"]["a"] == {
        key: {"id": "x", "weight": 1},
        1: {"id": "z"},
        2: {"id": "y", "weight": 2},
    }
    assert H["a"]["a"] == {0: {"id": "loop"}}
    assert _roundtrip(H).edges == H.edges


def test_mutual_conflicts_skip_occupied_keys_per_pair():
    G = eg.MultiDiGraph()
    for target, keys in [("b", (3, 4, 6)), ("c", (0,))]:
        for key in keys:
            G.add_edge("a", target, key=key, type="mutual", weight=key)
            G.add_edge(target, "a", key=key, weight=-1)

    H = _roundtrip(G)
    assert list(H["b"]["a"]) == [3, 4, 6, 5, 7, 8]
    assert [H["b"]["a"][k]["weight"] for k in (5, 7, 8)] == [3, 4, 6]
    assert list(H["c"]["a"]) == [0, 1]


def test_simple_edge_key_attributes():
    G = eg.Graph()
    G.add_edge("a", "b", id="x", key="business")
    G.add_edge("b", "c", id="y", easygraph_key="user")
    assert _roundtrip(G).edges == G.edges


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
def test_parallel_edges(graph_type):
    G = graph_type(name="parallel")
    G.add_node("solo", label="Solo")
    G.add_edge("a", "b", key=7, weight=0.5, label="auto")
    G["a"]["b"][7]["key"] = "data"
    G.add_edge("a", "b", key="7", weight=2.5, label="explicit", id=0)
    G["a"]["b"]["7"]["easygraph_key"] = "user"
    original = G.copy()
    buf = io.BytesIO()
    eg.write_gexf(G, buf)
    for xml in (buf.getvalue(), "\n".join(eg.generate_gexf(G)).encode()):
        H = eg.read_gexf(io.BytesIO(xml))
        assert type(H) is graph_type
        assert H.name == "parallel"
        assert H.nodes == {
            "solo": {"label": "Solo"},
            "a": {"label": "a"},
            "b": {"label": "b"},
        }
        assert H.edges == [
            ("a", "b", 7, {"key": "data", "weight": 0.5, "label": "auto", "id": "1"}),
            (
                "a",
                "b",
                "7",
                {
                    "weight": 2.5,
                    "label": "explicit",
                    "id": "0",
                    "easygraph_key": "user",
                },
            ),
        ]
        assert G.graph == original.graph
        assert G.nodes == original.nodes
        assert G.edges == original.edges


@pytest.mark.parametrize("encoding", ["utf-8", "unicode"])
@pytest.mark.parametrize(
    "suffix,magic",
    [("", b"<?xml"), (".gz", b"\x1f\x8b"), (".gzip", b"\x1f\x8b"), (".bz2", b"BZh")],
)
def test_gexf_paths(tmp_path, suffix, magic, encoding):
    path = tmp_path / ("graph.gexf" + suffix)
    G = eg.DiGraph()
    G.add_node("A", label="Äpfel")
    G.add_node("a", label="apple")
    G.add_edge("A", "a", id="x", weight=0.25)
    eg.write_gexf(G, path, encoding=encoding)
    assert path.read_bytes().startswith(magic)
    H = eg.read_gexf(path)
    assert type(H) is eg.DiGraph
    assert H.nodes == G.nodes
    assert H.edges == G.edges


def test_unicode_text_stream():
    G = eg.Graph()
    G.add_node("a", label="café")
    stream = io.StringIO()
    eg.write_gexf(G, stream, encoding="unicode")
    stream.seek(0)
    assert eg.read_gexf(stream).nodes == G.nodes
    assert not stream.closed


def test_mixed_attribute_default():
    G = eg.Graph()
    G.graph["node_default"] = {"code": "NA"}
    G.add_node("a", code="A")
    G.add_node("b", code=3)
    H = _roundtrip(G)
    assert H.graph["node_default"] == {"code": "NA"}
    assert H.nodes["a"]["code"] == "A"
    assert H.nodes["b"]["code"] == 3


def test_defaults_without_overrides():
    G = eg.Graph()
    G.graph["node_default"] = {"color": "red", "note": ""}
    G.graph["edge_default"] = {"weight": 2, "hidden": False}
    G.add_edge("a", "b")
    H = _roundtrip(G)
    assert H.graph["node_default"] == G.graph["node_default"]
    assert H.graph["edge_default"] == G.graph["edge_default"]
    assert "color" not in H.nodes["a"]
    assert "weight" not in H["a"]["b"]


def test_node_and_edge_viz():
    G = eg.Graph()
    rgb = {"r": 12, "g": 34, "b": 56}
    G.add_node("a", viz={"color": rgb, "shape": "disc"})
    G.add_node("b", viz={"shape": "https://example.org/image.png"})
    G.add_edge("a", "b", viz={"thickness": 2.5})
    H = _roundtrip(G)
    assert H.nodes["a"]["viz"] == {"color": dict(rgb, a=1.0), "shape": "disc"}
    assert H.nodes["b"]["viz"] == G.nodes["b"]["viz"]
    assert H["a"]["b"]["viz"] == {"thickness": 2.5}


class TestGEXF:
    @classmethod
    def setup_class(cls):
        cls.simple_directed_data = """<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://www.gexf.net/1.2draft" version="1.2">
    <graph mode="static" defaultedgetype="directed">
        <nodes>
            <node id="0" label="Hello" />
            <node id="1" label="Word" />
        </nodes>
        <edges>
            <edge id="0" source="0" target="1" />
        </edges>
    </graph>
</gexf>
"""
        cls.simple_directed_graph = eg.DiGraph()
        cls.simple_directed_graph.add_node("0", label="Hello")
        cls.simple_directed_graph.add_node("1", label="Word")
        cls.simple_directed_graph.add_edge("0", "1", id="0")

        cls.attribute_data = """<?xml version="1.0" encoding="UTF-8"?>\
<gexf xmlns="http://www.gexf.net/1.2draft" xmlns:xsi="http://www.w3.\
org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.gexf.net/\
1.2draft http://www.gexf.net/1.2draft/gexf.xsd" version="1.2">
  <meta lastmodifieddate="2009-03-20">
    <creator>Gephi.org</creator>
    <description>A Web network</description>
  </meta>
  <graph defaultedgetype="directed">
    <attributes class="node">
      <attribute id="0" title="url" type="string"/>
      <attribute id="1" title="indegree" type="integer"/>
      <attribute id="2" title="frog" type="boolean">
        <default>true</default>
      </attribute>
    </attributes>
    <nodes>
      <node id="0" label="Gephi">
        <attvalues>
          <attvalue for="0" value="https://gephi.org"/>
          <attvalue for="1" value="1"/>
          <attvalue for="2" value="false"/>
        </attvalues>
      </node>
      <node id="1" label="Webatlas">
        <attvalues>
          <attvalue for="0" value="http://webatlas.fr"/>
          <attvalue for="1" value="2"/>
          <attvalue for="2" value="false"/>
        </attvalues>
      </node>
      <node id="2" label="RTGI">
        <attvalues>
          <attvalue for="0" value="http://rtgi.fr"/>
          <attvalue for="1" value="1"/>
          <attvalue for="2" value="true"/>
        </attvalues>
      </node>
      <node id="3" label="BarabasiLab">
        <attvalues>
          <attvalue for="0" value="http://barabasilab.com"/>
          <attvalue for="1" value="1"/>
          <attvalue for="2" value="true"/>
        </attvalues>
      </node>
    </nodes>
    <edges>
      <edge id="0" source="0" target="1" label="foo"/>
      <edge id="1" source="0" target="2"/>
      <edge id="2" source="1" target="0"/>
      <edge id="3" source="2" target="1"/>
      <edge id="4" source="0" target="3"/>
    </edges>
  </graph>
</gexf>
"""
        cls.attribute_graph = eg.DiGraph()
        cls.attribute_graph.graph["node_default"] = {"frog": True}
        cls.attribute_graph.add_node(
            "0", label="Gephi", url="https://gephi.org", indegree=1, frog=False
        )
        cls.attribute_graph.add_node(
            "1", label="Webatlas", url="http://webatlas.fr", indegree=2, frog=False
        )
        cls.attribute_graph.add_node(
            "2", label="RTGI", url="http://rtgi.fr", indegree=1, frog=True
        )
        cls.attribute_graph.add_node(
            "3",
            label="BarabasiLab",
            url="http://barabasilab.com",
            indegree=1,
            frog=True,
        )
        cls.attribute_graph.add_edge("0", "1", id="0", label="foo")
        cls.attribute_graph.add_edge("0", "2", id="1")
        cls.attribute_graph.add_edge("1", "0", id="2")
        cls.attribute_graph.add_edge("2", "1", id="3")
        cls.attribute_graph.add_edge("0", "3", id="4")

        cls.simple_undirected_data = """<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://www.gexf.net/1.2draft" version="1.2">
    <graph mode="static" defaultedgetype="undirected">
        <nodes>
            <node id="0" label="Hello" />
            <node id="1" label="Word" />
        </nodes>
        <edges>
            <edge id="0" source="0" target="1" />
        </edges>
    </graph>
</gexf>
"""
        cls.simple_undirected_graph = eg.Graph()
        cls.simple_undirected_graph.add_node("0", label="Hello")
        cls.simple_undirected_graph.add_node("1", label="Word")
        cls.simple_undirected_graph.add_edge("0", "1", id="0")

    def test_read_simple_directed_graphml(self):
        G = self.simple_directed_graph
        H = eg.read_gexf(io.BytesIO(self.simple_directed_data.encode()))
        assert G.nodes == H.nodes
        assert sorted(G.edges) == sorted(H.edges)

    def test_write_read_simple_directed_graphml(self):
        G = self.simple_directed_graph
        fh = io.BytesIO()
        eg.write_gexf(G, fh)
        fh.seek(0)
        H = eg.read_gexf(fh)
        assert not fh.closed
        assert G.nodes == H.nodes
        assert sorted(G.edges) == sorted(H.edges)

    def test_read_simple_undirected_graphml(self):
        G = self.simple_undirected_graph
        H = eg.read_gexf(io.BytesIO(self.simple_undirected_data.encode()))
        assert G.nodes == H.nodes
        assert sorted(G.edges) == sorted(H.edges)

    def test_read_attribute_graphml(self):
        G = self.attribute_graph
        H = eg.read_gexf(io.BytesIO(self.attribute_data.encode()))
        assert G.nodes == H.nodes
        assert sorted(G.edges) == sorted(H.edges)
        assert G.graph["node_default"] == H.graph["node_default"]

    def test_directed_edge_in_undirected(self):
        s = """<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://www.gexf.net/1.2draft" version='1.2'>
    <graph mode="static" defaultedgetype="undirected" name="">
        <nodes>
            <node id="0" label="Hello" />
            <node id="1" label="Word" />
        </nodes>
        <edges>
            <edge id="0" source="0" target="1" type="directed"/>
        </edges>
    </graph>
</gexf>
"""
        fh = io.BytesIO(s.encode("UTF-8"))
        pytest.raises(eg.EasyGraphError, eg.read_gexf, fh)

    def test_undirected_edge_in_directed(self):
        s = """<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://www.gexf.net/1.2draft" version='1.2'>
    <graph mode="static" defaultedgetype="directed" name="">
        <nodes>
            <node id="0" label="Hello" />
            <node id="1" label="Word" />
        </nodes>
        <edges>
            <edge id="0" source="0" target="1" type="undirected"/>
        </edges>
    </graph>
</gexf>
"""
        fh = io.BytesIO(s.encode("UTF-8"))
        pytest.raises(eg.EasyGraphError, eg.read_gexf, fh)

    def test_key_raises(self):
        s = """<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://www.gexf.net/1.2draft" version='1.2'>
    <graph mode="static" defaultedgetype="directed" name="">
        <nodes>
            <node id="0" label="Hello">
              <attvalues>
                <attvalue for='0' value='1'/>
              </attvalues>
            </node>
            <node id="1" label="Word" />
        </nodes>
        <edges>
            <edge id="0" source="0" target="1" type="undirected"/>
        </edges>
    </graph>
</gexf>
"""
        fh = io.BytesIO(s.encode("UTF-8"))
        pytest.raises(eg.EasyGraphError, eg.read_gexf, fh)

    def test_relabel(self):
        s = """<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://www.gexf.net/1.2draft" version='1.2'>
    <graph mode="static" defaultedgetype="directed" name="">
        <nodes>
            <node id="0" label="Hello" />
            <node id="1" label="Word" />
        </nodes>
        <edges>
            <edge id="0" source="0" target="1"/>
        </edges>
    </graph>
</gexf>
"""
        fh = io.BytesIO(s.encode("UTF-8"))
        G = eg.read_gexf(fh, relabel=True)
        assert sorted(G.nodes) == ["Hello", "Word"]

    def test_default_attribute(self):
        G = eg.Graph()
        G.add_node(1, label="1", color="green")
        eg.add_path(G, [0, 1, 2, 3])
        G.add_edge(1, 2, foo=3)
        G.graph["node_default"] = {"color": "yellow"}
        G.graph["edge_default"] = {"foo": 7}
        fh = io.BytesIO()
        eg.write_gexf(G, fh)
        fh.seek(0)
        H = eg.read_gexf(fh, node_type=int)
        assert sorted(G.nodes) == sorted(H.nodes)
        # Reading a gexf graph always sets mode attribute to either
        # 'static' or 'dynamic'. Remove the mode attribute from the
        # read graph for the sake of comparing remaining attributes.
        del H.graph["mode"]
        assert G.graph == H.graph

    def test_serialize_ints_to_strings(self):
        G = eg.Graph()
        G.add_node(1, id=7, label=77)
        fh = io.BytesIO()
        eg.write_gexf(G, fh)
        fh.seek(0)
        H = eg.read_gexf(fh, node_type=int)
        assert list(H) == [7]
        assert H.nodes[7]["label"] == "77"

    @pytest.mark.skipif(sys.version_info < (3, 8), reason="requires >= python3.8")
    def test_edge_id_construct(self):
        G = eg.Graph()
        G.add_edges_from([(0, 1, {"id": 0}), (1, 2, {"id": 2}), (2, 3)])

        expected = f"""<gexf xmlns="http://www.gexf.net/1.2draft" xmlns:xsi\
="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.\
gexf.net/1.2draft http://www.gexf.net/1.2draft/gexf.xsd" version="1.2">
  <meta lastmodifieddate="{time.strftime('%Y-%m-%d')}">
    <creator>EasyGraph</creator>
  </meta>
  <graph defaultedgetype="undirected" mode="static" name="">
    <nodes>
      <node id="0" label="0" />
      <node id="1" label="1" />
      <node id="2" label="2" />
      <node id="3" label="3" />
    </nodes>
    <edges>
      <edge source="0" target="1" id="0" />
      <edge source="1" target="2" id="2" />
      <edge source="2" target="3" id="1" />
    </edges>
  </graph>
</gexf>"""

        obtained = "\n".join(eg.generate_gexf(G))
        assert expected == obtained

    @pytest.mark.skipif(sys.version_info < (3, 8), reason="requires >= python3.8")
    def test_numpy_type(self):
        np = pytest.importorskip("numpy")
        G = eg.path_graph(4)
        eg.set_node_attributes(G, {n: n for n in np.arange(4)}, "number")
        G[0][1]["edge-number"] = np.float64(1.1)
        expected = f"""<gexf xmlns="http://www.gexf.net/1.2draft"\
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation\
="http://www.gexf.net/1.2draft http://www.gexf.net/1.2draft/gexf.xsd"\
 version="1.2">
  <meta lastmodifieddate="{time.strftime('%Y-%m-%d')}">
    <creator>EasyGraph</creator>
  </meta>
  <graph defaultedgetype="undirected" mode="static" name="">
    <attributes mode="static" class="edge">
      <attribute id="1" title="edge-number" type="float" />
    </attributes>
    <attributes mode="static" class="node">
      <attribute id="0" title="number" type="int" />
    </attributes>
    <nodes>
      <node id="0" label="0">
        <attvalues>
          <attvalue for="0" value="0" />
        </attvalues>
      </node>
      <node id="1" label="1">
        <attvalues>
          <attvalue for="0" value="1" />
        </attvalues>
      </node>
      <node id="2" label="2">
        <attvalues>
          <attvalue for="0" value="2" />
        </attvalues>
      </node>
      <node id="3" label="3">
        <attvalues>
          <attvalue for="0" value="3" />
        </attvalues>
      </node>
    </nodes>
    <edges>
      <edge source="0" target="1" id="0">
        <attvalues>
          <attvalue for="1" value="1.1" />
        </attvalues>
      </edge>
      <edge source="1" target="2" id="1" />
      <edge source="2" target="3" id="2" />
    </edges>
  </graph>
</gexf>"""
        obtained = "\n".join(eg.generate_gexf(G))
        assert expected == obtained

    def test_bool(self):
        G = eg.Graph()
        G.add_node(1, testattr=True)
        fh = io.BytesIO()
        eg.write_gexf(G, fh)
        fh.seek(0)
        H = eg.read_gexf(fh, node_type=int)
        assert H.nodes[1]["testattr"]

    def test_specials(self):
        from math import isnan

        inf, nan = float("inf"), float("nan")
        G = eg.Graph()
        G.add_node(1, testattr=inf, strdata="inf", key="a")
        G.add_node(2, testattr=nan, strdata="nan", key="b")
        G.add_node(3, testattr=-inf, strdata="-inf", key="c")

        fh = io.BytesIO()
        eg.write_gexf(G, fh)
        fh.seek(0)
        filetext = fh.read()
        fh.seek(0)
        H = eg.read_gexf(fh, node_type=int)

        assert b"INF" in filetext
        assert b"NaN" in filetext
        assert b"-INF" in filetext

        assert H.nodes[1]["testattr"] == inf
        assert isnan(H.nodes[2]["testattr"])
        assert H.nodes[3]["testattr"] == -inf

        assert H.nodes[1]["strdata"] == "inf"
        assert H.nodes[2]["strdata"] == "nan"
        assert H.nodes[3]["strdata"] == "-inf"

        assert H.nodes[1]["easygraph_key"] == "a"
        assert H.nodes[2]["easygraph_key"] == "b"
        assert H.nodes[3]["easygraph_key"] == "c"

    def test_simple_list(self):
        G = eg.Graph()
        list_value = [(1, 2, 3), (9, 1, 2)]
        G.add_node(1, key=list_value)
        fh = io.BytesIO()
        eg.write_gexf(G, fh)
        fh.seek(0)
        H = eg.read_gexf(fh, node_type=int)
        assert H.nodes[1]["easygraph_key"] == list_value

    def test_dynamic_mode(self):
        G = eg.Graph()
        G.add_node(1, label="1", color="green")
        G.graph["mode"] = "dynamic"
        fh = io.BytesIO()
        eg.write_gexf(G, fh)
        fh.seek(0)
        H = eg.read_gexf(fh, node_type=int)
        assert H.graph["mode"] == "dynamic"
        assert H.nodes == G.nodes
        assert H.edges == G.edges

    @pytest.mark.parametrize("mode", ["static", "dynamic"])
    def test_spells(self, mode):
        G = eg.Graph(mode=mode)
        G.add_node(0, label="1", color="green", spells=[(1, 2)])
        fh = io.BytesIO()
        eg.write_gexf(G, fh)
        assert fromstring(fh.getvalue()).find("{*}graph").get("timeformat") == "long"
        fh.seek(0)
        H = eg.read_gexf(fh, node_type=int)
        assert H.graph["mode"] == "dynamic"
        assert H.nodes == {0: {"label": "1", "color": "green", "spells": [(1, 2)]}}
        assert all(type(t) is int for t in H.nodes[0]["spells"][0])
        assert H.edges == G.edges
        assert G.graph == {"mode": mode}

    def test_open_intervals(self):
        G = eg.DiGraph(mode="dynamic")
        G.add_edge("a", "b", id="x", spells=[(None, 1.25), (3.5, None)])
        G["a"]["b"]["cost"] = [(2, None, 1.25), (1, 3.5, None)]
        H = eg.read_gexf(io.BytesIO("\n".join(eg.generate_gexf(G)).encode()))
        assert H.graph["mode"] == "dynamic"
        assert H.edges == G.edges

    @pytest.mark.parametrize(
        "first,second",
        [
            ({"spells": [(0, 1.5)]}, {}),
            ({"start": 0}, {"end": 1.5}),
            ({"cost": [(2, 0, 1), (1, 1, 1.5)]}, {}),
        ],
    )
    def test_mixed_numeric_times(self, first, second):
        G = eg.Graph()
        G.add_node("a", label="A", **first)
        G.add_node("b", label="B", **second)
        H = _roundtrip(G)
        assert H.graph["timeformat"] == "double"
        assert H.nodes == G.nodes

    def test_legacy_dynamic_file(self):
        xml = b"""<gexf xmlns="http://www.gexf.net/1.2draft">
          <graph mode="dynamic" start="0" end="8"><nodes><node id="a" label="A">
            <spells><spell end="2"/><spell start="4" end="5.5"/><spell start="6"/></spells>
          </node></nodes></graph>
        </gexf>"""
        H = eg.read_gexf(io.BytesIO(xml))
        assert H.nodes["a"]["spells"] == [(None, 2), (4, 5.5), (6, None)]
        assert _roundtrip(H).nodes == H.nodes

    def test_datetime_graph_range(self):
        start = "2025-01-01T07:30:00Z"
        end = "2025-01-02T07:30:00Z"
        xml = f"""<gexf xmlns="http://www.gexf.net/1.2draft">
          <graph mode="dynamic" timeformat="dateTime" start="{start}" end="{end}">
            <nodes><node id="a" label="A" start="{start}"/></nodes>
          </graph>
        </gexf>"""
        G = eg.read_gexf(io.StringIO(xml))
        for _ in range(2):
            G = _roundtrip(G)
            assert G.graph["timeformat"] == "dateTime"
            assert (G.graph["start"], G.graph["end"]) == (start, end)
            assert G.nodes["a"]["start"] == start

    def test_slices(self):
        G = eg.Graph()
        G.add_node(0, label="1", color="green")
        G.nodes[0]["slices"] = [(1, 2)]
        fh = io.BytesIO()
        eg.write_gexf(G, fh, version="1.1draft")
        fh.seek(0)
        H = eg.read_gexf(fh, node_type=int)
        assert H.nodes == {0: {"label": "1", "color": "green", "slices": [("1", "2")]}}
        assert H.edges == G.edges

    def test_add_parent(self):
        G = eg.Graph()
        G.add_node(0, label="1", color="green", parents=[1, 2])
        fh = io.BytesIO()
        eg.write_gexf(G, fh)
        fh.seek(0)
        H = eg.read_gexf(fh, node_type=int)
        assert H.nodes == {0: {"label": "1", "color": "green", "parents": ["1", "2"]}}
        assert H.edges == G.edges
