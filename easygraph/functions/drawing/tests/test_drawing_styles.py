"""Run drawing calls on labelled EasyGraph edges and isolated figures."""

import importlib
import inspect
import sys
import typing

import numpy as np
import pytest

import easygraph as eg


mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.pyplot import get_cmap


@pytest.fixture
def axes():
    plot = Figure()
    FigureCanvasAgg(plot)
    return plot.subplots()


def test_scatter_alpha_and_edge_values(axes):
    g = eg.Graph()
    g.add_weighted_edges_from([("a", "b", 1), ("b", "c", 2)])
    pos = {"a": (0, 0), "b": (1, 0), "c": (0, 1)}
    nodes = eg.draw_easygraph_nodes(
        g, pos, alpha=[0.7, 0.2, 1.0], node_color=["r", "g", "b"], ax=axes
    )
    edges = eg.draw_easygraph_edges(
        g, pos, edge_color=[0.0, 1.0], edge_cmap=get_cmap("viridis"), ax=axes
    )
    axes.figure.canvas.draw()
    np.testing.assert_allclose(nodes.get_facecolors()[:, 3], [0.7, 0.2, 1.0])
    np.testing.assert_allclose(edges.get_colors(), get_cmap("viridis")([0.0, 1.0]))
    with pytest.raises(eg.EasyGraphError):
        eg.draw_easygraph_nodes(g, {"a": (0, 0)}, ax=axes)


def test_incomplete_positions_do_not_leave_a_partial_drawing(axes):
    g = eg.path_graph(3)
    pos = {0: (0, 0), 1: (1, 0)}
    with pytest.warns(UserWarning, match="Node 2 has no position"):
        assert eg.draw_easygraph_edges(g, pos, ax=axes) == []
    assert not axes.collections and not axes.patches
    pos[2] = (1, 1)
    assert eg.draw_easygraph_edges(g, pos, ax=axes) is not None


def test_attributed_loops_keep_their_edge_style(axes):
    g = eg.Graph()
    g.add_weighted_edges_from([("a", "b", 1), ("b", "b", 2)])
    pos = {"a": (0, 0), "b": (1, 1)}
    edges = [("a", "b", {}), ("b", "b", {"weight": 2})]
    eg.draw_easygraph_edges(
        g,
        pos,
        ax=axes,
        edgelist=edges,
        edge_color=["blue", "red"],
        node_size=[300, 400],
        nodelist=["b", "a"],
    )
    axes.figure.canvas.draw()
    assert len(axes.patches) == 1
    np.testing.assert_allclose(
        axes.patches[0].get_edgecolor(), mpl.colors.to_rgba("red")
    )


def test_legacy_drawing_exports():
    drawing = importlib.import_module("easygraph.functions.drawing.drawing")
    utils = importlib.import_module("easygraph.functions.drawing.utils")
    public = {}
    exec("from easygraph.functions.drawing.utils import *", public)
    for name in ("draw_circle_edge", "draw_vertex"):
        artist = getattr(drawing, name)
        assert public[name] is artist and getattr(utils, name) is artist
        assert typing.get_type_hints(artist)["ax"] is public["Axes"]
        assert "ax" in inspect.signature(artist).parameters


@pytest.fixture
def plots(monkeypatch):
    import matplotlib.pyplot as plt

    existing = set(plt.get_fignums())
    monkeypatch.setattr(plt, "show", lambda: plt.gcf().canvas.draw())
    with plt.ioff():
        yield plt
    for number in set(plt.get_fignums()) - existing:
        plt.close(number)


def test_dynamic_groups_and_vertex_styles(plots):
    pytest.importorskip("torch")
    h = eg.Hypergraph(2)
    h.add_hyperedges([1], group_name="B")
    h.add_hyperedges([0, 1], group_name="A")
    style = dict(v_label=["a", "b"], v_line_width=[1, 3], font_size=30)
    eg.draw_dynamic_hypergraph(h, **style)
    axes = plots.gcf().axes
    assert [ax.get_title() for ax in axes] == ["B", "A"]
    h.draw(**style)
    for ax in axes + [plots.gca()]:
        assert [(t.get_text(), t.get_fontsize()) for t in ax.texts] == [
            ("a", 30),
            ("b", 30),
        ]
        np.testing.assert_allclose(
            ax.collections[0].get_linewidths(), np.exp(-2 / 50) * np.array([1, 3])
        )

    eg.draw_dynamic_hypergraph(
        h,
        ["A"],
        e_line_width=[1, 3],
        e_color=["gray", "blue"],
        e_fill_color=["pink", "lime"],
    )
    assert [ax.get_title() for ax in plots.gcf().axes] == ["A"]
    ax = plots.gca()
    edge = next(p for p in ax.patches if p.get_edgecolor()[-1])
    np.testing.assert_allclose(edge.get_edgecolor(), mpl.colors.to_rgba("blue"))
    assert edge.get_linewidth() == pytest.approx(3 * np.exp(-1 / 120))
    # The midpoint between the two vertices must be inside the filled edge.
    x, y = ax.transData.transform([0.5, 0.5]).astype(int)
    image = np.asarray(ax.figure.canvas.buffer_rgba())
    np.testing.assert_array_equal(image[-1 - y, x], [0, 255, 0, 255])

    eg.draw_dynamic_hypergraph(h, [])
    assert not plots.gcf().axes
    h.remove_hyperedges([1], group_name="B")
    h.remove_hyperedges([0, 1], group_name="A")
    eg.draw_dynamic_hypergraph(h, v_label=["one"])
    assert [ax.get_title() for ax in plots.gcf().axes] == ["B", "A"]
    for ax in plots.gcf().axes:
        assert not ax.patches and len(ax.collections[0].get_paths()) == 2


def test_hypergraph_coincident_centers_and_constant_axes(plots, monkeypatch):
    pytest.importorskip("torch")
    from easygraph.functions.drawing import layout

    start = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    monkeypatch.setattr(layout, "init_pos", lambda n, scale: start)
    h = eg.Hypergraph(3, e_list=[[0, 1], [0, 1]])
    with np.errstate(divide="raise", invalid="raise"):
        eg.draw_dynamic_hypergraph(h)
        assert [ax.get_title() for ax in plots.gcf().axes] == ["main"]
        h.draw()
        single = len(plots.gca().patches)
        h.add_hyperedges([0, 1], group_name="second")
        h.draw()
        ax = plots.gca()
        assert len(ax.patches) == 2 * single > 0
        centers = [
            path.get_extents().get_points().mean(0)
            for path in ax.collections[0].get_paths()
        ]
        np.testing.assert_allclose(centers, [[0.1, 0.5], [0.9, 0.5], [0.5, 0.5]])
        h.add_hyperedges([[], [0, 1, 2]])
        h.draw()
        start.fill(0)
        h.draw()
        for patch in plots.gca().patches:
            np.testing.assert_allclose(patch.center, [0.5, 0.5])
        eg.Hypergraph(1, e_list=[[0]]).draw(v_label=["one"])
        np.testing.assert_allclose(plots.gca().patches[0].center, [0.5, 0.5])
        assert plots.gca().texts[0].get_fontsize() == pytest.approx(20 * np.exp(-0.01))


def test_repulsion_respects_distance_floor_and_isolates():
    from easygraph.functions.drawing.simulator import Simulator

    sim = Simulator(4, {}, centers=[np.zeros(2)])
    centers = np.array([[0, 0], [0, 0], [3, 4]])
    distances = np.array([[0, 0, 5], [0, 0, 5], [5, 5, 0]])
    incidence = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]])
    for floor, magnitude in [(1, 1 / 25), (10, 1 / 100)]:
        force = sim._edge_repulsion(centers, incidence, distances, min_dist=floor)
        expected = 2 * magnitude * np.array([0.6, 0.8])
        np.testing.assert_allclose(force, [-expected, -expected, expected, [0, 0]])


def test_singleton_shells_share_the_radius_scale():
    g = eg.path_graph(5)
    center = [2, -3]
    pos = eg.shell_position(g, [[0, 1], [2], [3, 4]], center=center)
    radii = np.linalg.norm(np.array(list(pos.values())) - center, axis=1)
    np.testing.assert_allclose(radii, [1 / 3, 1 / 3, 2 / 3, 1, 1])
    pos = eg.shell_position(g, [[0], [], [1], [2, 3, 4]], scale=6, center=center)
    np.testing.assert_array_equal(pos[0], center)
    np.testing.assert_array_equal(pos[1], [4, -3])


@pytest.mark.parametrize("u,v", [("a", "b"), (10, 100), (-1, 2), (0, 1)])
def test_community_labels_match_edge_endpoints(plots, u, v):
    g = eg.MultiGraph()
    g.add_edge(u, v, key="first")
    g.add_edge(u, v, key="second")
    g.add_edge(v, "other")
    g.add_node("alone")
    groups = [[u, v], ["other"], ["alone"]]
    for draw, partition in (
        (eg.draw_louvain_com, list(map(set, groups))),
        (eg.draw_lpa_com, dict(enumerate(groups, start=1))),
        (eg.draw_gm_com, list(map(frozenset, groups))),
    ):
        draw(g, partition)
        ax = plots.gca()
        labels = {t.get_text(): t.get_position() for t in ax.texts}
        assert set(labels) == set(map(str, g))
        assert len(set(labels.values())) == len(g)
        assert len(ax.lines) == len(g.edges)
        for line, (a, b, *_) in zip(ax.lines, g.edges):
            np.testing.assert_allclose(
                line.get_xydata(), [labels[str(a)], labels[str(b)]]
            )
        assert not np.array_equal(ax.lines[0].get_color(), ax.lines[-1].get_color())


def _check_cdf(line, sample):
    vertices = line.get_path().vertices
    dx, dy = np.diff(vertices, axis=0).T
    assert np.all((dx == 0) | (dy == 0))
    assert np.all(dx >= 0) and np.all(dy >= 0)
    expected = [
        (x, sum(v <= x for v in sample) / len(sample)) for x in sorted(set(sample))
    ]
    np.testing.assert_allclose(vertices[1:][dy > 0], expected)


def test_exact_cdfs_without_statsmodels(plots, monkeypatch):
    monkeypatch.setitem(sys.modules, "statsmodels", None)
    monkeypatch.setitem(sys.modules, "statsmodels.api", None)
    g = eg.Graph()
    g.add_weighted_edges_from([("c", "a", 1), ("c", "b", 1), ("c", "d", 100)])
    g.add_node("alone")
    for plot, sample in (
        (eg.plot_Followers, [102, 1, 1, 100, 0]),
        (eg.plot_Connected_Communities, [1, 1, 1, 1, 0]),
        (eg.plot_Betweenness_Centrality, [0.5, 0, 0, 0, 0]),
        (eg.plot_Neighborhood_Followers, [34, 102, 102, 102, 0]),
    ):
        plot(g, list(g))
        (line,) = plots.gca().lines
        assert line.get_label() == "SH Spanner"
        _check_cdf(line, sample)


@pytest.mark.parametrize("graph_type, score", [(eg.Graph, 1), (eg.DiGraph, 0.5)])
def test_native_betweenness_groups_by_node(plots, graph_type, score):
    if not hasattr(pytest.importorskip("cpp_easygraph"), "Graph"):
        pytest.skip("Requires the compiled cpp_easygraph extension")
    g = graph_type()
    g.add_edges_from([("middle", "end"), ("start", "middle")])
    eg.plot_Betweenness_Centrality(g.cpp(), ["middle"])
    lines = {line.get_label(): line for line in plots.gca().lines}
    _check_cdf(lines["Ordinary User"], [0, 0])
    _check_cdf(lines["SH Spanner"], [score])


def test_neighborhood_samples_keep_isolates_and_skip_missing(plots):
    g = eg.Graph()
    g.add_edge(0, 1)
    g.add_node(2)
    for shs, ordinary, selected in (
        ([0], [1, 0], [1]),
        ([0, 2], [1], [1, 0]),
        ([2], [1, 1], [0]),
    ):
        eg.plot_Neighborhood_Followers(g, shs)
        first, second = plots.gca().lines
        _check_cdf(first, ordinary)
        _check_cdf(second, selected)
    with pytest.warns(UserWarning, match="missing"):
        eg.plot_Neighborhood_Followers(g, ["missing"])
    (line,) = plots.gca().lines
    assert line.get_label() == "Ordinary User"
    _check_cdf(line, [1, 1, 0])


def test_cdf_plots_use_separate_figures(plots):
    eg.plot_Followers(eg.path_graph(3), [1])
    first = plots.gca()
    eg.plot_Neighborhood_Followers(eg.Graph(), [])
    empty = plots.gca()
    assert first.figure is not empty.figure
    assert first.get_title() == "Number of Followers"
    assert len(first.lines) == 2 and first.get_legend() is not None
    assert not empty.lines and empty.get_legend() is None
