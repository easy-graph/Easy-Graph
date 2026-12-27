"""Check geometry in display coordinates on an Agg canvas."""

import numpy as np
import pytest

import easygraph as eg

from easygraph.functions.drawing import utils


mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")


@pytest.fixture
def plots(monkeypatch):
    import matplotlib.pyplot as plt

    existing = set(plt.get_fignums())
    monkeypatch.setattr(plt, "show", lambda: plt.gcf().canvas.draw())
    with plt.ioff(), mpl.rc_context({"figure.dpi": 144}):
        yield plt
    for number in set(plt.get_fignums()) - existing:
        plt.close(number)


@pytest.mark.parametrize(
    "centers, sizes",
    [
        ([(0.1, 0.5), (0.5, 0.5), (0.9, 0.5)], [0.02, 0.06, 0.02]),
        ([(0.2, 0.2), (0.2, 0.2), (0.8, 0.8)], [0.02, 0.06, 0.03]),
        ([(0.2, 0.2), (0.2, 0.2), (0.8, 0.2), (0.5, 0.8)], [0.02, 0.06, 0.03, 0.02]),
        ([(0.1, 0.5), (0.5, 0.48), (0.9, 0.5), (0.5, 0.1)], [0.02, 0.06, 0.02, 0.02]),
        # A shared bottom tangent and two identical rightmost disks.
        (
            [(0.2, 0.4), (0.8, 0.4), (0.8, 0.452), (0.8, 0.452)],
            [0.02, 0.02, 0.06, 0.06],
        ),
    ],
)
def test_hyperedge_encloses_each_vertex(plots, centers, sizes):
    fig, ax = plots.subplots()
    centers = np.array(centers)
    edge = tuple(range(len(centers)))
    utils.draw_circle_edge(ax, centers, sizes, [edge], ["k"], ["red"], [1])
    fig.canvas.draw()
    fill = next(p for p in ax.patches if p.get_facecolor()[-1])
    boundary = fill.get_path().transformed(fill.get_transform())
    expanded = 1.3 * np.array(sizes)[:, None]
    limits = [(centers - expanded).min(axis=0), (centers + expanded).max(axis=0)]
    np.testing.assert_allclose(
        boundary.get_extents().get_points(), ax.transData.transform(limits), atol=0.1
    )
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    for center, radius in zip(centers, sizes):
        rim = ax.transData.transform(center + radius * unit)
        assert boundary.contains_points(rim).all()


def test_repeated_hyperedge_fills_are_visible(plots):
    pytest.importorskip("torch")
    h = eg.Hypergraph(1, e_list=[[0]])
    h.add_hyperedges([0], group_name="B")
    h.draw(v_color="black", e_fill_color=["red", "blue"])
    ax = plots.gca()
    radius = ax.collections[0].get_paths()[0].get_extents().width / 2
    image = np.asarray(ax.figure.canvas.buffer_rgba())
    for factor, rgb in [(1.15, [255, 0, 0]), (1.45, [0, 0, 255])]:
        x, y = ax.transData.transform((0.5 + factor * radius, 0.5)).astype(int)
        np.testing.assert_array_equal(image[-1 - y, x, :3], rgb)


def test_single_group_styles_avoid_repeated_group_scans(plots):
    pytest.importorskip("torch")

    class CountGroups(eg.Hypergraph):
        reads = 0

        @property
        def group_names(self):
            self.reads += 1
            return super().group_names

    h = CountGroups(1)
    for i in range(64):
        h.add_hyperedges([0], group_name=str(i))
    for widths in ([2], [1] * 63 + [2]):
        h.reads = 0
        eg.draw_dynamic_hypergraph(h, ["63"], e_line_width=widths, e_color=[0, 1, 0])
        assert h.reads < h.num_groups
        outline = next(p for p in plots.gca().patches if p.get_edgecolor()[-1])
        np.testing.assert_allclose(outline.get_edgecolor(), [0, 1, 0, 1])
        assert outline.get_linewidth() == pytest.approx(2 * np.exp(-1 / 120))


def test_community_self_loop_extends_beyond_marker(plots):
    g = eg.Graph()
    g.add_edge("x", "x")
    eg.draw_lpa_com(g, eg.LPA(g))
    ax = plots.gca()
    diameter = np.sqrt(ax.collections[0].get_sizes()[0]) * ax.figure.dpi / 72
    assert any(min(p.get_window_extent().size) > diameter for p in ax.patches)


@pytest.mark.parametrize("arrow", [False, True])
def test_line_edges_at_coincident_positions(plots, arrow):
    fig, ax = plots.subplots()
    with np.errstate(divide="raise", invalid="raise"):
        utils.draw_line_edge(
            ax,
            np.zeros((2, 2)),
            [0.02, 0.03],
            [(0, 1), (0, 0)],
            arrow,
            ["blue", "red"],
            [1, 1],
        )
        fig.canvas.draw()
    (loop,) = ax.patches
    np.testing.assert_allclose(loop.get_edgecolor(), mpl.colors.to_rgba("red"))
    assert np.isfinite(loop.get_path().vertices).all()
    assert loop.get_path().get_extents().ymax > 0.02


def test_zero_weight_layout_with_coincident_start():
    g = eg.Graph()
    g.add_edge(0, 1, weight=0)
    with np.errstate(divide="raise", invalid="raise"):
        pos = eg.kamada_kawai_layout(g, pos={0: (0, 0), 1: (0, 0)})
    assert set(pos) == {0, 1}
    assert np.isfinite(list(pos.values())).all()
