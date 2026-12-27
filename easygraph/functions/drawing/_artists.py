"""Matplotlib artists for edges and vertices, loaded on first use."""

from copy import copy
from typing import List
from typing import Optional
from typing import Tuple

import matplotlib as matplotlib
import numpy as np

from matplotlib.axes import Axes
from matplotlib.collections import LineCollection as LineCollection
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from .utils import hull_layout


def _self_loop_path(center, height):
    # Start and finish at the top so the vertex cannot cover an arrowhead.
    points = np.array(
        [(0, 1), (0.5, 1), (0.5, 0), (0, 0), (-0.5, 0), (-0.5, 1), (0, 1)]
    )
    return Path(center + height * points, [Path.MOVETO] + [Path.CURVE4] * 6)


def draw_line_edge(
    ax: Axes,
    v_coor: np.array,
    v_size: list,
    e_list: List[Tuple[int, int]],
    show_arrow: bool,
    e_color: list,
    e_line_width: list,
):
    arrow_head_width = (
        [0.015 * w for w in e_line_width] if show_arrow else [0] * len(e_list)
    )

    for eidx, e in enumerate(e_list):
        start_pos = v_coor[e[0]]
        end_pos = v_coor[e[1]]

        direction = end_pos - start_pos
        length = np.linalg.norm(direction)
        if length == 0:
            # Distinct coincident vertices have no drawable direction.
            if e[0] != e[1]:
                continue
            height = 3 * v_size[e[0]] if v_size[e[0]] else 0.05
            ax.add_patch(
                FancyArrowPatch(
                    path=_self_loop_path(start_pos, height),
                    arrowstyle="-|>" if show_arrow else "-",
                    mutation_scale=10,
                    color=e_color[eidx],
                    linewidth=e_line_width[eidx],
                )
            )
            continue
        direction = direction / length

        start_pos = start_pos + direction * v_size[e[0]]
        end_pos = end_pos - direction * v_size[e[1]]

        x, y = start_pos[0], start_pos[1]
        dx, dy = end_pos[0] - x, end_pos[1] - y

        ax.arrow(
            x,
            y,
            dx,
            dy,
            head_width=arrow_head_width[eidx],
            color=e_color[eidx],
            linewidth=e_line_width[eidx],
            length_includes_head=True,
        )


def draw_circle_edge(
    ax: Axes,
    v_coor: List[Tuple[float, float]],
    v_size: list,
    e_list: List[Tuple[int, int]],
    e_color: list,
    e_fill_color: list,
    e_line_width: list,
):
    _, arc_paths, _ = hull_layout(len(v_coor), e_list, v_coor, v_size)
    for eidx, arcs in enumerate(arc_paths):
        if not arcs:
            continue
        if len(arcs) == 1:
            center, _, _, radius = arcs[0]
            outline = Circle(center, radius)
        else:
            # Join consecutive arcs at their common tangents to form a fillable path.
            vertices, codes = [], []
            for center, theta1, theta2, radius in arcs:
                arc = Path.arc(theta1, theta2)
                vertices.extend(center + radius * arc.vertices)
                codes.append(Path.LINETO if codes else Path.MOVETO)
                codes.extend(arc.codes[1:])
            vertices.append(vertices[0])
            codes.append(Path.CLOSEPOLY)
            outline = PathPatch(Path(vertices, codes))

        # Keep every outline visible where hyperedges overlap.
        outline.set(
            facecolor="none", edgecolor=e_color[eidx], linewidth=e_line_width[eidx]
        )
        fill = copy(outline)
        # Within each degree, paint later (expanded) fills first.
        fill.set(
            facecolor=e_fill_color[eidx],
            edgecolor="none",
            zorder=-len(e_list[eidx]) - eidx / len(e_list),
        )
        ax.add_patch(outline)
        ax.add_patch(fill)


def draw_vertex(
    ax: Axes,
    v_coor: List[Tuple[float, float]],
    v_label: Optional[List[str]],
    font_size: int,
    font_family: str,
    v_size: list,
    v_color: list,
    edgecolors,
    v_line_width: list,
):
    patches = []
    labels = iter(()) if v_label is None else iter(v_label)
    for coor, size in zip(v_coor.tolist(), v_size):
        circle = Circle(coor, size)
        label = next(labels, "")
        if label != "":
            x, y = coor[0], coor[1]
            offset = 0, -1.3 * size
            x += offset[0]
            y += offset[1]
            ax.text(
                x,
                y,
                label,
                fontsize=font_size,
                fontfamily=font_family,
                ha="center",
                va="top",
            )
        patches.append(circle)
    edgecolors = "black" if edgecolors is None else edgecolors
    p = PatchCollection(
        patches, facecolors=v_color, edgecolors=edgecolors, linewidths=v_line_width
    )
    ax.add_collection(p)
