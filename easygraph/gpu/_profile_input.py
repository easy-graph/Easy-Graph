"""Portable graph statistics for sizing. No adjacency data or graph identity."""

import json
import math
import os

from collections.abc import Mapping
from dataclasses import fields
from operator import index
from pathlib import Path

import numpy as np

from ._planner import GraphProfile


class _ProfileView:
    """Only the input properties required by the usual output checks."""

    def __init__(self, profile):
        self._compact_csr = profile.compact
        self._directed = profile.directed
        self._n = profile.nodes

    def is_directed(self):
        return self._directed

    def __contains__(self, node):
        if not self._compact_csr:
            raise ValueError("Supply the graph to validate a filter on named nodes")
        try:
            return 0 <= index(node) < self._n
        except TypeError:
            return False


def _members(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in graph profile")
    return result


def _invalid(name):
    return ValueError(f"Invalid {name} in graph profile")


def _size(v, name):
    if isinstance(v, (bool, np.bool_)):
        raise _invalid(name)
    try:
        v = index(v)
    except TypeError:
        raise _invalid(name) from None
    if v < 0 or v >= 1 << 63:
        raise _invalid(name)
    return v


def _number(v, name, upper):
    if isinstance(v, (bool, np.bool_)) or not isinstance(
        v, (int, float, np.integer, np.floating)
    ):
        raise _invalid(name)
    if not 0 <= v <= upper:
        raise _invalid(name)
    return float(v)


def read_profile(value):
    """Read a GraphProfile, its dictionary or a JSON file for recommend().

    No node labels, edges, per-graph timings or devices are read. The
    caller supplies a new profile after graph or weight representation
    changes. This estimate cannot stand in for a graph during execution.
    """
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        if not path.is_file():
            raise ValueError("Expected a graph profile file")
        with path.open("rb") as src:
            raw = src.read(65537)
        if len(raw) > 65536:
            raise ValueError("Graph profile exceeds 64 KiB")
        try:
            value = json.loads(raw, object_pairs_hook=_members)
        except RecursionError as exc:
            raise ValueError("Graph profile nested too deeply") from exc
    if isinstance(value, Mapping):
        try:
            value = GraphProfile(**value)
        except TypeError as exc:
            raise ValueError("Expected the fields of a graph profile") from exc
    if not isinstance(value, GraphProfile):
        raise _invalid("input type")

    raw = {key.name: getattr(value, key.name) for key in fields(GraphProfile)}
    for name in (
        "nodes",
        "edges",
        "arcs",
        "max_degree",
        "diameter_lower_bound",
        "sampled_arcs",
        "weight_bytes",
    ):
        raw[name] = _size(raw[name], name)
    for name in ("directed", "unit_weights", "compact"):
        if not isinstance(raw[name], (bool, np.bool_)):
            raise _invalid(name)
        raw[name] = bool(raw[name])
    for name in ("remote_source_fraction", "low_degree_fraction", "sink_fraction"):
        if raw[name] is not None:
            raw[name] = _number(raw[name], name, 1)
    n, m, arcs = raw["nodes"], raw["edges"], raw["arcs"]
    peak = raw["max_degree"]
    directed = raw["directed"]
    total = arcs if directed else 2 * m
    loops = total - arcs
    if (
        (directed and arcs != m)
        or (not directed and not 0 <= loops <= min(n, m))
        or arcs > n * n
        or (not directed and arcs - loops > n * (n - 1))
        or total > peak * n
        or peak > min(total, n + (1 if loops else 0))
        or raw["sampled_arcs"] > 2 * arcs
        or raw["diameter_lower_bound"] > max(0, n - 1)
        or raw["weight_bytes"] not in (0, 1, 8)
        or (raw["unit_weights"] and not raw["weight_bytes"])
    ):
        raise ValueError("Inconsistent graph profile")
    raw["mean_degree"] = _number(raw["mean_degree"], "mean_degree", n + 1)
    raw["max_degree_centrality"] = _number(
        raw["max_degree_centrality"], "max_degree_centrality", 3
    )
    raw["degree_cv"] = _number(raw["degree_cv"], "degree_cv", math.sqrt(n))
    if not math.isclose(raw["mean_degree"], total / max(n, 1)) or not math.isclose(
        raw["max_degree_centrality"], peak / max(n - 1, 1)
    ):
        raise ValueError("Inconsistent degree statistics in graph profile")
    return GraphProfile(**raw)
