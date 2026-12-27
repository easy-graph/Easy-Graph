"""Persist explicit placement timings, never graph data or executable objects."""

import hashlib
import json
import math
import os
import sys

from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time


_FORMAT = "easygraph-tuning/1"
_MAX_BYTES = 4 << 20


def _encode(value):
    return json.dumps(
        value, separators=(",", ":"), allow_nan=False, sort_keys=True
    ).encode("ascii")


def _simple(value):
    # Never call repr or pickle on a user-provided graph label. Tag containers
    # so a tuple of labels cannot collide with bytes or a mapping.
    if value is None or type(value) in (bool, str, int, float):
        return value
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, range) and len(value) > 256:
        # Equivalent ranges can have different stop values.
        return {"range_bounds": [value.start, value.step, value[-1]]}
    if isinstance(value, (tuple, list, range)):
        return {type(value).__name__: [_simple(v) for v in value]}
    if isinstance(value, Mapping):
        return {"items": [[_simple(k), _simple(v)] for k, v in value.items()]}
    if type(value).__module__.split(".")[0] == "numpy":
        import numpy as np

        if isinstance(value, (np.integer, np.bool_, np.floating, np.str_, np.bytes_)):
            converted = value.item()
            if type(converted) is not type(value):
                return _simple(converted)
    raise TypeError(
        "Tuning files require serializable graph labels, edge attributes and parameters"
    )


def request_key(key):
    return hashlib.sha256(_encode(_simple(key))).hexdigest()


def _native_key(graph, prefix):
    from easygraph.classes.directed_graph import DiGraph
    from easygraph.classes.graph import Graph
    from easygraph.classes.graph import _CacheAwareEdgeAttrDict
    from easygraph.gpu._prepared_graph import _native

    if type(graph) not in (Graph, DiGraph):
        return None
    block = getattr(_native(), "_graph_tuning_block", None)
    if block is None:
        return None
    digest = prefix.copy()
    generation = graph._mutation_generation
    row = edge = 0
    while row >= 0:
        chunk = block(graph.nodes, graph.adj, _CacheAwareEdgeAttrDict, row, edge)
        if chunk is None:
            # Unsupported labels or attributes can occur late in a graph.
            # Discard the entire partial state before the general traversal.
            return None
        data, row, edge = chunk
        digest.update(data)
        if generation != graph._mutation_generation:
            raise RuntimeError("Graph changed during GPU calibration")
    return digest.hexdigest()


def graph_key(graph):
    """Match graph representation, order, topology and edge payload, once per file."""
    digest = hashlib.sha256()
    if graph.is_multigraph():
        raise TypeError("GPU tuning requires a simple graph")
    compact = bool(getattr(graph, "_compact_csr", False))
    digest.update(_encode([compact, graph.is_directed(), len(graph)]))
    if compact:
        for col in (graph._row, graph._col, graph._weight):
            if col is None:
                digest.update(b"-")
            else:
                digest.update(_encode([col.dtype.str, len(col)]))
                digest.update(memoryview(col).cast("B"))
    else:
        identity = _native_key(graph, digest)
        if identity is not None:
            return identity
        # Adjacency traversal order matters for placement and source sampling.
        # A small batch keeps memory bounded, including on hub-heavy graphs.
        chunk = bytearray()
        adj = graph.adj
        for node in graph:
            neighbors = adj[node]
            chunk.extend(_encode(["row", _simple(node), len(neighbors)]))
            for target, edge in neighbors.items():
                chunk.extend(_encode([_simple(target), _simple(edge)]))
                if len(chunk) >= 65536:
                    digest.update(chunk)
                    chunk.clear()
            if len(chunk) >= 65536:
                digest.update(chunk)
                chunk.clear()
        digest.update(chunk)
    return digest.hexdigest()


def hardware_key(inventory):
    from .. import __version__
    from ._tuning import _fingerprint

    ids = [d.uuid for d in inventory.devices]
    if not ids or not all(ids) or len(ids) != len(set(ids)) or not inventory.driver:
        raise ValueError(
            "GPU calibration files require unique device identities and a known driver"
        )
    specs = [
        (d.capability, d.sm_count, d.total_bytes, d.pcie_gen, d.pcie_width)
        for d in inventory.devices
    ]
    # Current utilization and memory headroom are admission checks, never
    # persisted. Preserve the logical order of physical GPUs across processes.
    return hashlib.sha256(
        _encode([__version__, sys.version_info[:2], _fingerprint(inventory), specs])
    ).hexdigest()


def save(path, identity, key, inventory, measured, repeats, warmup):
    data = {
        "format": _FORMAT,
        "measured_at": time(),
        "graph": identity,
        "hardware": hardware_key(inventory),
        "operation": key[0],
        "request": request_key(key),
        "output": "cupy" if key[1] == "cupy" else ("array" if key[1] else "python"),
        "repeats": repeats,
        "warmup": warmup,
        "placements": [
            {"devices": ids, "median_ms": ms} for ids, ms in measured.items()
        ],
    }
    if key[0] == "pr":
        data["rank_precision"] = dict(key[2])["rank_precision"]
    data["sha256"] = hashlib.sha256(_encode(data)).hexdigest()
    payload = json.dumps(data, indent=2, allow_nan=False).encode("ascii") + b"\n"
    if len(payload) > _MAX_BYTES:
        raise ValueError("GPU tuning file exceeds 4 MiB")
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        try:
            temporary.write(payload)
            temporary.close()
            os.replace(temporary.name, path)
        finally:
            try:
                os.unlink(temporary.name)
            except FileNotFoundError:
                pass


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate GPU tuning field")
    return obj


def read(path, max_age):
    if max_age is not None and (
        type(max_age) not in (int, float) or not 0 < max_age < math.inf
    ):
        raise ValueError("max_age must be a positive number of seconds or None")
    with open(path, "rb") as f:
        raw = f.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError("GPU tuning file exceeds 4 MiB")
    try:
        data = json.loads(raw, object_pairs_hook=_object)
        if type(data) is not dict or data.get("format") != _FORMAT:
            raise ValueError("Unrecognized GPU tuning file")
        if data.pop("sha256", None) != hashlib.sha256(_encode(data)).hexdigest():
            raise ValueError("Corrupt GPU tuning file")
    except (RecursionError, UnicodeError, OverflowError) as exc:
        raise ValueError("Invalid GPU tuning file") from exc
    created = data.get("measured_at")
    if type(created) not in (int, float) or not 0 < created <= time() + 1:
        raise ValueError("Invalid GPU tuning timestamp")
    if max_age is not None and time() - created > max_age:
        raise ValueError("GPU tuning file expired")
    key = data.get("request")
    if (
        type(key) is not str
        or len(key) != 64
        or any(c not in "0123456789abcdef" for c in key)
    ):
        raise ValueError("Invalid GPU tuning request")
    return data


def records(data, inventory):
    if data.get("hardware") != hardware_key(inventory):
        raise ValueError(
            "GPU tuning file does not match the visible hardware, driver or software"
        )
    ids = {d.id for d in inventory.devices}
    rows = data.get("placements")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing GPU tuning placements")
    out = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"devices", "median_ms"}:
            raise ValueError("Invalid GPU tuning row")
        devices = row.get("devices")
        ms = row.get("median_ms")
        if (
            not isinstance(devices, list)
            or not devices
            or not all(type(k) is int and k in ids for k in devices)
            or len(set(devices)) != len(devices)
            or tuple(devices) in out
            or type(ms) not in (int, float)
            or not 0 < ms <= sys.float_info.max / 1e6
        ):
            raise ValueError("Invalid device set or timing in GPU tuning file")
        out[tuple(devices)] = ms
    return out
