"""CPU checks for streaming graph inputs and partition snapshots."""

import json
import subprocess
import sys

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import StringIO
from uuid import UUID

import numpy as np
import pytest

from easygraph import gpu
from easygraph.egmgpu_control.partition_manifest import load_partition_manifest
from easygraph.gpu import _csr_input
from easygraph.gpu import io


@pytest.mark.parametrize("duplicates", ["error", "last"])
def test_reused_edge_buffer(duplicates):
    def pairs():
        row = [0, 1]
        yield row
        row[:] = 1, 2
        yield row

    graph = gpu.from_edgelist(pairs(), duplicates=duplicates, num_nodes=4)
    assert [list(graph.neighbors(i)) for i in graph] == [[1], [2], [], []]

    def weighted():
        row = np.empty(3, dtype=np.int64)
        for i in range(4097):
            row[:] = i - 10, i - 9, i % 13
            yield row
        row.fill(0)

    graph, ids = gpu.from_edgelist(weighted(), duplicates=duplicates, relabel=True)
    np.testing.assert_array_equal(ids, np.arange(-10, 4088))
    assert [(u, v, w["weight"]) for u, v, w in graph.edges] == [
        (i, i + 1, i % 13) for i in range(4097)
    ]


def test_reused_scalar_endpoints_keep_last_undirected_weight():
    def records():
        u, v = np.array(0), np.array(1)
        yield u, v, 9
        u[()], v[()] = 1, 2
        yield u, v, 0.25
        v[()] = 0
        yield u, v, 0

    graph = gpu.from_edgelist(records(), directed=False, duplicates="last")
    assert graph.number_of_edges() == 2
    assert graph[0][1]["weight"] == graph[1][0]["weight"] == 0
    assert graph[1][2]["weight"] == graph[2][1]["weight"] == 0.25


def test_reused_integer_weight_is_read_before_advancing():
    class Weight(int):
        def __int__(self):
            return self.value

    def records(first):
        weight = Weight(0)
        weight.value = first
        yield 0, 1, weight
        weight.value = 2
        yield 1, 2, weight

    graph = gpu.from_edgelist(records(1))
    assert [data["weight"] for _, _, data in graph.edges] == [1, 2]
    with pytest.raises(ValueError, match="record 1"):
        gpu.from_edgelist(records(-1))


def test_quoted_numeric_fields_do_not_join_digits_across_lines(tmp_path):
    path = tmp_path / "edges.csv"
    for text in ('source,target\n0,"1\n2"\n', '0,1,"1\r\n2"\r\n', '0,"1\n#x\n"\n'):
        path.write_bytes(text.encode())
        for source in (StringIO(text), path):
            with pytest.raises(ValueError):
                gpu.from_edgelist(source)

    text = '# arcs\n"source","target","weight"\n"0","1","2.5" # cost\n'
    path.write_text(text)
    for source in (StringIO(text), path):
        assert gpu.from_edgelist(source)[0][1]["weight"] == 2.5


@pytest.mark.parametrize("storage", ["float64", "uint8"])
def test_weight_edit_between_partitions_aborts_export(tmp_path, monkeypatch, storage):
    graph = gpu.from_csr([0, 1, 2], [1, 0], np.ones(2, dtype=storage), directed=False)
    output = tmp_path / "parts"
    emit = io._emit

    def edit(path, *args, **kwargs):
        result = emit(path, *args, **kwargs)
        if path.name == "p0.weights.bin":
            pool.submit(graph.update_weights, [(0, 1, 2)]).result(timeout=5)
        return result

    opts = dict(devices=(0, 1), weight_storage=storage)
    with ThreadPoolExecutor(max_workers=1) as pool, monkeypatch.context() as patch:
        patch.setattr(io, "_emit", edit)
        with pytest.raises(RuntimeError, match="changed"):
            graph.write_partitions(output, **opts)
    assert not output.exists()
    manifest = graph.write_partitions(output, **opts)
    dtype = "<f8" if storage == "float64" else "u1"
    for part in json.loads(manifest.read_text())["partitions"]:
        path = output / part["files"]["weights"]["path"]
        np.testing.assert_array_equal(np.fromfile(path, dtype=dtype), [2])


def test_sparse_csr_validation_bounds_scratch():
    # A fresh trace per operation excludes the input and any earlier peak.
    # Isolate stop/start so the test runner keeps its own tracing state.
    script = """
import tracemalloc
import numpy as np
from easygraph.gpu import _csr_input, io

def measure(fn, *args):
    tracemalloc.stop()
    tracemalloc.start()
    result = fn(*args)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(peak)
    return result

_csr_input._CHUNK = io._CHUNK = 4096
# Some NumPy versions first load numpy.ma inside unique. Exclude this fixed
# import cost, then measure each actual input from the start as before.
np.unique(np.empty(0, dtype=np.int32))
n = 1 << 20
row = np.ones(n + 1, dtype=">u4")
row[0], row[-1] = 0, 2
measure(_csr_input.validate_layout, row, np.array([0, 0], dtype=np.int32), n, None)

for n in (1 << 20, 1 << 24):
    targets = np.arange((1 << 18) + 1, dtype=np.int32)
    halo, count = measure(io._halo, targets, 0, n // 2, n)
    assert not len(halo) and count == 0
    targets[[0, -2, -1]] = n - 1, n // 2, n - 1
    halo, count = measure(io._halo, targets, 0, n // 2, n)
    assert halo.tolist() == [n // 2, n - 1] and count == 3
"""
    peaks = subprocess.check_output([sys.executable, "-c", script], text=True)
    # Even one temporary boolean per vertex would exceed this bound.
    assert max(map(int, peaks.split())) < 1 << 19


def test_sparse_csr_boundaries(monkeypatch):
    monkeypatch.setattr(_csr_input, "_CHUNK", 4096)
    n = 1 << 20
    row = np.ones(n + 1, dtype=">u4")
    row[0], row[-1] = 0, 2
    col = np.array([0, 0], dtype=np.int32)
    graph = gpu.from_csr(row, col)
    assert len(graph) == n and graph.has_edge(0, 0) and graph.has_edge(n - 1, 0)
    row[4096] = 2
    with pytest.raises(ValueError, match="offset"):
        gpu.from_csr(row, col)
    row[1:] = 2
    with pytest.raises(ValueError, match="sorted unique"):
        gpu.from_csr(row, col)


@pytest.mark.parametrize(
    "edges, costs",
    [
        (np.ma.array([[0, 1]], mask=[[True, False]]), None),
        (np.ma.array([[0, 1]], mask=[[False, True]]), None),
        ([[0, 1]], np.ma.array([7], mask=[True])),
        ([np.ma.array([0, 1], mask=[True, False])], None),
        (deque([np.ma.array([0, 1], mask=[True, False])]), None),
        ([[]], None),
    ],
)
def test_partition_export_rejects_missing_fields(tmp_path, edges, costs):
    output = tmp_path / "parts"
    with pytest.raises(ValueError):
        io.write_partitioned_graph(2, edges, output, weights=costs)
    assert not output.exists()


@pytest.mark.parametrize("storage", ["float64", "uint8"])
def test_partition_export_rejects_complex_weights(tmp_path, storage):
    output = tmp_path / "parts"
    with pytest.raises(ValueError):
        io.write_partitioned_graph(
            2, [[0, 1]], output, weights=np.array([3 + 4j]), weight_storage=storage
        )
    assert not output.exists()


@pytest.mark.parametrize("csr", [False, True])
def test_partition_metadata_checked_before_writing(tmp_path, csr):
    if csr:
        write = gpu.from_csr([0, 1, 1], [1]).write_partitions
    else:
        write = partial(io.write_partitioned_graph, 2, [[0, 1]])
    output = tmp_path / "parts"
    for options in (
        {"graph_id": 7},
        {"graph_id": UUID(int=1)},
        {"graph_id": " "},
        {"graph_id": "a\0b"},
        {"devices": (1 << 31,)},
        {"devices": (True,)},
        {"devices": (np.bool_(False),)},
    ):
        with pytest.raises(ValueError):
            write(output, **options)
        assert not output.exists()

    devices = (np.int64(2**31 - 1), 0)
    manifest = load_partition_manifest(write(output, graph_id="test", devices=devices))
    assert manifest.graph_id == "test"
    assert tuple(p.device_id for p in manifest.partitions) == devices


def test_partition_halo_keeps_early_and_repeated_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "_CHUNK", 4)
    edges = [(0, 1), (0, 63)] + [(1, v) for v in range(32, 51)] + [(2, 32)]
    path = io.write_partitioned_graph(64, edges, tmp_path / "parts", devices=(0, 1))
    manifest = load_partition_manifest(path)
    part = manifest.partitions[0]
    assert part.cut_edge_count == 21 and part.halo_vertex_count == 20
    assert list(part.local_to_global.values(manifest.root)) == [*range(51), 63]
    assert list(part.indices.values(manifest.root)) == [1, 51, *range(32, 51), 32]


@pytest.mark.parametrize("masked", [False, True])
def test_complete_partition_inputs_keep_edge_order_and_costs(tmp_path, masked):
    edges, weights = np.array([[1, 0], [0, 2]]), np.array([7, 0])
    if masked:
        edges = np.ma.array(edges, mask=False)
        weights = np.ma.array(weights, mask=False)
    manifest = io.write_partitioned_graph(3, edges, tmp_path / "parts", weights=weights)
    files = json.loads(manifest.read_text())["partitions"][0]["files"]
    for name, expected in (("indices", [2, 0]), ("weights", [0, 7])):
        spec = files[name]
        data = np.fromfile(manifest.parent / spec["path"], dtype=spec["dtype"])
        np.testing.assert_array_equal(data, expected)
