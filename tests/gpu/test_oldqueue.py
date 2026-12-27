"""Partition I/O shared by public CSR inputs and the native loader."""

import hashlib
import os
import struct

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from easygraph import gpu
from easygraph.egmgpu_control import ManifestContentError
from easygraph.egmgpu_control import ManifestError
from easygraph.egmgpu_control import build_tiny_partition_fixture
from easygraph.egmgpu_control import load_partition_manifest
from easygraph.egmgpu_control import write_array_stream


def test_competing_exports_preserve_the_winner(tmp_path):
    target = tmp_path / "parts" / "indices"
    ready = Barrier(2)

    def competing(row):
        assert not target.exists()
        ready.wait(timeout=5)
        yield from row

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {
            pool.submit(
                write_array_stream, tmp_path, "parts/indices", "int32", competing(row)
            ): row
            for row in ((1, 2, 3), (4, 5, 6))
        }
    assert sum(isinstance(job.exception(), FileExistsError) for job in jobs) == 1
    (winner,) = [job for job in jobs if job.exception() is None]
    expected = struct.pack("<3i", *jobs[winner])
    assert target.read_bytes() == expected
    assert winner.result().sha256 == hashlib.sha256(expected).hexdigest()
    assert winner.result().validate_file(tmp_path) == target
    assert list(target.parent.iterdir()) == [target]


def _interrupted_values():
    yield 1
    raise OSError("interrupted")


def test_failed_stream_releases_its_own_file(tmp_path):
    with pytest.raises(OSError, match="interrupted"):
        write_array_stream(tmp_path, "ids", "uint64", _interrupted_values())
    assert not list(tmp_path.iterdir())
    result = write_array_stream(tmp_path, "ids", "uint64", [2**40])
    assert list(result.values(tmp_path)) == [2**40]


def test_replacement_survives_failed_stream_cleanup(tmp_path, monkeypatch):
    target = tmp_path / "ids"
    ready = tmp_path / "ready"
    expected = struct.pack("<Q", 42)
    ready.write_bytes(expected)
    unlink = Path.unlink

    def publish_before_unlink(path, *args, **kwargs):
        os.replace(ready, target)
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", publish_before_unlink)
    with pytest.raises(OSError, match="interrupted"):
        write_array_stream(tmp_path, "ids", "uint64", _interrupted_values())
    assert target.read_bytes() == expected
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("encoding", ["explicit", "range"])
def test_missing_partition_id_rejected_in_memory(tmp_path, encoding):
    path = build_tiny_partition_fixture(tmp_path, ownership_encoding=encoding)
    manifest = load_partition_manifest(path)
    first, second = manifest.partitions
    second = replace(second, partition_id=2)
    if encoding == "range":
        owners = write_array_stream(tmp_path, "owners", "int32", [2, 2, 2, 0])
        second = replace(second, owners=owners)
    with pytest.raises(ManifestError, match="partition IDs"):
        replace(manifest, partitions=(first, second)).validate()


def test_explicit_ownership_reuses_files_within_budget(tmp_path, monkeypatch):
    path = build_tiny_partition_fixture(tmp_path, ownership_encoding="explicit")
    manifest = load_partition_manifest(path)
    owned = {p.owned_global_ids.resolve(tmp_path) for p in manifest.partitions}
    original = Path.open
    opened = []
    peak = 0

    def track_open(path, *args, **kwargs):
        nonlocal peak
        if path in owned:
            assert all(f.closed or Path(f.name) != path for f in opened)
        stream = original(path, *args, **kwargs)
        opened.append(stream)
        peak = max(peak, sum(not f.closed for f in opened))
        return stream

    monkeypatch.setattr(Path, "open", track_open)
    assert manifest.validate(verify_checksums=False).vertex_count == 6
    assert 0 < peak <= 4
    # At most one open per file for coverage, the owned prefix and all halos.
    assert sum(Path(f.name) in owned for f in opened) <= 3 * len(owned)
    assert all(f.closed for f in opened)


@pytest.mark.parametrize("encoding", ["explicit", "range"])
def test_halo_must_belong_to_a_remote_partition(tmp_path, encoding):
    path = build_tiny_partition_fixture(tmp_path, ownership_encoding=encoding)
    manifest = load_partition_manifest(path)
    first, second = manifest.partitions
    start = first.owned_vertex_count
    for name, value in (
        ("owners", 0),
        ("owners", -1),
        ("owners", 2),
        ("local_to_global", 0),
    ):
        column = first.arrays()[name]
        values = list(column.values(tmp_path))
        values[start] = value
        invalid = write_array_stream(tmp_path, f"{name}-{value}", column.dtype, values)
        changed = replace(first, **{name: invalid})
        with pytest.raises(ManifestContentError, match="halo"):
            replace(manifest, partitions=(changed, second)).validate()


def test_partition_round_trip_in_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("edges").write_text("0 2 4\n2 1 0\n")
    graph = gpu.from_edgelist("edges", num_nodes=4)
    graph.save_npz("graph.npz")
    csr = gpu.from_csr([0, 1, 1, 2, 2], [2, 1], [4, 0])
    for index, source in enumerate((graph, gpu.from_npz("graph.npz"), csr)):
        path = source.write_partitions(f"out{index}", devices=(1, 0))
        manifest = load_partition_manifest(path)
        assert [p.device_id for p in manifest.range_partition_metadata()] == [1, 0]
        assert manifest.graph_snapshot().vertex_count == 4
        left, right = manifest.partitions
        assert list(left.local_to_global.values(manifest.root)) == [0, 1, 2]
        assert list(right.local_to_global.values(manifest.root)) == [2, 3, 1]
        for part, weight in ((left, 4.0), (right, 0.0)):
            assert list(part.offsets.values(manifest.root)) == [0, 1, 1]
            assert list(part.indices.values(manifest.root)) == [2]
            assert list(part.weights.values(manifest.root)) == [weight]
