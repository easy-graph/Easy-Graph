"""Immutable memory snapshots. The overlay encoding is independent of the packet order."""

import copy
import hashlib
import struct

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu._manifest_signatures import sign


cpp = pytest.importorskip("cpp_easygraph")
pytestmark = pytest.mark.skipif(
    not hasattr(getattr(cpp, "_EGMGPUPartitionCSR", None), "weight_digest_scheme"),
    reason="native overlay identity required",
)


@pytest.fixture(autouse=True)
def storage(monkeypatch):
    monkeypatch.setenv("EGGPU_HOST_SNAPSHOT_STORAGE", "shared")
    monkeypatch.setenv("EGGPU_HOST_SPARSE_WEIGHTS", "1")


def graph(parts=1):
    n, degree = parts * (1 << 16), 8
    ptr = np.arange(0, n * degree + 1, degree, dtype=np.int32)
    col = np.tile(np.arange(degree, dtype=np.int32), n)
    raw = np.arange(n * degree, dtype=np.float64) % 127
    return eg.gpu.from_csr(ptr, col, raw), raw


def commit(parent, num, edits, scheme="overlay"):
    return cpp.cpp_egmgpu_commit_weights_memory(
        parent, f"version{num}", edits, commit_digest=scheme
    )


def independent(base, values):
    idx = np.flatnonzero(base.view("u8") != values.view("u8"))
    anchor = hashlib.sha256(base).hexdigest()
    encoded = b"".join(
        [
            b"EGGPU-weights-f64-overlay-v1:",
            anchor.encode("ascii"),
            struct.pack("<QQ", base.nbytes, len(idx)),
            idx.astype("<i4").tobytes(),
            values[idx].astype("<f8").tobytes(),
        ]
    )
    return anchor, hashlib.sha256(encoded).hexdigest(), len(encoded)


def test_sparse_merge_restore_fork_and_signed_zero():
    g, base = graph()
    prepared = g.prepare(graph_id="start", devices=(0,))
    parent = prepared._native
    values = base.copy()
    rng = np.random.default_rng(4813)
    for i in range(10):
        ids = rng.choice(len(base) - 2, 183, replace=False) + 1
        edits = [(0, int(j), float(j % 97 + i) + 0.5) for j in ids]
        edits.extend([(0, 0, -0.0 if i % 2 == 0 else 0.0), (0, len(base) - 1, 1.25)])
        values[[row[1] for row in edits]] = [row[2] for row in edits]
        expected_base, digest, size = independent(base, values)
        result = commit(parent, i, edits)
        row = result["partitions"][0]
        assert result["commit_digest"] == "overlay"
        assert result["weight_overlay_identity_bytes"] == size
        assert result["weight_bytes_hashed"] == 0
        assert result["weight_overlay_identity_columns"] == 1
        assert row["digest_scheme"] == "f64-overlay-v1"
        assert row["anchor_sha256"] == expected_base
        assert row["weight_sha256"] == digest
        parent = result["graph"]
        assert parent.partition(0).weight_digest_scheme == "f64-overlay-v1"
        np.testing.assert_array_equal(
            np.asarray(parent.partition(0).weights_float64).view("u8"),
            values.view("u8"),
        )

    idx = np.flatnonzero(base.view("u8") != values.view("u8"))
    fork = commit(
        prepared._native, 21, [(0, int(j), float(values[j])) for j in idx[::-1]]
    )
    assert fork["view_signature"] == result["view_signature"]
    unchanged = commit(parent, 22, [(0, 0, 0.0)])
    assert unchanged["weight_overlay_identity_bytes"] == 0
    assert unchanged["weight_bytes_hashed"] == 0
    assert unchanged["view_signature"] == result["view_signature"]
    restored = commit(parent, 23, [(0, int(j), float(base[j])) for j in idx])
    assert (
        restored["weight_bytes_hashed"]
        == restored["weight_overlay_identity_bytes"]
        == 0
    )
    assert restored["partitions"][0]["digest_scheme"] == "flat"
    assert restored["view_signature"] == prepared.document["view"]["signature"]
    assert parent.partition(0).weights_sha256 == digest
    assert prepared._native.partition(0).weights_sha256 == expected_base


def test_mixed_partitions_and_mode_roundtrip(monkeypatch):
    g, data = graph(2)
    p = g.prepare(graph_id="start", devices=(1, 0))
    root = p._native
    first = commit(root, 1, [(0, 8, 1.5)])
    second = commit(first["graph"], 2, [(1, 9, 2.5)])
    assert [r["digest_scheme"] for r in first["partitions"]] == [
        "f64-overlay-v1",
        "flat",
    ]
    assert second["weight_overlay_identity_columns"] == 2
    assert (
        second["weight_overlay_identity_bytes"]
        == first["weight_overlay_identity_bytes"]
    )
    flat = cpp.cpp_egmgpu_commit_weights_memory(second["graph"], "flat", [(1, 9, 2.5)])
    assert flat["weight_bytes_hashed"] == data.nbytes
    assert flat["commit_digest"] == "flat"
    assert flat["weight_overlay_identity_columns"] == 0
    for i, part in enumerate(np.split(data, 2)):
        part[8 + i] = 1.5 + i
        assert (
            flat["partitions"][i]["weight_sha256"] == hashlib.sha256(part).hexdigest()
        )
    back = commit(flat["graph"], 3, [(1, 9, 2.5)])
    assert back["view_signature"] == second["view_signature"]
    monkeypatch.setenv("EGGPU_HOST_SNAPSHOT_STORAGE", "deep")
    deep = commit(back["graph"], 4, [(1, 9, 2.5)])
    assert deep["view_signature"] == flat["view_signature"]
    assert deep["weight_overlay_identity_columns"] == 0
    assert deep["weight_bytes_hashed"] == data.nbytes


def test_dense_detach_then_new_anchor_and_invalid_packets():
    g, values = graph()
    p = g.prepare(graph_id="start", devices=(0,))
    prev = commit(p._native, 1, [(0, 1, 1.5)])["graph"]
    values[1] = 1.5
    dense = [(0, i, 4.125) for i in range(5, 5 + len(values) // 256 + 1)]
    values[5 : 5 + len(dense)] = 4.125
    result = commit(prev, 2, dense)
    flat = hashlib.sha256(values).hexdigest()
    assert result["partitions"][0]["weight_sha256"] == flat
    assert result["weight_bytes_hashed"] == values.nbytes
    anchor = result["graph"]
    with pytest.raises(ValueError, match="commit_digest"):
        commit(anchor, 3, [(0, 1, 2.5)], "other")
    for edits in (
        [(0, 1, 3.0), (0, 1, 2.0)],
        [(0, len(values), 4.0)],
        [(0, 1, np.nan)],
    ):
        with pytest.raises((IndexError, ValueError)):
            commit(anchor, 3, edits)
    valid = commit(anchor, 3, [(0, 1, 2.5)])
    assert valid["partitions"][0]["anchor_sha256"] == flat
    assert anchor.partition(0).weights_sha256 == flat
    assert prev.partition(0).weights_sha256 != flat

    doc = copy.deepcopy(p.document)
    doc["snapshot_storage"] = "native_memory"
    weights = doc["partitions"][0]["files"]["weights"]
    weights["sha256"] = valid["partitions"][0]["weight_sha256"]
    weights["digest_scheme"] = "f64-overlay-v1"
    assert sign(doc) == tuple(
        valid[k] for k in ("topology_sha256", "weight_sha256", "view_signature")
    )
    weights["digest_scheme"] = "future"
    with pytest.raises(ValueError, match="identity"):
        sign(doc)
    weights["digest_scheme"] = "f64-overlay-v1"
    del doc["snapshot_storage"]
    with pytest.raises(ValueError, match="identity"):
        sign(doc)


@pytest.mark.parametrize("policy", ["full", "structural"])
def test_only_verified_files_can_anchor_overlays(tmp_path, policy):
    g, _ = graph()
    path = g.write_partitions(tmp_path / "input", graph_id="start", devices=(0,))
    root = cpp.cpp_egmgpu_load_partition_manifest(str(path), import_policy=policy)
    for i in range(1, 3):
        result = commit(root, i, [(0, i, 1.25)])
        assert result["weight_overlay_identity_columns"] == int(policy == "full")
        root = result["graph"]
