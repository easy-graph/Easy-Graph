"""Byte-packed partition payloads must retain the identity of the original doubles."""

import hashlib
import json

import numpy as np
import pytest

from easygraph.egmgpu_control.partition_manifest import ManifestError
from easygraph.egmgpu_control.partition_manifest import load_partition_manifest
from easygraph.gpu import from_csr
from easygraph.gpu._core import load_weighted_manifest_graph
from easygraph.gpu._dynamic import stage_weights
from easygraph.gpu._native import verify_manifest
from easygraph.gpu.io import write_partitioned_graph


def graph():
    return from_csr(
        np.array([0, 2, 3, 4, 5], dtype="i4"),
        np.array([1, 2, 2, 3, 0], dtype="i4"),
        np.array([0, 255, 3, 12, 7], dtype="u1"),
    )


def save(directory, **options):
    return graph().write_partitions(
        directory, devices=(0, 1), graph_id="base", **options
    )


def check(path):
    d = json.loads(path.read_text())
    proof = {}
    verify_manifest(path, d, numeric_certificate=proof)
    assert proof["weights_count"] == 5 and proof["max_weight"] == 255
    m = load_partition_manifest(path)
    values = [x for p in m.partitions for x in p.weights.values(m.root)]
    assert values == [0.0, 255.0, 3.0, 12.0, 7.0]
    assert all(isinstance(x, float) for x in values)
    return d


def test_identical_payload_identity_and_mixed_storage_commit(tmp_path):
    a = save(tmp_path / "a")
    b = save(tmp_path / "b", weight_storage="uint8")
    plain, packed = check(a), check(b)
    assert plain["graph"] == packed["graph"] and plain["view"] == packed["view"]
    for part in packed["partitions"]:
        spec = part["files"]["weights"]
        assert spec["storage_dtype"] == "uint8"
        payload = (b.parent / spec["path"]).read_bytes()
        assert len(payload) == spec["count"] == spec["byte_size"] // 8
        assert (
            hashlib.sha256(np.frombuffer(payload, "u1").astype("<f8")).hexdigest()
            == spec["sha256"]
        )
    _, before = load_weighted_manifest_graph(a)
    _, compact = load_weighted_manifest_graph(b)
    assert before["canonical_graph_sha256"] == compact["canonical_graph_sha256"]
    edits = [(0, 0, 0.125)]
    c, _ = stage_weights(b, "c", edits, tmp_path)
    d, _ = stage_weights(a, "d", edits, tmp_path)
    updated = json.loads(c.read_text())
    assert "storage_dtype" not in updated["partitions"][0]["files"]["weights"]
    assert updated["partitions"][1]["files"]["weights"]["storage_dtype"] == "uint8"
    assert updated["view"] == json.loads(d.read_text())["view"]
    assert load_weighted_manifest_graph(c)[0]["weights"][0] == 0.125
    load_partition_manifest(c)
    check(b)


@pytest.mark.parametrize("value", [-0.0, 0.5, 256.0, 255.25])
def test_never_change_a_weight_to_fit_a_byte(tmp_path, value):
    out = tmp_path / "invalid"
    with pytest.raises(ValueError, match="uint8"):
        write_partitioned_graph(
            2, [[0, 1]], out, weights=[value], weight_storage="uint8"
        )
    assert not out.exists()


def test_no_implicit_costs_and_empty_partitions(tmp_path):
    with pytest.raises(ValueError, match="weighted"):
        graph().write_partitions(
            tmp_path / "bad", projection="topology", weight_storage="uint8"
        )
    path = write_partitioned_graph(
        4, [[0, 2]], tmp_path / "g", weights=[4], devices=(0, 1), weight_storage="uint8"
    )
    assert load_partition_manifest(path).partitions[1].weights.stored_bytes == 0
    verify_manifest(path, json.loads(path.read_text()), numeric_certificate={})


@pytest.mark.parametrize("edit", ["tamper", "truncate", "extra", "dtype", "layout"])
def test_packed_payload_corruption(tmp_path, edit):
    path = save(tmp_path / "base", weight_storage="uint8")
    d = json.loads(path.read_text())
    files = d["partitions"][0]["files"]
    target = path.parent / files["weights"]["path"]
    if edit == "dtype":
        files["weights"]["storage_dtype"] = "int8"
    elif edit == "layout":
        files["indices"]["storage_dtype"] = "uint8"
    else:
        src = target.read_bytes()
        target.write_bytes(
            {"tamper": b"\xff" + src[1:], "truncate": src[:-1], "extra": src + b"0"}[
                edit
            ]
        )
    path.write_text(json.dumps(d))
    with pytest.raises(ManifestError):
        load_partition_manifest(path)
    with pytest.raises(ValueError):
        verify_manifest(path, d)
    try:
        import cpp_easygraph as cpp
    except ImportError:
        return
    load = getattr(cpp, "_load_verified_partition_snapshot", None)
    if load is not None:
        with pytest.raises((RuntimeError, ValueError)):
            load(str(path), path.read_bytes())


def test_native_certificate_and_overlay_preserve_base(tmp_path):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_load_verified_partition_snapshot"):
        pytest.skip("requires the verified native snapshot importer")
    a = save(tmp_path / "plain")
    b = save(tmp_path / "byte", weight_storage="uint8")

    def load(f):
        return cpp._load_verified_partition_snapshot(str(f), f.read_bytes())

    g, h = load(a), load(b)
    assert g.certified_max_u8 == h.certified_max_u8 == 255
    assert g.weight_signature == h.weight_signature
    assert g.import_profile["bytes_read"] - h.import_profile["bytes_read"] == 35
    assert g.import_profile["bytes_hashed"] == h.import_profile["bytes_hashed"]
    for mode in ("flat", "overlay"):

        def apply(base):
            opts = {} if mode == "flat" else {"commit_digest": mode}
            return cpp.cpp_egmgpu_commit_weights_memory(
                base, "v1", [(0, 1, 4.25)], **opts
            )

        x, y = apply(g), apply(h)
        assert x["weight_sha256"] == y["weight_sha256"]
        assert x["view_signature"] == y["view_signature"]
        np.testing.assert_array_equal(
            y["graph"].partition(0)._column("weights", slice(None)), [0.0, 4.25, 3.0]
        )
    np.testing.assert_array_equal(
        h.partition(0)._column("weights", slice(None)), [0.0, 255.0, 3.0]
    )
    structural = cpp.cpp_egmgpu_load_partition_manifest(
        str(b), import_policy="structural"
    )
    assert structural.import_profile["bytes_hashed"] == 0
    assert structural.weight_signature == g.weight_signature
    np.testing.assert_array_equal(
        structural.partition(1)._column("weights", slice(None)), [12.0, 7.0]
    )


@pytest.mark.parametrize(
    "value,packed",
    [(255.0, True), (0.0, True), (-0.0, False), (0.5, False), (256.0, False)],
)
def test_block_boundaries_and_exact_file_updates(tmp_path, monkeypatch, value, packed):
    from easygraph.gpu import _weight_admission

    monkeypatch.setattr(_weight_admission, "_WEIGHT_CHUNK_BYTES", 16)
    src = save(tmp_path / "a", weight_storage="uint8")
    edits = [(0, 2, value), (0, 1, 8.0)]
    changed, report = stage_weights(src, "new", edits, tmp_path)
    assert report["host_weight_payload_written_bytes"] == (3 if packed else 24)
    part = load_partition_manifest(changed).partitions[0]
    assert (part.weights.storage_dtype == "uint8") == packed
    actual = np.array(list(part.weights.values(changed.parent)))
    assert actual.tobytes() == np.array([0.0, 8.0, value]).tobytes()
    check(src)
