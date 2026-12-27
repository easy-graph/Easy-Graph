"""WCC host contracts. Run the CUDA checks separately in a two-device build."""

import os

from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest


@pytest.mark.parametrize("count", [0, 1, 2, 3])
@pytest.mark.parametrize("prefill", [False, True])
def test_component_patches_stop_exactly_at_packet_capacity(monkeypatch, count, prefill):
    from easygraph.gpu import _components as cc

    class Buffer(np.ndarray):
        def get(self, out=None):
            if out is None:
                return self.copy()
            out[:] = self

    # Two patch slots. Extra nonzero labels require a full overwrite.
    n = 96
    tree = np.zeros(n, dtype=np.int32).view(Buffer)
    indices = np.array([1, 44, 81])[:count]
    tree[indices] = indices
    seed = np.zeros(5, dtype=np.int32).view(Buffer)

    def finish(name, size, args):
        assert name == "wcc_finish" and size == n
        seed[0] = count
        for i, index in enumerate(indices[:2]):
            seed[1 + 2 * i : 3 + 2 * i] = index

    monkeypatch.setattr(cc, "_LARGE", n)
    monkeypatch.setattr(cc, "_run_rows", finish)
    monkeypatch.setattr(cc, "download", lambda data, **kwargs: data.get())
    dest = np.zeros(n, dtype=np.int32) if prefill else None
    result = cc._labels(tree, seed, dest)
    np.testing.assert_array_equal(result, tree)
    assert result.flags.writeable and not np.shares_memory(result, tree)
    if prefill:
        assert result is dest


def test_canonical_output_ownership(monkeypatch):
    cpp = pytest.importorskip("cpp_easygraph")
    if not callable(getattr(cpp, "cpp_egmgpu_finalize_wcc_uint64", None)):
        pytest.skip("requires the native WCC output finalizer")

    from easygraph.gpu._bridge import _NATIVE_WCC_OWNED_OUTPUT
    from easygraph.gpu._bridge import owning_result
    from easygraph.gpu._native import _native_wcc_output

    monkeypatch.setenv("EGGPU_WCC_OUTPUT_FINALIZER", "1")
    monkeypatch.setenv("EGGPU_WCC_CANONICAL_CERTIFICATE", "1")
    labels = np.arange(65539, dtype=np.uint64)
    labels[32768:65538:2] = 7
    labels[32769:65538:2] = 13
    expected = labels.copy()
    held = []
    for _ in range(2):
        values, owned, _ = _native_wcc_output(cpp, labels, len(labels))
        assert owned and not np.shares_memory(values, labels)
        result = owning_result(
            "g",
            "wcc",
            values,
            perf_counter(),
            {},
            _private_owned=_NATIVE_WCC_OWNED_OUTPUT,
        )
        assert result.values is values and values.flags.owndata
        assert values.dtype == np.float64 and not values.flags.writeable
        held.append(values)
        labels[7] = labels[32768:65538:2] = 0
    assert not np.shares_memory(*held)
    np.testing.assert_array_equal(held[0], expected)
    np.testing.assert_array_equal(held[1], labels)


def _qualify_raw_csr(cpp, devices, options):
    """Exercise native inputs that bypass Python's symmetry check."""
    call = cpp.cpp_egmgpu_partitioned_wcc
    serial = cpp.cpp_egmgpu_partitioned_wcc_serial

    # Each rank has one local component. All cuts in round two target
    # two already minimal roots. Keep the event times for CUDA A/B runs.
    n = 2048
    dense = cpp.cpp_egmgpu_prepare_csr(
        np.arange(n + 1, dtype=np.int32) * n,
        np.tile(np.arange(n, dtype=np.int32), n),
        None,
        devices,
        "dense-boundary",
        False,
    )
    for mode in ("coo", "csr"):
        with patch.dict(
            os.environ, EGMGPU_WCC_BOUNDARY_REPRESENTATION=mode, EGMGPU_WCC_PROFILE="1"
        ):
            raw = call(dense, devices=devices, **options)
            np.testing.assert_array_equal(raw["labels_dense"], np.zeros(n))
            assert raw["iterations"] == 2 and raw["boundary_representation"] == mode
            assert [d["boundary_edge_count"] for d in raw["per_device"]] == [
                1024**2
            ] * 2
            times = [d["boundary_combine_cuda_seconds"] for d in raw["per_device"]]
            print(mode, "boundary_combine_cuda_seconds", times)

    # The last graph has equal cut counts and both halo routes, but no
    # matching reverse arcs.
    for rows, cols in (
        ([0, 1, 1], [1]),
        ([0, 0, 1], [0]),
        ([0, 1, 2, 3, 4], [2, 3, 1, 0]),
    ):
        args = (
            np.array(rows, np.int32),
            np.array(cols, np.int32),
            None,
            devices,
            "one-way",
        )
        invalid = cpp.cpp_egmgpu_prepare_csr(*args, False)
        with pytest.raises(ValueError, match="reverse arc"):
            serial(invalid)
        for public in (False, True):
            with pytest.raises(RuntimeError, match="reverse arc"):
                call(
                    invalid,
                    devices=devices,
                    dense_output=True,
                    public_fp64_output=public,
                )
        valid = cpp.cpp_egmgpu_prepare_csr(*args, True)
        raw = call(valid, devices=devices, outgoing_weak=True, **options)
        assert raw["replica_min_exchange"]
        np.testing.assert_array_equal(raw["labels_dense"], np.zeros(len(rows) - 1))

    # A cached all-arcs plan cannot authorize skipping descending local arcs.
    local = cpp.cpp_egmgpu_prepare_csr(
        np.array([0, 0, 1], np.int32),
        np.array([0], np.int32),
        None,
        [0],
        "local",
        False,
    )
    np.testing.assert_array_equal(serial(local)["labels_dense"], [0, 0])
    np.testing.assert_array_equal(
        call(local, devices=[0], **options)["labels_dense"], [0, 0]
    )
    with patch.dict(os.environ, EGMGPU_WCC_LOCAL_UNION="unique_edges"):
        with pytest.raises(ValueError, match="reverse arc"):
            serial(local)
        with pytest.raises(RuntimeError, match="reverse arc"):
            call(local, devices=[0], **options)


def qualify_cuda():
    """Exercise the actual binding, including retry on the same staging pool."""
    import cpp_easygraph as cpp

    import easygraph as eg

    devices = (0, 1)
    edge = eg.Graph()
    edge.add_edge(0, 1)
    pair = eg.gpu.prepare(edge, devices=devices)
    g = eg.Graph()
    g.add_nodes_from(range(8192))
    g.add_edges_from([(i, i + 1) for i in range(4096, 4607)])
    g.add_edges_from([(i, i + 4096) for i in range(512)])
    g.add_edges_from([(i, 4095) for i in range(1024, 3072)])
    expected = np.arange(8192)
    expected[:512] = expected[4096:4608] = 0
    expected[1024:3072] = expected[4095] = 1024
    graph = eg.gpu.prepare(g, devices=devices)
    directed = eg.gpu.from_csr([0, 0, 1], [0], directed=True).prepare()
    weak = eg.gpu.from_csr([0, 1, 1, 2, 3, 4, 4], [3, 4, 1, 1], directed=True)
    outgoing = weak.prepare(devices=devices)
    call = cpp.cpp_egmgpu_partitioned_wcc
    options = dict(dense_output=True, public_fp64_output=True)
    with patch.dict(os.environ, EGGPU_COMM_BACKEND="host_staging"):
        with eg.gpu.Session.native(
            {"g": graph, "weak": outgoing}, devices=devices
        ) as session:
            n = 65536
            for count in (0, n // 16, n // 16 + 1):
                end = n - count
                offsets = np.minimum(np.arange(n + 1), end - 1)
                chain = eg.gpu.from_csr(
                    offsets, np.arange(1, end), directed=True
                ).prepare()
                raw = call(chain._native, devices=[0], outgoing_weak=True, **options)
                payload = 8 * (count if count <= n // 16 else n)
                assert raw["wcc_output_d2h_bytes"] == 4 + payload
                assert raw["per_device"][0]["host_output_pinned_bytes"] == payload
                roots = np.arange(n)
                roots[:end] = 0
                np.testing.assert_array_equal(raw["labels_dense"], roots)
            with pytest.raises(RuntimeError, match="did not converge"):
                call(pair._native, 1, devices, **options)
            answer = session.query("weak", "wcc", {"projection": "weak"})
            assert answer.backend_metrics["replica_min_exchange"]
            np.testing.assert_array_equal(answer.values, [0, 0, 0, 0, 0, 5])
            retry = call(pair._native, 2, devices, **options)
            assert retry["wcc_pinned_routes"]["cache_hit"]
            np.testing.assert_array_equal(retry["labels_dense"], [0, 0])
            saved = []
            for mode in ("coo", "csr"):
                with patch.dict(os.environ, EGMGPU_WCC_BOUNDARY_REPRESENTATION=mode):
                    for _ in range(2):
                        result = session.query("g", "wcc")
                        assert result.backend_metrics["boundary_representation"] == mode
                        assert result.backend_metrics["private_output_adopted"]
                        assert not result.values.flags.writeable
                        assert all(
                            not np.shares_memory(v, result.values) for v in saved
                        )
                        saved.append(result.values)
            serial = cpp.cpp_egmgpu_partitioned_wcc_serial
            with patch.dict(
                os.environ,
                EGMGPU_WCC_HOST_OUTPUT="pinned",
                EGMGPU_WCC_RESULT_MERGE="canonical_direct",
                EGMGPU_WCC_HOST_ASSEMBLY="tiled",
            ):
                saved.append(serial(graph._native)["labels_dense"])
                assert serial(pair._native, dense_output=False)["components"] == [
                    {0, 1}
                ]
            for project in (False, True, False):
                if not project:
                    with pytest.raises(RuntimeError, match="undirected"):
                        call(directed._native, devices=[0], **options)
                else:
                    raw = call(
                        directed._native, devices=[0], outgoing_weak=True, **options
                    )
                    np.testing.assert_array_equal(raw["labels_dense"], [0, 0])
            _qualify_raw_csr(cpp, devices, options)
        for group, prepared in (((0,), eg.gpu.prepare(g)), (devices, graph)):
            with eg.gpu.Session.native(
                {"g": prepared}, devices=group, output_mode="legacy"
            ) as s:
                for reuse in ("0", "1"):
                    with patch.dict(os.environ, EGMGPU_WCC_UPLOAD_REUSE=reuse):
                        result = s.query("g", "wcc")
                        assert result.backend_metrics["wcc_algorithm"] == "label"
                        assert not result.values.flags.writeable
                        saved.append(result.values)
    for values in saved:
        np.testing.assert_array_equal(values, expected)


def qualify_long_chain(devices):
    """Separate long CUDA run for two or three ranks with no local edges."""
    import easygraph as eg

    n = 100002
    order = np.arange(n).reshape(len(devices), -1).T.ravel().tolist()
    graph = eg.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(list(zip(order, order[1:])))
    prepared = eg.gpu.prepare(graph, devices=devices)
    cuts = sum(p["cut_edge_count"] for p in prepared.document["partitions"])
    assert cuts == 2 * (n - 1)
    with eg.gpu.Session.native({"path": prepared}, devices=devices) as session:
        result = session.query("path", "wcc")
        np.testing.assert_array_equal(result.values, np.zeros(n))


if __name__ == "__main__":
    qualify_cuda()
