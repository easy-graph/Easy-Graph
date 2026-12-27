"""End-to-end checks for the native partitioned SSSP workers."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.gpu


@contextmanager
def _runtime(count, backend="auto"):
    cpp = pytest.importorskip("cpp_easygraph")
    probe = getattr(cpp, "cpp_egmgpu_probe_topology", None)
    if probe is None or probe()["device_count"] < count:
        pytest.skip(f"requires a native CUDA build and {count} visible devices")
    assert not cpp.cpp_egmgpu_runtime_status()["running"]
    cpp.cpp_egmgpu_runtime_start(list(range(count)), backend)
    try:
        yield cpp
    finally:
        cpp.cpp_egmgpu_runtime_shutdown()


@pytest.mark.parametrize("count", [1, 2])
def test_fractional_chain_without_remote_routes(monkeypatch, count):
    monkeypatch.setenv("EGMGPU_SINGLE_PARTITION_ORDERING", "0")
    monkeypatch.setenv("EGGPU_SSSP_SKIP_EMPTY_HEAVY", "1")
    with _runtime(count) as cpp:
        # The entire second half is isolated, including the next source.
        graph = cpp.cpp_egmgpu_prepare_csr(
            np.minimum(np.arange(137, dtype=np.int32), 65),
            np.arange(1, 66, dtype=np.int32),
            np.full(65, 0.5),
            list(range(count)),
            "fractional",
            True,
        )
        options = dict(
            delta=16,
            dense_output=True,
            public_fp64_output=True,
            execution_policy=dict(
                host_assembly="worker", profile=False, exchange_sync="trim"
            ),
        )
        first = cpp.cpp_egmgpu_partitioned_sssp(graph, 0, **options)
        last = cpp.cpp_egmgpu_partitioned_sssp(graph, 135, **options)
        assert (
            first["logical_relaxation_messages"] == first["payload_transfer_bytes"] == 0
        )
        # Per rank, one int per light round, one int and one uint64 per bucket.
        assert first["control_transfer_bytes"] == count * (66 * 4 + 3 * 12)
        assert last["control_transfer_bytes"] == count * (4 + 12)
        assert last["reachable_vertex_count"] == 1
    np.testing.assert_array_equal(last["values_dense"], np.r_[np.full(135, np.inf), 0])
    np.testing.assert_array_equal(
        first["values_dense"], np.r_[np.arange(66) * 0.5, np.full(70, np.inf)]
    )


def test_idle_scan_sender():
    with _runtime(2) as cpp:
        # A local chain in the first half. Only the unreachable half has routes.
        half = 1 << 16
        vertices = np.arange(half, dtype=np.int32)
        offsets = np.arange(2 * half + 1, dtype=np.int32)
        offsets[half:] -= 1
        graph = cpp.cpp_egmgpu_prepare_csr(
            offsets,
            np.concatenate((vertices[1:], vertices)),
            np.full(2 * half - 1, 0.5),
            [0, 1],
            "idle-sender",
            True,
        )
        raw = cpp.cpp_egmgpu_partitioned_sssp(
            graph,
            0,
            delta=16,
            dense_output=True,
            public_fp64_output=True,
            execution_policy=dict(
                host_assembly="worker", profile=False, exchange_sync="trim"
            ),
        )
        assert raw["sssp_route_mode"] == "scan"
        assert raw["light_relaxation_rounds"] == half
        assert raw["logical_relaxation_messages"] == raw["payload_transfer_bytes"] == 0
        idle = raw["per_partition"][1]
        assert idle["wire_send_capacity_bytes"] == half * raw["wire_bytes_per_message"]
        assert idle["sssp_remote_candidate_resets"] == 0
    np.testing.assert_array_equal(
        raw["values_dense"], np.r_[vertices * 0.5, np.full(half, np.inf)]
    )


@pytest.mark.parametrize("serial", [True, False])
def test_alternating_senders_and_caller_ownership(serial):
    with _runtime(1 if serial else 2, "auto" if serial else "host_staging") as cpp:
        # 0 -> 4 -> 1 -> 5 -> 2 -> 6. Every sender is idle in the next round.
        graph = cpp.cpp_egmgpu_prepare_csr(
            np.array([0, 1, 2, 3, 3, 4, 5, 5, 5], np.int32),
            np.array([4, 5, 6, 1, 2], np.int32),
            np.array([0, 15, 1, 1, 2], np.float64),
            [0, 1],
            "alternating",
            True,
        )
        run = (
            cpp.cpp_egmgpu_partitioned_sssp_serial
            if serial
            else cpp.cpp_egmgpu_partitioned_sssp
        )
        options = dict(delta=16, execution_policy=dict(host_assembly="caller"))
        with pytest.raises(RuntimeError, match="max_bucket_rounds"):
            run(graph, 0, max_bucket_rounds=1, **options)
        first = run(graph, 0, dense_output=True, **options)
        assert first["logical_relaxation_messages"] == 5
        assert first["payload_transfer_bytes"] == 5 * 16 * (1 if serial else 2)
        assert list(run(graph, 4, **options)["values"].items()) == [
            (1, 1),
            (2, 18),
            (4, 0),
            (5, 16),
            (6, 19),
        ]
        other = run(graph, 7, dense_output=True, **options)
        assert other["logical_relaxation_messages"] == 0
        idle, active = other["per_partition"]
        assert idle["sssp_remote_candidate_resets"] == 0
        assert active["sssp_remote_candidate_resets"] > 0
        assert not np.shares_memory(first["values_dense"], other["values_dense"])
        np.testing.assert_array_equal(
            other["values_dense"], np.r_[np.full(7, np.inf), 0]
        )
    np.testing.assert_array_equal(
        first["values_dense"], [0, 1, 18, np.inf, 0, 16, 19, np.inf]
    )


@pytest.mark.parametrize("pinned_placement", ["caller", "numa_local"])
def test_receive_only_rank_after_device_swap(pinned_placement):
    with _runtime(2) as cpp:
        local = pinned_placement == "numa_local"
        if local:
            available = getattr(cpp, "_egmgpu_local_pinning_available", None)
            if available is None or not available([0, 1]):
                pytest.skip("requires NUMA-local pinned memory on both devices")
            from easygraph.gpu._sssp_policy import _pci_key

            placement = {}
            for info in cpp.cpp_egmgpu_probe_topology()["devices"]:
                device = info["device_id"]
                if device not in (0, 1):
                    continue
                pci = _pci_key(info["pci_bus_id"])
                address = "%04x:%02x:%02x.%x" % pci
                node_file = Path("/sys/bus/pci/devices") / address / "numa_node"
                node = int(node_file.read_text())
                assert node >= 0
                placement[device] = (pci, node)
        policy = dict(
            host_assembly="worker",
            exchange_sync="trim",
            profile=False,
            pinned_placement=pinned_placement,
        )
        previous = None
        for devices in ([0, 1], [1, 0], [1, 0], [0, 1]):
            graph = cpp.cpp_egmgpu_prepare_csr(
                np.array([0, 1, 2, 2, 2, 3, 3, 3, 3], np.int32),
                np.array([1, 4, 5], np.int32),
                np.array([0.5, 1.5, 0]),
                devices,
                f"one-way-{devices[0]}",
                True,
            )
            raw = cpp.cpp_egmgpu_partitioned_sssp(
                graph, 0, delta=16, execution_policy=policy
            )
            assert raw["values"] == {0: 0, 1: 0.5, 4: 2, 5: 2}
            assert raw["logical_relaxation_messages"] == 1
            assert raw["host_pinned_placement"] == pinned_placement
            if previous is not None:
                assert raw["host_pinned_cache_hit"]
                expected = 2 if local and previous != devices else 0
                assert raw["host_pinned_new_allocations"] == expected
                assert raw["host_pinned_retained_bytes"] == retained
            previous = devices
            retained = raw["host_pinned_retained_bytes"]
            assert len(raw["per_partition"]) == 2
            for device, part in zip(devices, raw["per_partition"]):
                assert part["device_id"] == device
                if local:
                    assert (
                        _pci_key(part["host_output_pinned_pci_bus_id"]),
                        part["host_output_pinned_numa_node"],
                    ) == placement[device]
